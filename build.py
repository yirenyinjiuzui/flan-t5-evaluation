"""Turn aggregate CSVs into an offline viewer. No row IDs or text enter the HTML."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json

from evaluate import METHODS, TASKS

ROOT = Path(__file__).resolve().parent
GROUPS = {'passage': ('supported', 'unsupported'), 'short': ('short',), 'math': ('math',)}


def load(folder):
    with (folder/'outcomes.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for r in rows:
        if set(r) != {'group', 'n', *METHODS} or r['group'] not in ('supported','unsupported','short','math'):
            raise ValueError('Expected grouped results')
        allowed = ['hit','miss'] + (['decline'] if r['group'] == 'supported' else [])
        key = (r['group'], *(r[m] for m in METHODS))
        r['n'] = int(r['n'])
        if key in seen or r['n'] <= 0 or not all(r[m] in allowed for m in METHODS):
            raise ValueError('Invalid outcome row')
        seen.add(key)
    if not rows:
        raise ValueError('Missing results')

    with (folder/'metrics.csv').open(encoding='utf-8', newline='') as f:
        metrics = list(csv.DictReader(f))
    tasks = [t for t in TASKS if any(r['group'] in GROUPS[t] for r in rows)]
    expected = {(t,m) for t in tasks for m in METHODS}
    for metric in metrics:
        t, m = metric['task'], metric['method']
        if (t,m) not in expected:
            raise ValueError('Unexpected or duplicate metric')
        expected.remove((t,m))
        group = [r for r in rows if r['group'] in GROUPS[t]]
        n = sum(r['n'] for r in group)
        correct = sum(r['n'] for r in group if r[m] == 'hit')
        if (n,correct) != (int(metric['n']), int(metric['correct'])):
            raise ValueError('Counts disagree with metrics')
        if t != 'math' and not 0 <= float(metric['token_f1']) <= 1:
            raise ValueError('Invalid F1')
        if t == 'math' and metric['token_f1']:
            raise ValueError('No token F1 for numbers')
    if expected:
        raise ValueError('Missing metric')
    return rows


def render(folder):
    data = json.dumps(load(folder), separators=(',', ':'))
    template = (ROOT/'viewer.html').read_text(encoding='utf-8')
    label = 'FLAN-T5 · ' if folder.resolve() == ROOT else ''
    return template.replace('@@LABEL@@', label).replace('@@OUTCOMES@@', data)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=Path('local.html'))
    args = parser.parse_args()
    page = render(args.data)
    if args.out.suffix.lower() != '.html':
        parser.error('Use a new .html file')
    with args.out.open('x', encoding='utf-8', newline='\n') as f:
        f.write(page)
    print(f'Open {args.out} in a browser.')
