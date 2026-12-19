"""Score three aligned QA runs. Persist only aggregate outcomes and metrics."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import chain
import json
from pathlib import Path
import re
import unicodedata

METHODS = ('zero', 'one', 'lora')
TASKS = ('passage', 'short', 'math')
ABSTAIN = 'unanswerable'
ATOM = r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?(?:[eE][+-]?\d+)?'
DECIMAL = rf'(?:{ATOM}|[+-]?\.\d+(?:[eE][+-]?\d+)?)'


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def value(text):
    """Parse a number or ratio without accepting arbitrary expressions or units."""
    text = norm(text).replace('−', '-')
    if len(text) > 256 or not re.fullmatch(rf'{DECIMAL}(?:\s*/\s*{DECIMAL})?', text):
        return None
    if any(abs(int(e)) > 1000 for e in re.findall(r'e([+-]?\d+)', text)):
        return None
    parts = [Fraction(t.strip().replace(',', '')) for t in text.split('/')]
    if len(parts) == 1:
        return parts[0]
    return parts[0]/parts[1] if parts[1] else None


def tokens(s):
    return Counter(re.findall(r'\w+|[^\w\s]', s))


def grade(task, references, prediction):
    """Return the outcome and token F1. On unsupported items a correct decline is a hit."""
    if task == 'math':
        got = value(prediction)
        targets = [t for text in references if (t := value(text)) is not None]
        if not targets:
            raise ValueError("Missing numeric reference")
        ok = got is not None and any(abs(got-t) <= Fraction(1, 10**6) for t in targets)
        return ('hit' if ok else 'miss'), None

    answer = norm(prediction)
    if answer in references:
        return 'hit', 1.0
    if ABSTAIN in references:
        return 'miss', 0.0
    guess = tokens(answer)
    best = 0.
    for ref in references:
        gold = tokens(ref)
        overlap = (gold & guess).total()
        if overlap:
            best = max(best, 2*overlap/(gold.total()+guess.total()))
    state = 'decline' if answer == ABSTAIN and task == 'passage' else 'miss'
    return state, best


def score(rows):
    """Each row supplies a unique ID, a task, a list of accepted answers and three predictions."""
    seen, counts = set(), Counter()
    sums = defaultdict(float)
    for line, r in enumerate(rows, 2):
        if None in r or any(not isinstance(r.get(k), str) for k in ('id', 'task', 'answers', *METHODS)):
            raise ValueError(f"Incomplete row {line}")
        key = r['id'].strip()
        if not key or key in seen:
            raise ValueError(f"Missing or duplicate ID at row {line}")
        seen.add(key)
        task = r['task']
        if task not in TASKS:
            raise ValueError(f"Unknown task at row {line}")
        refs = json.loads(r['answers'])
        if not isinstance(refs, list) or not refs or any(not isinstance(s, str) or not norm(s) for s in refs):
            raise ValueError(f"Expected a nonempty JSON array of answers at row {line}")
        refs = set(map(norm, refs))
        if ABSTAIN in refs and (len(refs) != 1 or task != 'passage'):
            raise ValueError(f"Ambiguous abstention reference at row {line}")
        group = task
        if task == 'passage':
            group = 'unsupported' if ABSTAIN in refs else 'supported'
        outcomes = []
        for method in METHODS:
            state, partial = grade(task, refs, r[method])
            sums[task, method] += partial or 0.
            outcomes.append(state)
        counts[(group, *outcomes)] += 1
    if not counts:
        raise ValueError("No rows to evaluate")

    totals = []
    for task in TASKS:
        groups = ('supported', 'unsupported') if task == 'passage' else (task,)
        subset = [(key, n) for key, n in counts.items() if key[0] in groups]
        total = sum(n for _, n in subset)
        if total:
            for j, method in enumerate(METHODS, 1):
                hits = sum(n for key, n in subset if key[j] == 'hit')
                f1 = '' if task == 'math' else f'{sums[task, method]/total:.8f}'
                totals.append((task, method, total, hits, f1))
    return counts, totals


def write_summary(folder, counts, totals):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for file, header, data in [
        ('outcomes.csv', ['group', *METHODS, 'n'], [(*k, n) for k,n in sorted(counts.items())]),
        ('metrics.csv', ['task','method','n','correct','token_f1'], totals),
    ]:
        with (folder/file).open('w', encoding='utf-8', newline='') as f:
            csv.writer(f, lineterminator='\n').writerows(chain([header], data))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('csv_file', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    with args.csv_file.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['id', 'task', 'answers', *METHODS]:
            parser.error("Expected columns id,task,answers,zero,one,lora")
        counts, totals = score(reader)
    write_summary(args.out, counts, totals)
    for task, method, n, hits, f1 in totals:
        print(f'{task:10} {method:6}  {hits}/{n}   {hits/n:.2%}')
