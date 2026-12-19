import csv
from pathlib import Path
import tempfile
import unittest

from build import ROOT, load, render
from evaluate import grade, norm, score, value, write_summary


def record(**updates):
    row = dict(id='x', task='passage', answers='["blue"]', zero='red', one='blue', lora='blue')
    return {**row, **updates}


class EvaluationTests(unittest.TestCase):
    def test_normalization_and_alias(self):
        self.assertEqual(norm('  ＦＯＧ  Bank\n'), 'fog bank')
        self.assertEqual(grade('short', {'fog', 'fog bank'}, 'FoG'), ('hit', 1.0))
        self.assertEqual(grade('short', {'fog'}, 'fog!'), ('miss', 2/3))

    def test_declines(self):
        ref = {'unanswerable'}
        self.assertEqual(grade('passage', ref, '  UNANSWERABLE'), ('hit', 1.0))
        self.assertEqual(grade('passage', ref, 'probably unanswerable'), ('miss', 0.))
        self.assertEqual(grade('passage', {'west'}, 'unanswerable')[0], 'decline')
        self.assertEqual(grade('passage', {'west'}, '')[0], 'miss')

    def test_numbers(self):
        self.assertEqual(value('−1,000 / 4'), -250)
        self.assertEqual(grade('math', {'1/4'}, '0.250001'), ('hit', None))
        self.assertEqual(grade('math', {'1/4'}, '0.250002'), ('miss', None))
        for answer in ['1/0','5 dollars','2+2','3e999999','']:
            self.assertIsNone(value(answer))

    def test_malformed_rows(self):
        for rows in [[], [record(), record()], [record(task='unknown')], [record(id=' ')],
                     [record(answers='[]')], [record(answers='["blue","UNANSWERABLE"]')],
                     [record(one=None)], [record(task='math')]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                score(rows)

    def test_published_counts(self):
        data = load(ROOT)
        self.assertEqual(sum(r['n'] for r in data), 1007)
        subset = [r for r in data if r['group'] in ('supported', 'unsupported')]
        def count(test):
            return sum(r['n'] for r in subset if test(r))
        self.assertEqual(count(lambda r: r['zero']!='hit' and r['lora']=='hit'), 34)
        self.assertEqual(count(lambda r: r['zero']=='hit' and r['lora']!='hit'), 12)
        self.assertEqual(count(lambda r: r['zero']=='hit' and r['lora']=='decline'), 5)
        self.assertEqual(count(lambda r: r['group']=='unsupported' and r['lora']=='hit'), 28)

    def test_summary_has_no_raw_content(self):
        row = record(id='not-for-export', one='private prediction')
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'summary'
            write_summary(out, *score([row]))
            page = render(out)
            for fragment in ['not-for-export','private prediction','@@OUTCOMES@@','FLAN-T5']:
                self.assertNotIn(fragment, page)
            with self.assertRaises(FileExistsError):
                write_summary(out, *score([row]))

    def test_mismatched_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'summary'
            write_summary(out, *score([record()]))
            f = out/'metrics.csv'
            f.write_text(f.read_text().replace('zero,1,0', 'zero,1,1'), encoding='utf-8')
            with self.assertRaises(ValueError):
                load(out)

    def test_example(self):
        with (ROOT/'example.csv').open(encoding='utf-8', newline='') as f:
            groups, metrics = score(csv.DictReader(f))
        self.assertEqual(sum(groups.values()), 6)
        self.assertEqual(len(metrics), 9)
        self.assertEqual(groups['supported','hit','hit','decline'], 1)

    def test_offline_page(self):
        self.assertEqual((ROOT/'explore.html').read_text(encoding='utf-8'), render(ROOT))


if __name__ == '__main__':
    unittest.main()
