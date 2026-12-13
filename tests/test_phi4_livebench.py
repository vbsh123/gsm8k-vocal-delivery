from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import phi4_livebench as run


class LiveBenchTests(unittest.TestCase):
    def test_balanced_and_separate_articles(self):
        bank = {f'{t}-{i}': dict(task=t, prompt=f'a-------{t} {i}-------b')
                for t in run.livebench.TASKS for i in range(50)}
        bank['summarize-1']['prompt'] = 'c------- simplify   3-------d'
        split = run.split(bank)
        self.assertEqual(split, run.split(dict(reversed(bank.items()))))
        self.assertEqual(set(split['fit'] + split['test']), set(bank))
        for ids in split.values():
            self.assertEqual(Counter(bank[q]['task'] for q in ids), dict.fromkeys(run.livebench.TASKS, 25))
            self.assertEqual('summarize-1' in ids, 'simplify-3' in ids)

    def test_no_implicit_synthesis(self):
        with patch.object(run.recordings, 'audio') as synth:
            with self.assertRaisesRegex(RuntimeError, 'synthesize-missing'):
                run.materialize({}, {'a': {}}, False)
            synth.assert_not_called()

    def test_fit_reuse_resume_and_negative_edits_on_neutral(self):
        ids = dict(fit=['a', 'b'], test=['c'])
        records = [dict(question_id=q, style=s, clip=q+s, prompt=run.phi.INSTRUCTION)
                   for q in 'abc' for s in run.STYLES]
        hashes = {r['clip']: r['clip'] for r in records}
        calls = []

        def generate(row, **kwargs):
            key = row['audio_sha256']
            calls.append(key)
            if kwargs.get('collect'):
                self.assertEqual(kwargs['capture_layers'], [11])
                delta = run.STYLES.index(key[1:]) * (1 if key[0] == 'a' else 3)
                means = torch.zeros(1, 2, 3072)
                means[0, 0] = 100 + delta
                return dict(response=key, response_tokens=1, means=means)
            if kwargs:
                self.assertEqual(key, 'cneutral')
                self.assertEqual((kwargs['group'], kwargs['target'], kwargs['strength']), ('answer', 11, -1))
                self.assertTrue(torch.all(kwargs['direction'] == 2*(len(calls)-15)))
            return dict(response=key, response_tokens=1)

        with TemporaryDirectory() as tmp, patch.object(run, 'OUT', Path(tmp)), redirect_stdout(StringIO()), \
                patch.object(run, 'inputs', return_value=(dict(records=records), ids, hashes, 'h')):
            run.experiment(generate)
            self.assertEqual(len(calls), 19)
            self.assertEqual(run.phi.answer(Path(tmp), 'a', 'sad', 'h'), 'asad')
            (Path(tmp)/'answers'/'sad'/'a.json').unlink()
            run.experiment(generate)
            self.assertEqual(len(calls), 19)
            self.assertEqual(run.phi.answer(Path(tmp), 'a', 'sad', 'h'), 'asad')
            with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
                run.report(final=True)
