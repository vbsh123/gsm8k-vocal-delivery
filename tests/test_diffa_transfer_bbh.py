from contextlib import nullcontext, redirect_stdout
from io import StringIO
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import diffa_transfer_bbh as b


class BBHTransfer(unittest.TestCase):
    def test_partition(self):
        original = b.mix.schedule('transfer', '1/1') + list(b.six.schedule())
        new = list(b.schedule())
        self.assertEqual(len(new), 104)
        self.assertEqual(len(set(original + new)), 224)
        self.assertEqual(set(original + new), {
            b.mix.Arm(t, s, e) for s, t in permutations(b.SIZES, 2) for e in b.mix.STYLES})
        self.assertTrue(all(a.target in b.NEW for a in new[:56]))
        self.assertTrue(all(a.source in b.NEW and a.target in b.six.SIZES for a in new[56:]))
        self.assertEqual(sum(b.SIZES[a.target] for a in new), 20712)
        self.assertNotIn('gsm1k', b.SIZES)

    def test_bbh_scorer_and_resume(self):
        arm = b.mix.Arm(b.TEMPORAL, b.TRACK, 'happy')
        rows = [dict(question_id=q, prompt='prompt '+q, style='neutral', order='') for q in 'ab']
        data = {b.TRACK: dict(vectors={'happy': dict(values=[1]*4096)}),
                b.TEMPORAL: dict(rows=rows, scorer={'task': 'test'},
                                 bank={q: dict(question='item '+q, answer='(A)') for q in 'ab'},
                                 controls={'neutral': [dict.fromkeys(('strict-match', 'flexible-extract'), False)]*2})}
        model = Mock()
        model.steer.side_effect = lambda *_: nullcontext()
        model.generate.return_value = {'response': 'The answer is (A).'}
        with TemporaryDirectory() as tmp, patch.object(b, 'OUT', Path(tmp)), \
                patch.object(b.mix, 'OUT', Path(tmp)), patch.object(b.mix, 'evaluate', b.evaluate), \
                patch('diffa_bbh_mmlu.BBHScorer') as scorer, redirect_stdout(StringIO()):
            scorer.return_value.score.return_value = {
                k: [{'correct': True}]*2 for k in ('strict-match', 'flexible-extract')}
            for _ in range(2):
                b.mix.run_arm(arm, data, 'stamp', model, exclude=set())
            self.assertEqual(model.generate.call_count, 2)
            self.assertEqual(scorer.call_args.args[0], b.TEMPORAL)
            self.assertEqual(scorer.return_value.score.call_args.args[1],
                             [dict(input='item '+q, target='(A)') for q in 'ab'])
            scored = b.six.read(Path(tmp)/arm.name/'paired-summary.json')['comparisons']['neutral']
            self.assertEqual(len(scored), 2)
            self.assertEqual(scored[0]['wins'], 2)
            with self.assertRaisesRegex(ValueError, 'Incompatible answer'):
                b.mix.run_arm(arm, data, 'changed', model, exclude=set())

    def test_eta_does_not_project_bbh_speed_onto_if(self):
        import os
        with TemporaryDirectory() as tmp, patch.object(b, 'OUT', Path(tmp)):
            arm = next(b.schedule())
            folder = Path(tmp)/arm.name/'answers'
            folder.mkdir(parents=True)
            for i in range(21):
                path = folder/f'{i:03}.json'
                path.touch()
                os.utime(path, (10*i, 10*i))
            with redirect_stdout(StringIO()) as output:
                b.show_eta()
            text = output.getvalue()
            self.assertIn('9.7 GPU hours', text)
            self.assertIn('excludes targets awaiting timing data: temporal_sequences', text)
            self.assertNotIn('Reverse transfers', text)
