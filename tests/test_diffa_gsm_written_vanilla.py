from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

import diffa_gsm_written_vanilla as pilot
from v2.utils import digest, write_json


class VanillaTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        original = pilot.original
        paths = {s: base / s for s in ('neutral', *original.EMOTIONS)}
        for s, f in paths.items():
            f.write_text(s)
        ref = SimpleNamespace(settings={'budget': 1024}, paths=paths)
        for p in (patch.object(pilot, 'OUT', base / 'pilot'),
                  patch.object(original, 'OUT', base / 'original'),
                  patch.object(original.divergence, 'cohort', return_value=ref)):
            p.start()
            self.addCleanup(p.stop)
        self.source = original.task_root('gsm8k')
        self.plan = original.make_plan('gsm8k', original.full_gsm8k(), {'budget': 512}, paths)
        write_json(self.source / 'plan.json', self.plan)
        for i, style in enumerate(original.EMOTIONS, 1):
            folder = self.source / style
            write_json(folder / 'protocol.json', dict(plan=digest(self.source / 'plan.json'),
                       arm=style, sign=style + '-neutral'))
            torch.save(dict(protocol=digest(folder / 'protocol.json'), direction=torch.full((4096,), float(i))),
                       folder / 'direction.pt')

    def test_frozen_subset_and_prompt(self):
        run, vectors = pilot.prepare()
        self.assertEqual(run.plan['test_ids'], self.plan['test_ids'][:100])
        self.assertTrue(set(run.plan['bank']).isdisjoint(self.plan['collection_ids']))
        self.assertEqual(len(vectors), 4)
        for r in run.rows('test_ids'):
            self.assertEqual(r['prompt'], 'Solve the math problem below. End your response with a final '
                             'answer line in the format:\n#### <number>\n\n' +
                             self.plan['bank'][r['question_id']]['question'])
        with patch.object(pilot, 'PROMPT', 'changed'):
            with self.assertRaises(ValueError):
                pilot.prepare()

    def test_changed_fit_rejected(self):
        write_json(self.source / 'angry/protocol.json', {'sign': 'neutral-angry'})
        with self.assertRaisesRegex(ValueError, 'original angry protocol'):
            pilot.prepare()

    def test_routes_resume_and_pairing(self):
        run, vectors = pilot.prepare()
        run.plan['test_ids'] = run.plan['test_ids'][:2]
        model = MagicMock()
        answer = dict(response='#### 4', response_tokens=4)
        model.generate.side_effect = [answer, RuntimeError('interrupted')]
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            run.answers('neutral', model)
        model.generate.reset_mock(side_effect=True)
        model.generate.return_value = answer
        def score(rows):
            return [dict.fromkeys(('strict-match', 'flexible-extract', 'flexible-numeric',
                                   'format-compliant'), True) for _ in rows]
        with patch.object(run, 'score', side_effect=score), redirect_stdout(StringIO()):
            pilot.evaluate(run, vectors, model)
            pilot.evaluate(run, vectors, model)
        self.assertEqual(model.generate.call_count, 17)
        self.assertEqual(model.generate.call_args_list[0].args[0], run.paths['neutral'])
        self.assertEqual(len(pilot.ARMS), 9)
        self.assertEqual(model.steer.call_count, 8)
        for i, style in enumerate(pilot.original.EMOTIONS):
            calls = model.generate.call_args_list[1+4*i:5+4*i]
            self.assertEqual([c.args[0] for c in calls], [run.paths[style]]*2 + [run.paths['neutral']]*2)
            self.assertEqual(model.steer.call_args_list[i].args, (31, vectors[style], 1.0))
            saved = run.answers('audio-' + style, live=True)
            self.assertTrue(all(x['vector'] is None for x in saved))
        with self.assertRaises(ValueError):
            pilot.report(saved, saved[:1])

    def test_equations_are_distinct(self):
        self.assertFalse(pilot.multiple_calculations('1 + 2 = 3\n1+2=3\n#### 3'))
        self.assertTrue(pilot.multiple_calculations(r'1 + 2 = 3, 3 \times 4 = 12'))
