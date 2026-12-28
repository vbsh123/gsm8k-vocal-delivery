from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

import diffa_reasoning_vanilla as pilot
from v2.utils import digest, write_json


class VanillaReasoningTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        t = pilot.transfer
        for module, name, folder in ((pilot, 'OUT', 'new'), (pilot.extra, 'OUT', 'extra'),
                                    (t, 'NUMERIC', 'numeric'), (t, 'OUT', 'transfer'),
                                    (pilot.angry, 'OUT', 'angry'), (pilot.gsm, 'OUT', 'gsm')):
            p = patch.object(module, name, base / folder)
            p.start()
            self.addCleanup(p.stop)
        paths = {s: base / (s + '.wav') for s in ('neutral', *pilot.gsm.original.EMOTIONS)}
        audio = {}
        for k, path in paths.items():
            path.write_text(k)
            audio[k] = digest(path)
        p = patch.object(t.six, 'WAV_HASHES', audio)
        p.start()
        self.addCleanup(p.stop)
        self.ref = SimpleNamespace(paths=paths, settings={'budget': 1024})
        write_json(t.OUT / 'plan.json', dict(audio=audio, settings=self.ref.settings, layer=31,
                                            strength=1, seed=42))
        stamp = digest(t.OUT / 'plan.json')
        self.plans = {}
        for task, source, n in [('bbh_multistep', pilot.extra.OUT, 125), ('math500', t.NUMERIC, 250)]:
            ids = sorted(str(i) for i in range(2*n))
            random.Random(42).shuffle(ids)
            plan = dict(collection_ids=ids[:n], test_ids=ids[n:], task=task,
                        bank={q: dict(question='problem '+q, answer='3') for q in ids},
                        instruction='original prompt', layer=31, strength=1, seed=42,
                        settings=dict(budget=512), placement='flipped', audio=audio, group='answer',
                        schedule='all', history='neutral', fit='first-eligible-proposal-difference-v1',
                        grader=digest(pilot.ROOT / 'diffa_math500_grade.py'))
            self.plans[task] = plan
            root = source / task
            write_json(root / 'plan.json', plan)
            for i, style in enumerate(pilot.gsm.original.EMOTIONS, 1):
                if style == 'angry':
                    folder = root / 'steered-angry'
                    receipt = dict(plan=digest(root / 'plan.json'), arm='steered-angry', sign='angry-neutral')
                else:
                    folder = t.OUT / 'fits' / task / style
                    receipt = dict(run=stamp, task=task, emotion=style, budget=512)
                write_json(folder / 'protocol.json', receipt)
                torch.save(dict(direction=torch.full((4096,), float(i)), protocol=digest(folder / 'protocol.json')),
                           folder / 'direction.pt')
                dest = t.OUT / 'transfer' / t.TRACK / f'from-{task}-{style}'
                write_json(dest / 'vector.json', dict(protocol=stamp, sha256=digest(folder / 'direction.pt')))

    def test_prompts_ids_and_vectors(self):
        self.assertEqual(pilot.TASKS, ('bbh_multistep', 'math500'))
        for task, marker in zip(pilot.TASKS, ('<number>', '<answer>')):
            run, vectors = pilot.prepare(task, self.ref)
            ids = self.plans[task]['test_ids'][:100]
            self.assertEqual(run.plan['test_ids'], ids)
            self.assertEqual(set(run.plan['bank']), set(ids))
            self.assertTrue(set(ids).isdisjoint(self.plans[task]['collection_ids']))
            for row in run.rows('test_ids'):
                self.assertEqual(row['prompt'], 'Solve the math problem below. End your response with '
                                 'a final answer line in the format:\n#### '+marker+'\n\nproblem '+row['question_id'])
            self.assertEqual([v[0].item() for v in vectors.values()], [1, 2, 3, 4])
            with patch.object(pilot.gsm, 'PROMPT', 'changed'):
                with self.assertRaises(ValueError):
                    pilot.prepare(task, self.ref)

    def test_reject_changed_fit(self):
        path = pilot.transfer.OUT / 'fits/math500/happy/direction.pt'
        path.write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'Vector differs'):
            pilot.prepare('math500', self.ref)

    def test_math_grading_and_pair_ids(self):
        run, _ = pilot.prepare('math500', self.ref)
        first = run.rows('test_ids')[0]
        with patch.object(pilot.extra, 'math_grades', return_value=[{}]) as grader:
            run.score([dict(record=first, response='#### 3')])
            grader.assert_called_once_with([('3', '#### 3')])
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            pilot.report(run, [], [])

    def test_resume_and_routes(self):
        model = MagicMock()
        ans = dict(response='#### 3', response_tokens=3)
        model.generate.side_effect = [ans, RuntimeError('interrupted')]
        with patch.object(pilot, 'N', 2), redirect_stdout(StringIO()):
            run, vectors = pilot.prepare('bbh_multistep', self.ref)
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                run.answers('neutral', model)
            model.generate.reset_mock(side_effect=True)
            model.generate.return_value = ans
            scores = [dict.fromkeys(('strict-match','flexible-numeric','flexible-extract'), True)] * 2
            with patch.object(pilot.extra.gsm8k, 'score', return_value=scores):
                pilot.evaluate(run, vectors, model)
                pilot.evaluate(run, vectors, model)
            self.assertEqual(model.generate.call_count, 17)
            self.assertEqual(model.steer.call_count, 4)
            calls = model.generate.call_args_list
            self.assertEqual(calls[0].args[0], run.paths['neutral'])
            for i, style in enumerate(pilot.gsm.original.EMOTIONS):
                self.assertEqual([c.args[0] for c in calls[1+4*i:5+4*i]],
                                 [run.paths[style]]*2 + [run.paths['neutral']]*2)
                self.assertEqual(model.steer.call_args_list[i].args, (31, vectors[style], 1.0))
            self.assertTrue(all(pilot.complete(run.root / arm) for arm in pilot.gsm.ARMS))

    def test_queue_waits_for_angry_then_resumes_only_partial_gsm(self):
        with patch.object(pilot, 'lock') as lock, patch.object(pilot.gsm, 'worker') as resume:
            pilot.wait_for_gsm()
            self.assertEqual([call.args[0] for call in lock.call_args_list],
                             [pilot.angry.OUT / 'start.lock', pilot.gsm.OUT / 'start.lock'])
            self.assertTrue(all(call.kwargs['wait'] for call in lock.call_args_list))
            resume.assert_not_called()
            write_json(pilot.gsm.OUT / 'plan.json', {})
            pilot.wait_for_gsm()
            with patch.object(pilot, 'complete', return_value=True):
                pilot.wait_for_gsm()
            resume.assert_called_once()
