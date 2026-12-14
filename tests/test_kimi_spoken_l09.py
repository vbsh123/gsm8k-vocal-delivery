from contextlib import contextmanager, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import kimi_spoken_l09 as run
from v2.utils import write_json


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, h):
        return (h,)


class Sampler:
    def sample_text_logits(self, logits):
        return logits.argmax(-1)


class Decoder:
    budget = 2048
    settings = {}

    def __init__(self):
        self.layers = [Block() for _ in range(10)]
        self.calls = []
        self.edits = []

    def generate(self, style, prompt):
        self.calls.append((style, prompt))
        for i in range(min(23, self.budget)):
            h = torch.zeros(1, 2, 4)
            at = {'sad': 0, 'angry': 18}.get(style)
            h[0, -1, 2 if i == at else 1] = 10
            if style != 'neutral':
                h[0, -1, 3] = i + 1
            y = self.layers[9](h)[0]
            if not torch.equal(h, y):
                assert not y[:, :-1].any()
                self.edits.append((style, i, y[0, -1, 3].item()))
            Sampler().sample_text_logits(y[0, -1, :3])
        return dict(response='ok', response_tokens=23)


class L09Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for module, attr, value in [(run, 'OUT', self.root / 'new'),
                                    (run.sweep, 'OUT', self.root / 'old'),
                                    (run.spoken, 'RUNS', self.root / 'archive'),
                                    (run.sweep, 'WIDTH', 4)]:
            p = patch.object(module, attr, value)
            p.start()
            self.addCleanup(p.stop)

    def test_different_positions_and_no_disagreement(self):
        model = Decoder()
        styles = ['sad', 'angry', 'identical']
        pairs = run.collect(model, Sampler, ('neutral', ''), {s: (s, '') for s in styles})
        self.assertEqual(pairs['sad'][0], 1)
        self.assertEqual(pairs['angry'][0], 19)
        self.assertEqual(pairs['angry'][1].tolist(), [0, -10, 10, 19])
        self.assertIsNone(pairs['identical'])
        self.assertEqual(model.calls.count(('sad', '')), 1)
        self.assertEqual(model.budget, 2048)
        self.assertFalse(model.layers[9]._forward_hooks)

    def test_ifeval_prior_requires_matching_protocol_and_ids(self):
        spec = dict(splits=dict(fit=['f'], test=['t']), arms={run.REUSE: ['divergence', 9, 1]},
                    target='angry', start='neutral', budget=2048, schedule='all', group='answer')
        path = run.sweep.OUT / 'scores' / f'{run.REUSE}.json'
        write_json(path, dict(protocol='p', arm=run.REUSE, ids=['t'], metrics=[{'strict_prompt': True}]))
        with patch.object(run.sweep, 'prepare', return_value=(spec, {}, 'p')):
            self.assertTrue(run.prior_scores(['f'], ['t'])[1]['t']['strict_prompt'])
            with self.assertRaises(ValueError):
                run.prior_scores(['t'], ['f'])
            spec['arms'][run.REUSE][-1] = 2
            with self.assertRaises(ValueError):
                run.prior_scores(['f'], ['t'])

    @staticmethod
    def cohort(task, out, budget):
        orders = ['tau+1', 'tau-1'] if task == 'pbif' else ['']
        controls = {}
        for q in ['f', 't']:
            for o in orders:
                for s in ('neutral', 'angry', 'sad'):
                    metrics = dict.fromkeys(run.spoken.METRICS[task], s != 'neutral')
                    controls[q, o, s] = dict(record=dict(question_id=q, style=s, order=o), metrics=metrics)
        return ['f'], ['t'], orders, {}, 'plan', 'scores', controls

    def test_full_answer_and_resume(self):
        for task in run.TASKS:
            with self.subTest(task=task):
                model = Decoder()
                write_json(run.spoken.RUNS / task / 'plan.json', dict(bank={}))
                metric = dict.fromkeys(run.spoken.METRICS[task], True)
                def checked(source, row):
                    return row['record']['style'], row['record']['question_id']
                with (patch.object(run.spoken, 'spoken_cohort', self.cohort),
                      patch.object(run.fit, 'checked_input', side_effect=checked),
                      patch.object(run, 'prior_scores', return_value=('archive', {'t': metric})),
                      patch.object(run.spoken.TASKS[task], 'score', return_value=[metric]) as scorer,
                      redirect_stdout(io.StringIO())):
                    for _ in range(2):
                        run.generate_task(model, Sampler, task)
                    self.assertFalse(run.completed(task))
                    run.score(task)
                    self.assertFalse(run.completed(task))
                    scorer.reset_mock()
                    run.score(task, final=True)
                    total = 1 if task == 'ifeval' else 4 if task == 'pbif' else 2
                    self.assertEqual(scorer.call_count, total)
                    self.assertEqual(len(model.edits), 23 * total)
                    self.assertEqual(model.calls.count(('neutral', 't')), total)
                    self.assertTrue(all(style == 'neutral' for style, _, _ in model.edits))
                    self.assertEqual({d for _, _, d in model.edits}, {1} if task == 'ifeval' else {1, 19})
                    self.assertEqual(len(run.completed(task)), (4 if task == 'pbif' else 2)
                                     * len(run.spoken.METRICS[task]))
                    if task == 'ifeval':
                        self.assertNotIn(('angry', 'f'), model.calls)
                        self.assertEqual(run.completed(task)['angry strict_prompt']['wins'], 1)
                    self.assertFalse(model.layers[9]._forward_hooks)

    def test_worker_waits_for_sweep_and_handoff(self):
        order = []
        @contextmanager
        def locked(path, wait):
            self.assertTrue(wait)
            order.append(path)
            yield

        def launch(*args, **kwargs):
            self.assertEqual(order, [run.sweep.OUT / 'worker.lock', run.HANDOFF / 'queue.lock'])
            self.assertEqual(args[0][-1], 'generate')
        with patch.object(run, 'lock', locked), patch.object(run.subprocess, 'run', side_effect=launch) as sub, \
                patch.object(run, 'summary'):
            run.worker()
            sub.assert_called_once()
