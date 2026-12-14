import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

import kimi_ifeval_1k_sweep as run


class Sampler:
    def sample_text_logits(self, logits):
        return logits.argmax(-1)


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, h):
        return (h,)


class Decoder:
    budget = 1024

    def __init__(self):
        self.layers = [Layer() for _ in range(28)]
        self.calls = []

    def generate(self, style, question):
        self.calls.append((self.budget, style, question))
        index, length = question
        tokens = []
        for i in range(min(length, self.budget)):
            h = torch.zeros(1, 3, 5)
            h[0, -1, 2 if style == 'angry' and i == index else 1] = 10
            h[0, -1, 4] = sum(tokens)
            for layer in self.layers:
                if style == 'angry':
                    h[0, -1, 3] += i + 1
                h = layer(h)[0]
            tokens.append(Sampler().sample_text_logits(h[0, -1, :3]).item())
        return dict(response=str(tokens), response_tokens=len(tokens))


def inputs(index, length):
    return [(s, (index, length)) for s in run.STYLES]


class FreshSweepTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for manager in (patch.object(run, 'OUT', self.root), patch.object(run.fit, 'SOURCE', self.root),
                        redirect_stdout(io.StringIO())):
            manager.__enter__()
            self.addCleanup(manager.__exit__, None, None, None)
        self.model = Decoder()

    def test_full_budget_native_tokens_and_prefix(self):
        for index, length in ((19, 24), (0, 7), (None, 3), (1024, 1026)):
            args = inputs(index, length)
            self.model.calls.clear()
            record, delta = run.collect(self.model, Sampler, args)
            self.assertEqual(self.model.calls[:2], [(1024, s, (index, length)) for s in run.STYLES])
            if index is None or index >= 1024:
                self.assertIsNone(record['prediction'])
                self.assertIsNone(delta)
            else:
                self.assertEqual(record['prediction'], index+1)
                self.assertEqual(record['tokens'], [1, 2])
                self.assertEqual(delta[12, 3], 13*(index+1))
                self.assertEqual(delta[12, 4], 0)
                self.assertEqual(len(delta), 28)
            self.assertEqual(self.model.budget, 1024)
            self.assertFalse(any(l._forward_hooks for l in self.model.layers))
        self.model.budget = 2048
        with self.assertRaises(ValueError):
            run.collect(self.model, Sampler, inputs(0, 5))

    def test_new_bank_resume_and_denominators(self):
        records = {(q, s): (s, desc) for q, desc in [('a', (0, 7)), ('b', (None, 2)), ('c', (2, 6))]
                   for s in run.STYLES}
        args = (self.model, Sampler, ['a', 'b', 'c'], records, 'hash')
        original = run.collect
        def interrupt(*args):
            if args[-1][0][1][0] == 2:
                raise InterruptedError
            return original(*args)
        with patch.object(run, 'collect', side_effect=interrupt), self.assertRaises(InterruptedError):
            run.directions(*args)
        with patch.object(run, 'collect', wraps=original) as collect:
            bank = run.directions(*args)
            self.assertEqual(collect.call_count, 1)
        self.assertEqual(bank[:,3].tolist(), list(range(2,57,2)))
        with patch.object(self.model, 'generate', side_effect=AssertionError):
            self.assertTrue(torch.equal(run.directions(*args), bank))
        with self.assertRaises(ValueError):
            run.directions(*args[:-1], 'wrong')

    def test_select_only_complete_dev_and_preserve_method(self):
        results = {a: {m: dict(pairs=64, steered_correct=18) for m in run.overnight.METRICS}
                   for a in run.DEV}
        with self.assertRaises(ValueError):
            run.choose(results, 65)
        with self.assertRaises(ValueError):
            run.choose(dict(list(results.items())[1:]), 64)
        winner = 'divergence-first-x1.5'
        results[winner]['strict_prompt']['steered_correct'] = 19
        results['divergence-all-x2']['strict_prompt']['steered_correct'] = 19
        self.assertEqual(run.choose(results, 64), winner)
        results['divergence-all-x2']['loose_prompt']['steered_correct'] = 20
        self.assertEqual(run.choose(results, 64), 'divergence-all-x2')
        plan = run.layer_plan(winner)
        self.assertEqual({a[1] for a in plan.values()}, set(range(28)))
        self.assertEqual({(a[0], a[2]) for a in plan.values()}, {('first', 1.5)})

    def test_schedules(self):
        self.assertEqual(set(run.DEV), {f'divergence-{schedule}-x{s}'
                                        for s in (0.5, 1, 1.5, 2) for schedule in ('first', 'all')})
        for schedule in ('first', 'all'):
            vectors = torch.ones(5)
            h = torch.zeros(1, 3, 5)
            changed = []
            with run.intervention(self.model, [schedule, 7, 2], vectors):
                for i in range(20):
                    y = self.model.layers[7](h)[0]
                    if y.any():
                        self.assertFalse(y[0, :-1].any())
                        self.assertEqual(y[0, -1, 0], 2)
                        changed.append(i)
            self.assertEqual(changed, list(range(20)) if schedule == 'all' else [0])
            self.assertFalse(self.model.layers[7]._forward_hooks)

    def test_matched_scoring_uses_new_controls_and_freezes(self):
        run.write_json(self.root / 'plan.json', dict(bank={}))
        arms = {'divergence-all-x1': ['all', 12, 1]}
        spec = dict(splits=dict(dev=['q']))
        records = {('q', s): (s, (0, 3)) for s in run.STYLES}
        vectors = torch.tensor([[0., -10., 10., 0., 0.]]).repeat(28, 1)
        run.fit.save_tensor(self.root / 'vectors.pt', vectors)
        def mock_score(cache, bank, rows):
            return [dict.fromkeys(run.overnight.METRICS, r['response'].startswith('[2')) for r in rows]
        with patch.object(run, 'DEV', arms), patch.object(run.fit.ifeval, 'score', mock_score):
            with self.assertRaises(ValueError):
                run.selection(spec, 'abc', final=True)
            self.assertFalse((self.root / 'selection.json').exists())
            for _ in range(2):
                run.evaluate(self.model, records, 'dev', ['q'], 'abc', arms, vectors)
            self.assertEqual([v[1] for v in self.model.calls], ['neutral', 'angry', 'neutral'])
            scores, selection = run.selection(spec, 'abc', final=True)
            self.assertEqual(selection['winner'], 'divergence-all-x1')
            result = scores[selection['winner']]['strict_prompt']
            self.assertEqual((result['wins'], result['recovered'], result['angry']), (1, 1, 1))
            self.assertEqual(run.selection(spec, 'abc'), (scores, selection))
            with self.assertRaises(ValueError):
                run.selection(spec, 'other')

    def test_end_to_end_two_stages_and_resume(self):
        run.write_json(self.root / 'plan.json', dict(bank={}))
        spec = dict(splits=dict(fit=['f'], dev=['d'], test=['t']))
        records = {(q, s): (s, (1, 6)) for s in run.STYLES for q in 'fdt'}
        def scorer(cache, bank, rows):
            return [dict.fromkeys(run.overnight.METRICS, '2' in r['response']) for r in rows]

        with patch.object(run.fit.ifeval, 'score', scorer):
            for i in range(2):
                v = run.directions(self.model, Sampler, ['f'], records, 'pilot')
                run.evaluate(self.model, records, 'dev', ['d'], 'pilot', run.DEV, v)
                _, decision = run.selection(spec, 'pilot', final=True)
                receipt = run.digest(self.root / 'selection.json')
                run.evaluate(self.model, records, 'test', ['t'], receipt, decision['arms'], v)
                result = run.score('test', ['t'], receipt, decision['arms'], final=True)
                self.assertEqual(len(result), 28)
                if i == 0:
                    self.model.calls.clear()
                else:
                    self.assertFalse(self.model.calls)
