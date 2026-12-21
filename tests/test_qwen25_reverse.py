from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import qwen25_reverse as r


class Layer(torch.nn.Module):
    def forward(self, x):
        return x, 'cache'


class ReverseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, value in [('OUT', Path(tmp.name)), ('LAYERS', (0, 1)), ('BUDGET', 4)]:
            ctx = patch.object(r, name, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.layers = [Layer(), Layer()]
        self.model = NS(
            thinker=NS(model=NS(layers=self.layers), config=NS(text_config=NS(hidden_size=2))),
            config=NS(thinker_config=NS(audio_token_index=9)), device='cpu', dtype=torch.float32)
        self.inputs = lambda q, s: NS(q=q, style=s, input_ids=torch.tensor([[1, 9, 9, 2]]))

    def test_split(self):
        bank, groups, hashes = r.plan()
        self.assertEqual(groups, r.plan()[1])
        self.assertEqual([len(groups[k]) for k in ('fit', 'dev', 'test')], [126, 128, 254])
        self.assertEqual(set(sum(groups.values(), [])), set(bank))
        pilot = r.random.Random(42).sample(sorted(bank), 200)
        self.assertFalse(set(groups['test']).intersection(pilot))
        self.assertTrue(set(groups['fit']).issubset(pilot))
        self.assertTrue(all((q, s) in hashes for q in groups['fit'] for s in r.STYLES))

    def test_capture_uses_prediction_before_token_and_counts_eos(self):
        def generate(model, processor, x, budget):
            emotional = x.style == 'terrified'
            for j in range(3 if emotional else 2):
                for k, layer in enumerate(self.layers):
                    h = torch.zeros(1, 4 if j == 0 else 1, 2)
                    h[:, -1] = (j+1)*(k+1)*emotional
                    layer(h)
            return 'same decoded text', [7, 8, 99] if emotional else [7, 99]
        with patch.object(r.qwen, 'generate_tokens', side_effect=generate):
            _, step, delta = r.fit_pair(self.model, None, self.inputs, 'q')
        self.assertEqual(step, 2)
        self.assertEqual(delta.tolist(), [[2, 2], [4, 4]])
        self.assertFalse(any(layer._forward_hooks for layer in self.layers))

    def test_first_token_uses_last_prefill_position_and_cleans_up_on_error(self):
        def generate(model, processor, x, budget):
            h = torch.full((1, 4, 2), 55.)
            h[0, -1] = 4 if x.style == 'terrified' else 2
            for layer in self.layers:
                layer(h)
            return 'first', [int(h[0, -1, 0])]
        with patch.object(r.qwen, 'generate_tokens', side_effect=generate):
            _, step, delta = r.fit_pair(self.model, None, self.inputs, 'q')
        self.assertEqual(step, 1)
        self.assertEqual(delta.tolist(), [[2, 2], [2, 2]])
        with patch.object(r.qwen, 'generate_tokens', side_effect=RuntimeError('fail')), self.assertRaises(RuntimeError):
            r.capture(self.model, None, self.inputs('q', 'neutral'))
        self.assertFalse(any(layer._forward_hooks for layer in self.layers))

    def test_resume_and_exclude_identical(self):
        def pair(model, processor, inputs, q):
            return ({}, 1, torch.ones(2, 2)) if q == 'a' else ({}, None, None)
        with patch.object(r, 'fit_pair', side_effect=pair) as fake, redirect_stdout(io.StringIO()):
            for _ in range(2):
                v = r.fit(self.model, None, self.inputs, ['a', 'b'], 'v1')
                self.assertTrue(torch.equal(v, torch.ones(2, 2)))
            self.assertEqual(fake.call_count, 2)
            self.assertEqual(r.scoring.read(r.OUT/'fit.json')['pairs'], 1)
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                r.fit(self.model, None, self.inputs, ['a', 'b'], 'v2')

    def test_dev_and_test_steer_only_one_layer_on_neutral_and_resume(self):
        calls = []
        def generate(model, processor, x, budget):
            self.assertEqual(x.style, 'neutral')
            if x.q == 'test':
                self.assertTrue((r.OUT/'neutral/selection.json').exists())
            for n in (4, 1):
                edited = []
                for i, layer in enumerate(self.layers):
                    h, cache = layer(torch.zeros(1, n, 2))
                    self.assertEqual(cache, 'cache')
                    self.assertFalse(h[:, :-1].any())
                    if h[0, -1].any():
                        self.assertEqual(h[0, -1].tolist(), [-1., -1.])
                        edited.append(i)
                self.assertLessEqual(len(edited), 1)
            calls.append((x.q, edited))
            return str(edited), [3, 99]
        def score(example, text, evaluator):
            passed = text == '[1]'
            return {mode: dict(prompt=passed, instructions=[True, passed]) for mode in ('strict', 'loose')}
        groups = dict(fit=['a'], dev=['dev'], test=['test'])
        with patch.object(r, 'fit_pair', return_value=({}, 1, torch.ones(2, 2))), \
                patch.object(r.qwen, 'generate_tokens', side_effect=generate), \
                patch.object(r, 'instruction_score', side_effect=score), redirect_stdout(io.StringIO()):
            for _ in range(2):
                r.experiment(self.model, None, self.inputs, dict(dev={}, test={}), groups, None, 'v')
        self.assertEqual(calls, [('dev', []), ('dev', [0]), ('dev', [1]), ('test', []), ('test', [1])])
        results = r.scoring.read(r.OUT/'neutral/test/paired.json')
        self.assertEqual(list(results), ['1'])
        self.assertEqual(results['1']['strict_prompt']['gain_pp'], 100)
        self.assertEqual(results['1']['loose_instructions']['gain_pp'], 50)
