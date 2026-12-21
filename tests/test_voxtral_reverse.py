import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import voxtral_reverse as r
import voxtral_screen as v


class VoxtralReverse(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = Path(folder.name)
        for obj, name, path in [(v, 'OUT', out), (r, 'OUT', out/'reverse'),
                                (r, 'DEV', out/'reverse/written/dev')]:
            mock = patch.object(obj, name, path)
            mock.start()
            self.addCleanup(mock.stop)

    def test_written_split_and_exact_screen_reuse(self):
        bank, job, settings = r.plan()
        split = settings['groups']
        self.assertEqual([len(split[k]) for k in ('fit', 'dev', 'test')], [126, 128, 254])
        self.assertEqual(set(sum(split.values(), [])), set(bank))
        orig = r.scoring.read(v.OUT/'protocol.json')['splits']['ifeval']
        self.assertEqual(split['test'], orig['test'])
        self.assertEqual(split['dev'][:64], orig['dev'])
        self.assertEqual(settings['layers'], list(range(30)))
        self.assertEqual(settings['strength'], -1)
        _, jobs, parent = v.plan()
        for j in jobs:
            if j['task'] == 'ifeval' and j['placement'] == 'written':
                self.assertEqual(j, job(j['q'], j['style']))
        self.assertEqual(settings['parent'], parent)
        self.assertEqual(r.plan()[2], settings)

    def test_first_disagreement_eos_and_hooks(self):
        import torch
        layers = [torch.nn.Identity(), torch.nn.Identity()]

        class Toy:
            language_model = SimpleNamespace(model=SimpleNamespace(layers=layers))
            config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=1))
            device, dtype = 'cpu', torch.float32

            def __call__(self, input_ids, past_key_values=None, **kwargs):
                side = input_ids[0, 0].item() if past_key_values is None else past_key_values
                token = 1 if past_key_values is None else 2 + side
                x = torch.tensor([[[99.], [float(side)]]])
                layers[1](layers[0](x)*3)
                logits = torch.zeros(1, 1, 4)
                logits[0, 0, token] = 1
                return SimpleNamespace(logits=logits, past_key_values=side)

        a, b = [dict(input_ids=torch.tensor([[i]])) for i in range(2)]
        step, tokens, delta = r.first_difference(Toy(), [a, b])
        self.assertEqual((step, tokens), (2, [2, 3]))
        self.assertEqual(delta.tolist(), [[1.], [3.]])
        self.assertIsNone(r.first_difference(Toy(), [a, a])[2])
        with patch.object(v, 'BUDGET', 1):
            self.assertIsNone(r.first_difference(Toy(), [a, b])[2])
        self.assertFalse(any(layer._forward_hooks for layer in layers))

    def test_reverse_only_last_position_including_prefill_and_hook_cleanup(self):
        import torch
        layer = torch.nn.Identity()
        vector = torch.tensor([1., -2.])

        def generate(*args):
            for length in (4, 1):
                x = torch.zeros(1, length, 2)
                result = layer(x)
                self.assertTrue(torch.equal(result[0, -1], -vector))
                self.assertFalse(result[:, :-1].any())
                self.assertFalse(x.any())
            return dict(token_ids=[5, 2])

        with patch.object(v, 'generate_batch', side_effect=generate):
            r.reverse(None, None, None, layer, vector)
        with patch.object(v, 'generate_batch', side_effect=RuntimeError), self.assertRaises(RuntimeError):
            r.reverse(None, None, None, layer, vector)
        self.assertFalse(layer._forward_hooks)

    def test_resume_and_selection_exclude_test_and_non_divergent_pairs(self):
        import torch
        model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=[0, 1])),
                                config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=1)),
                                device='cpu', dtype=torch.float32)
        settings = dict(parent='screen', groups=dict(fit=['a', 'b'], dev=['c', 'd'], test=['z']))
        v.freeze(r.OUT/'protocol.json', settings)
        bank = dict(c=1, d=2)
        job = lambda q, style: dict(q=q, style=style)
        controls = lambda j, parent: dict(response='0') if j['q'] == 'c' else None
        def score(item, response, evaluator):
            return {mode: dict(prompt=response == '1', instructions=[response == '1'])
                    for mode in ('strict', 'loose')}
        def edit(model, processor, batch, layer, vector):
            self.assertEqual(vector.item(), layer+1)
            return dict(response=str(layer), output_tokens=1)

        with (patch.object(r, 'LAYERS', (0, 1)), patch.object(v, 'inputs', return_value=torch.zeros(1)),
              patch.object(r, 'first_difference', side_effect=[(None, [2, 2], None),
                           (1, [3, 4], torch.tensor([[1.], [2.]]))]) as capture,
              patch.object(r, 'instruction_score', side_effect=score),
              patch.object(v, 'saved', side_effect=controls),
              patch.object(v, 'generate_batch', return_value=dict(response='0')) as base,
              patch.object(r, 'reverse', side_effect=edit) as generate, redirect_stdout(io.StringIO())):
            for _ in range(2):
                r.sweep(model, None, bank, job, settings, None)
            self.assertEqual(capture.call_count, 2)
            self.assertEqual(generate.call_count, 4)
            base.assert_called_once()
            self.assertEqual(r.scoring.read(r.OUT/'selection.json')['layer'], 1)
            self.assertFalse(list(r.OUT.rglob('z.json')))
