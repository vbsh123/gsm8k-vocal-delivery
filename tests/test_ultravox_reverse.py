import io
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ultravox_reverse as r
import ultravox_ifeval as u


class UltravoxReverseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(u, 'OUT', root))
        stack.enter_context(patch.object(r, 'OUT', root/'sweep'))
        stack.enter_context(patch.object(r, 'DEV', root/'sweep/spoken/dev'))

    def test_uses_exact_screen_neutrals_and_separate_fit(self):
        bank, hashes, dev = u.plan()
        u.o.freeze(u.OUT/'protocol.json', u.protocol(dev))
        with patch.object(u.o, 'OUT', u.OUT):
            for rec, path, _ in u.o.records(bank, hashes, dev, ('spoken',), styles=('neutral',)):
                u.o.write_json(path, dict(record=rec, scores={}))
        _, _, controls, cfg = r.plan()
        groups = cfg['groups']
        self.assertEqual(groups['dev'], dev)
        self.assertEqual([len(groups[k]) for k in ('fit', 'dev', 'test')], [126, 128, 254])
        self.assertEqual(set(sum(groups.values(), [])), set(bank))
        self.assertEqual(list(controls), [(q, 'neutral') for q in dev])
        self.assertEqual(cfg['layers'], list(range(32)))
        self.assertEqual(cfg['strength'], -1)
        self.assertEqual(set(cfg['fit_clips']), {f'{q}/{s}.wav' for q in groups['fit'] for s in ('neutral', 'angry')})
        rec['style'] = 'angry'
        u.o.write_json(path, dict(record=rec, scores={}))
        with self.assertRaisesRegex(ValueError, 'control'):
            r.plan()

    def test_cached_steps_and_stop_tokens(self):
        import torch
        layer = torch.nn.Identity()

        class Tiny:
            language_model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
            config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=1))
            device, dtype = 'cpu', torch.float32

            def __call__(self, input_ids, past_key_values=None, **kwargs):
                assert kwargs['num_logits_to_keep'] == 1 and kwargs['use_cache']
                side = int(input_ids[0, 0]) if past_key_values is None else past_key_values
                layer(torch.tensor([[[0.], [float(side)]]]))
                token = 2 if past_key_values is None else side
                logits = torch.zeros(1, 1, max(u.STOP)+1)
                logits[0, 0, token] = 1
                return SimpleNamespace(logits=logits, past_key_values=side)

        for stop in u.STOP:
            a, b = [dict(input_ids=torch.tensor([[i]])) for i in (stop, 99)]
            step, tokens, delta = r.first_difference(Tiny(), [a, b])
            self.assertEqual((step, tokens, delta.item()), (2, [stop, 99], 99-stop))
            self.assertIsNone(r.first_difference(Tiny(), [a, a])[2])
        self.assertFalse(layer._forward_hooks)

    def test_reverse_resume_and_selection(self):
        import torch
        layers = [torch.nn.Identity(), torch.nn.Identity()]
        model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)),
                                config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=1)),
                                device='cpu', dtype=torch.float32)
        cfg = dict(prompt='prompt', groups=dict(fit=['a','b'], dev=['c'], test=['d']))
        u.o.freeze(r.OUT/'protocol.json', cfg)
        def score(value):
            return {m: dict(prompt=value, instructions=[value]) for m in ('strict', 'loose')}
        controls = {('c', 'neutral'): dict(scores=score(False))}
        def generate(*args):
            x = torch.zeros(1, 3, 1)
            answer = layers[1](layers[0](x))
            self.assertFalse(answer[0, :-1].any())
            return dict(response=str(answer[0, -1].item()), output_tokens=1, token_ids=[1])
        with (patch.object(r, 'LAYERS', (0, 1)), patch.object(u, 'prepare', return_value=torch.zeros(1)),
              patch.object(r, 'first_difference', side_effect=[(None, [2, 2], None),
                           (1, [2, 3], torch.tensor([[1.], [2.]]))]) as capture,
              patch.object(u, 'generate_batch', side_effect=generate) as edited,
              patch.object(r, 'instruction_score', side_effect=lambda b,x,e: score(x == '-2.0')),
              redirect_stdout(io.StringIO())):
            for _ in range(2):
                r.sweep(model, None, dict(c={}), controls, cfg, None)
        self.assertEqual((capture.call_count, edited.call_count), (2, 2))
        self.assertEqual(r.scoring.read(r.OUT/'selection.json')['layer'], 1)
        self.assertFalse(list(r.OUT.rglob('d.json')))
        self.assertFalse(any(layer._forward_hooks for layer in layers))
