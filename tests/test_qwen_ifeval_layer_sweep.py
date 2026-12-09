from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import qwen_ifeval_layer_sweep as sweep


class DecoderBlock(torch.nn.Module):
    def forward(self, x):
        return x, "cache"


class LayerSweepTests(unittest.TestCase):
    def setUp(self):
        self.layer = DecoderBlock()
        self.h = torch.arange(10, dtype=torch.float).reshape(1, 5, 2)
        self.mask = torch.tensor([[False, True, True, False, False]])
        self.delta = torch.tensor([1., 3.])

    def test_edits_exactly_one_group_and_subtracts_vector(self):
        for group in sweep.GROUPS:
            with self.subTest(group=group), sweep.edit(self.layer, group, self.delta, self.mask):
                pref, cache = self.layer(self.h)
                step, _ = self.layer(self.h[:, :1])
                expected = self.h.clone()
                if group == "audio":
                    expected[self.mask] -= self.delta
                else:
                    expected[:, -1] -= self.delta
                self.assertTrue(torch.equal(pref, expected))
                self.assertTrue(torch.equal(step, self.h[:, :1] if group == "audio" else self.h[:, :1] - self.delta))
                self.assertEqual(cache, "cache")
            self.assertFalse(self.layer._forward_hooks)

    def test_capture_means_use_native_prefill_and_decode(self):
        model = SimpleNamespace(config=SimpleNamespace(thinker_config=SimpleNamespace(audio_token_index=9)))
        inputs = SimpleNamespace(input_ids=torch.tensor([[1, 9, 9, 2, 3]]))
        def decode(*args):
            self.layer(self.h)
            self.layer(self.h[:, :1])
            return "text", 2
        with patch.object(sweep.qwen, "generate_prepared", side_effect=decode):
            text, means = sweep.capture(model, None, inputs, [self.layer])
        self.assertEqual(text, "text")
        self.assertTrue(torch.equal(means["audio"][0], self.h[self.mask].mean(0)))
        self.assertTrue(torch.equal(means["answer"][0], (self.h[0, -1] + self.h[0, 0]) / 2))
        self.assertFalse(self.layer._forward_hooks)

    def test_paired_fit_and_evaluation_split(self):
        ids = [f"q{i}" for i in range(200)]
        fit, test = sweep.split(ids)
        self.assertEqual(sweep.split(list(reversed(ids))), (fit, test))
        self.assertEqual((len(fit), len(test), len(set(fit) & set(test))), (100, 100, 0))
        self.assertEqual(set(fit + test), set(ids))
        self.assertEqual(len(sweep.LAYERS) * len(sweep.GROUPS) * len(test), 5600)
