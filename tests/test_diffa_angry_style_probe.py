import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

import diffa_angry_style_probe as probe


class StyleProbeTests(unittest.TestCase):
    def test_heldout_ranking_is_invariant_to_question_offset(self):
        rng = torch.Generator().manual_seed(12)
        h = torch.randn(30, 5, 4, 10, generator=rng)
        h[:, 0, :, 0] += 7
        axes = probe.fit_axes(h[:20])
        shifted = h + torch.randn(30, 1, 4, 10, generator=rng) * 10
        torch.testing.assert_close(axes, probe.fit_axes(shifted[:20]), atol=1e-5, rtol=1e-5)
        scores = shifted[20:, :, 0].double() @ axes[0, 2]
        self.assertEqual(probe.metrics(scores)["top1"], 1.0)
        self.assertAlmostEqual(probe.metrics(torch.zeros(1, 5))["top1"], .2)
        self.assertEqual(probe.metrics(torch.zeros(1, 5))["by_style"]["neutral"], .5)
        self.assertEqual(torch.tensor(probe.contrast_alignment(h)["cosines"]).shape, (4, 4, 4))

    def test_capture_stops_after_one_forward_and_removes_hooks(self):
        class Model:
            def __init__(self):
                self.layers = [torch.nn.Identity() for _ in range(32)]

            @contextmanager
            def capture(self, layer):
                trace = []
                def observe(module, args, out):
                    trace.append(out.clone())
                with self.layers[layer].register_forward_hook(observe):
                    yield trace

            def generate(self, path, prompt):
                for idx, module in enumerate(self.layers):
                    module(torch.full((4096,), float(idx)))
                raise AssertionError("Should stop immediately at L31")
        model = Model()
        h = probe.first_forward(model, Path("test"), "test")
        self.assertEqual(h[:,0].tolist(), list(probe.LAYERS))
        self.assertTrue(all(not m._forward_hooks for m in model.layers))

    def test_analysis_uses_source_only(self):
        rng = torch.Generator().manual_seed(0)
        def fake_load(plan, name):
            if name == "multiarith":
                self.assertTrue((probe.OUT / "axes.pt").is_file())
            return list(range(12)), torch.randn(12, 5, 4, 10, generator=rng)
        with tempfile.TemporaryDirectory() as t, patch.object(probe, "OUT", Path(t)), \
                patch.object(probe, "load_states", fake_load):
            probe.analyze({})
            self.assertTrue((Path(t) / "summary.json").is_file())
