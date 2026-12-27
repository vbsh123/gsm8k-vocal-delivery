import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from v2 import layer_pilot as pilot
from v2.diffa import Diffa
from v2.divergence import diffa_pair


class Layer(torch.nn.Module):
    def forward(self, x):
        return (x,)


decoder = SimpleNamespace(
    get_transfer_index_dynamic=lambda logits, *args: (logits, torch.tensor([[False, True, False]]))
)


class Fake(Diffa):
    def __init__(self):
        self.calls = 0
        self.budget = 2
        self.group = "answer"
        self.layers = {18: Layer(), 31: Layer()}

    def generate(self, path, prompt):
        self.calls += 1
        if self.budget != 2:
            return {"response": "The answer is (B)."}
        value = int(path.stem == "angry")
        for step in range(2):
            for l in (18, 31):
                self.layers[l](torch.full((1, 3, 4096), float(l * value)))
            decoder.get_transfer_index_dynamic(
                torch.tensor([[0, step * value, 0]]),
                0,
                None,
                torch.tensor([[False, True, True]]),
                torch.zeros((1, 3), dtype=torch.long),
            )


class PilotTests(unittest.TestCase):
    def test_paired_capture_and_resume(self):
        fake = Fake()
        audio = {k: Path(k) for k in ("neutral", "angry")}
        src = "temporal"
        item = {
            "question_id": "t",
            "prompt": "q",
            "doc": {"target": "(B)", "input": "(A) yes\n(B) no\n(C) unknown"},
        }
        plan = {
            "sources": {src: {"budget": 2, "fit": [["q", "q"]]}},
            "targets": {"tracking3": {"budget": 3, "examples": [item]}},
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pilot, "ROOT", Path(tmp)),
            torch.inference_mode(),
        ):
            vs = pilot.fit(src, fake, decoder, plan, audio)
            for index in pilot.LAYERS:
                d = diffa_pair(fake, decoder, audio, "q", "angry", index)
                self.assertEqual(d["step"], 2)
                self.assertTrue(torch.equal(d["delta"], vs[index]))
                self.assertTrue((vs[index] == index).all())
                with fake.steer(index, vs[index], 1.0):
                    z = fake.layers[index](torch.zeros(1, 3, 4096))[0]
                    self.assertTrue((z[:, 1:] == index).all() and not z[:, 0].any())
                self.assertFalse(fake.layers[index]._forward_hooks)
            calls = fake.calls
            pilot.fit(src, fake, decoder, plan, audio)
            self.assertEqual(fake.calls, calls)
            for case in (src, src, "gsm8k"):
                pilot.apply(case, fake, vs, plan, audio)
            self.assertEqual(fake.calls, calls + 5)  # Two steered pairs and one shared control.
            pilot.geometry()
            self.assertEqual(pilot.read(pilot.ROOT / "cosines.json"), [])

    def test_filters_and_exact_test(self):
        doc = {"target": "(B)", "input": "(A) Red\n(B) Blue\n(C) Green"}
        self.assertEqual(
            pilot.tracking(doc, "The answer is (B)."), {"strict-match": True, "flexible-extract": True}
        )
        self.assertEqual(pilot.tracking(doc, "Blue"), {"strict-match": False, "flexible-extract": True})
        self.assertEqual(pilot.paired([False] * 6, [True] * 6)["p"], 0.03125)
