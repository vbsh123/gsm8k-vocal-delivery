import unittest
from types import SimpleNamespace

import torch

from diffa_ifeval_first_decision import ARMS, diagnose, first_difference


class TinyDiffusion:
    """Two positions commit on separate calls, with an extra prefix position on angry audio."""
    budget = 2

    def __init__(self, timing_only=False):
        self.model = SimpleNamespace(acoustic_connector=torch.nn.Identity())
        self.decoder = SimpleNamespace(get_transfer_index_dynamic=self.select)
        self.timing_only = timing_only

    @staticmethod
    def select(logits, temp, remasking, eligible, x, *args):
        values, ids = logits.max(-1)
        first = values.masked_fill(~eligible, -float("inf")).argmax(1)
        chosen = torch.zeros_like(eligible)
        chosen[0, first] = True
        return ids, chosen

    def generate(self, path, prompt):
        angry = path == "angry"
        signal = int(self.model.acoustic_connector(torch.tensor([[[int(angry)]]])).item())
        x = torch.tensor([[0] * (1 + int(angry)) + [9, 9]])
        for step in range(2):
            logits = torch.zeros((1, x.shape[1], 5))
            if self.timing_only:
                logits[0, -2, 1] = 2 + 2 * signal
                logits[0, -1, 2] = 3
            else:
                logits[0, -2, 1] = 8
                logits[0, -1, 2 + signal] = 4
            ids, chosen = self.decoder.get_transfer_index_dynamic(logits, 0, "low_confidence", x == 9, x, None, 1.0)
            x[chosen] = ids[chosen]
        return {"response": str(x[0, -2:].tolist())}


class DiagnosticTest(unittest.TestCase):
    def test_shared_history_replay_including_different_audio_lengths(self):
        backend = TinyDiffusion()
        paths = {k: k for k in ARMS[:2]}
        outputs = {k: backend.generate(k, "")["response"] for k in paths}
        d = diagnose(backend, backend.decoder, paths, "", {"responses": outputs})
        self.assertEqual(d["forward"], 2)
        site, = d["sites"]
        self.assertEqual((site["position"], site["neutral_token"], site["angry_token"]), (1, 2, 3))
        arms = site["arms"]
        self.assertEqual(arms["angry"], arms["angry_acoustic_only"])
        self.assertEqual(arms["neutral"], arms["neutral_acoustic_on_angry"])
        self.assertEqual(arms["angry"]["angry_minus_neutral_logits"], 4)
        self.assertFalse(backend.model.acoustic_connector._forward_hooks)

    def test_commit_location_can_differ_with_identical_token_preferences(self):
        backend = TinyDiffusion(timing_only=True)
        paths = {k: k for k in ARMS[:2]}
        outputs = {k: backend.generate(k, "")["response"] for k in paths}
        d = diagnose(backend, backend.decoder, paths, "", {"responses": outputs})
        self.assertEqual(d["forward"], 1)
        self.assertEqual(len(d["sites"]), 2)
        for site in d["sites"]:
            self.assertEqual(site["neutral_token"], site["angry_token"])
            self.assertNotEqual(site["arms"]["neutral"]["committed"], site["arms"]["angry"]["committed"])

    def test_rejects_unequal_predecision_state(self):
        n = dict(buffer=[9], eligible=[0], committed={0: 1})
        with self.assertRaisesRegex(ValueError, "histories diverged"):
            first_difference([n], [dict(n, buffer=[0])])
