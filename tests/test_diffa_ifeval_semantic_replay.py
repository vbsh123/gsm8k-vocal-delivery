from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

import diffa_ifeval_semantic_replay as probe


class SemanticReplayTest(TestCase):
    def test_changes_only_semantic_values_and_length(self):
        n = torch.tensor([[[9.], [1.], [5.]]])
        a = torch.tensor([[[-4.], [2.], [4.], [6.], [8.]]])
        arms = probe.conditions(n, a, 1)
        for value in arms.values():
            self.assertTrue(torch.equal(value[:, :1], n[:, :1]))
        self.assertIs(arms["neutral"], n)
        self.assertEqual(arms["angry_values_neutral_length"].flatten().tolist(), [9., 3., 7.])
        self.assertEqual(arms["neutral_values_angry_length"].flatten().tolist(), [9., 1., 2., 4., 5.])
        self.assertTrue(torch.equal(arms["angry_values_angry_length"][:, 1:], a[:, 1:]))
        same = probe.conditions(n, a[:, :3], 1)
        self.assertTrue(torch.equal(same["neutral"], same["neutral_values_angry_length"]))

    def test_replays_saved_decision_and_verifies_both_endpoints(self):
        def select(logits, temp, remasking, mask, x, *args):
            return logits.argmax(-1), mask.clone()

        def generate(model, ids, speech_embeds, **kwargs):
            x = torch.tensor([[0, 9]])
            logits = torch.zeros(1, 2, 4)
            signal = int(speech_embeds[0, 1:, 0].mean())
            logits[0, 1, signal] = 4
            decoder.get_transfer_index_dynamic(logits, 0, "low_confidence", x == 9, x, None, 1.)

        decoder = SimpleNamespace(generate=generate, get_transfer_index_dynamic=select)
        backend = SimpleNamespace(budget=1, model=SimpleNamespace(config=SimpleNamespace(prompt_size=1)))
        n = dict(ids=torch.tensor([[1]]), audio_info_lengths=torch.tensor([1]), speech_embeds=torch.tensor([[[7.], [1.]]]))
        a = dict(n, speech_embeds=torch.tensor([[[8.], [2.], [2.]]]))
        expected = {key: dict(token=tok, committed=True, angry_minus_neutral_logits=margin)
                    for key,tok,margin in (("neutral",1,-4),("angry",2,4),("neutral_acoustic_on_angry",2,4))}
        saved = dict(forward=1, sites=[dict(position=0, neutral_token=1, angry_token=2, arms=expected)])
        with patch.object(probe, "inputs", side_effect=[n,a]):
            result = probe.probe(backend, decoder, dict(neutral="n", angry="a"), "", saved)
        self.assertEqual((result["neutral_length"], result["angry_length"]), (1,2))
        mixed = result["sites"][0]["arms"]
        self.assertEqual(mixed["angry_values_neutral_length"]["token"], 2)
        self.assertEqual(mixed["neutral_values_angry_length"]["token"], 1)
        expected["neutral_acoustic_on_angry"]["token"] = 1
        with patch.object(probe, "inputs", side_effect=[n,a]), self.assertRaisesRegex(ValueError, "reproduce"):
            probe.probe(backend, decoder, dict(neutral="n", angry="a"), "", saved)
