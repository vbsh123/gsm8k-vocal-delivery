from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import kimi_ifeval_divergence as diagnostic


class Sampler:
    def sample_text_logits(self, logits):
        return logits.argmax(-1)


class Block(torch.nn.Module):
    def forward(self, hidden):
        return (hidden,)


class NativeLoop:
    """Small greedy loop with EOF 3 and a neutral continuation distinct from angry."""
    def __init__(self, neutral, angry):
        self.routes = {"neutral":neutral, "angry":angry}
        self.block = Block()
        self.alm = SimpleNamespace(model=SimpleNamespace(norm=torch.nn.Identity()),
                                   lm_head=torch.nn.Identity())

    def generate(self, chat, **params):
        style = chat[-1]["content"]
        route = self.routes[style]
        stream = []
        for i in range(5):
            target = route[min(i,len(route)-1)]
            hidden = torch.zeros(1,1,4)
            hidden[0,0,target] = 2
            logits = self.block(hidden)[0][:,-1]
            token = int(Sampler().sample_text_logits(logits).item())
            if token == 3:
                break
            stream.append(str(token))
        return None, "".join(stream)


class DivergenceTests(unittest.TestCase):
    def run_pair(self, neutral, angry):
        model = NativeLoop(neutral, angry)
        records = {s:{"audio_file":s} for s in ("neutral","angry")}
        with patch.object(diagnostic.fit.kimi, "decoder_layers", return_value=[model.block]*28):
            return diagnostic.trial(model, Sampler, records, {"prompt":"test","params":{}},
                                    {"test":torch.tensor([0.,0.,4.,0.])})

    def test_single_edit_after_shared_prefix_and_free_continuation(self):
        row = self.run_pair([0,1,1,3], [0,2,2,3])
        self.assertEqual((row["prediction"],row["response"],row["angry_response"]), (2,"021","022"))
        self.assertEqual(row["margins"], {"neutral":-2., "test":2.})

    def test_forcing_eos_and_replacing_eos(self):
        self.assertEqual(self.run_pair([0,1,3],[0,3])["response"], "0")
        self.assertEqual(self.run_pair([0,3],[0,2,3])["response"], "02")

    def test_identical_native_stream(self):
        row = self.run_pair([1,3],[1,3])
        self.assertIsNone(row["prediction"])
        self.assertEqual(row["response"],row["neutral_response"])
