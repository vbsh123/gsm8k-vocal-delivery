import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import kimi_ifeval_aligned_fit as pilot
from v2.utils import write_json


class Sampler:
    def sample_text_logits(self, logits):
        return logits.argmax(-1)


class Block(torch.nn.Module):
    def forward(self, h):
        return (h,)


class Decoder:
    """Last channel records the preceding token. Angry would immediately emit EOS."""
    budget = 5

    def __init__(self):
        self.layers = [Block()]

    def generate(self, style, prompt):
        tokens = []
        for step in range(self.budget):
            h = torch.zeros(1, 1, 5)
            candidate = 3 if style == "angry" or step == 2 else 1
            h[0, 0, candidate] = 5
            h[0, 0, 4] = tokens[-1] if tokens else -1
            h = self.layers[0](h)[0]
            token = int(Sampler().sample_text_logits(h[0, -1, :4]))
            tokens.append(token)
            if token == 3:
                break
        return dict(response=str(tokens))


class AlignedTests(unittest.TestCase):
    def test_teacher_forcing_including_premature_donor_eos(self):
        m = Decoder()
        n = pilot.trace(m, Sampler, ("neutral", ""), layers=(0,))
        self.assertEqual(n["ids"], [1, 1, 3])
        a = pilot.trace(m, Sampler, ("angry", ""), layers=(0,), forced=n["ids"], margin=(1, 1, 3))
        self.assertEqual(a["ids"], [3, 3, 3])  # unforced preferences
        self.assertEqual(a["answer"], n["answer"])
        self.assertEqual(a["margins"], [5.0])
        self.assertEqual(set(a["snapshots"]), {(0,0), (0,1)})
        for pos, previous in ((0,-1), (1,1)):
            self.assertEqual(a["snapshots"][0,pos][-1].item(), previous)
        self.assertEqual(m.budget, 5)
        self.assertFalse(m.layers[0]._forward_hooks)
        with patch.object(pilot, "checked_input", side_effect=lambda s,r:r["inputs"]):
            pair = pilot.fit_one(m, Sampler, None, {("q",s):dict(inputs=(s,""),response=m.generate(s,"")["response"])
                                                    for s in ("neutral","angry")}, "q", layers=(0,))
        self.assertEqual(pair["aligned"][0,-1].item(), 0)
        self.assertNotEqual(pair["whole"][0,-1].item(), 0)

    def test_identical_edit_positions_and_signed_margin(self):
        m = Decoder()
        v = torch.tensor([0,0,0,2,0.])
        with pilot.edit(m, 0, v, -1):
            row = pilot.trace(m, Sampler, ("angry", ""), layers=(0,), forced=[1]*5, margin=(4,1,3))
        self.assertEqual(row["margins"], [3.0])
        self.assertAlmostEqual(row["means"][0][3].item(), (3+3+5+5+3)/5, places=5)
        self.assertFalse(m.layers[0]._forward_hooks)
        with pilot.edit(m, 0, v, 0):
            self.assertEqual(m.generate("angry", "")["response"], "[3]")

    def test_all_layer_candidates_and_selection(self):
        arms = pilot.development_arms(pilot.ALL_LAYERS)
        self.assertEqual(arms[0], pilot.ZERO)
        self.assertEqual(len(arms), 57)
        self.assertEqual({(l, s) for _, l, s in arms[1:]},
                         {(l, s) for l in range(28) for s in (-1, 1)})
        results = {pilot.arm_name(a): {"strict_prompt": {"steered_correct": int(a[1] == 9)}} for a in arms}
        self.assertEqual(pilot.select(results, arms), ("aligned", 9, 1))

    def test_cohort_selection_and_scored_pairs(self):
        groups = pilot.partition(pilot.read(pilot.SPLIT))
        self.assertEqual([len(groups[k]) for k in ("fit","dev","test")], [190,64,254])
        self.assertEqual(len(set().union(*groups.values())), 508)
        tied = {pilot.arm_name(a):{"strict_prompt":{"steered_correct":2}} for a in pilot.DEV}
        self.assertEqual(pilot.select(tied), pilot.DEV[1])
        tied[pilot.arm_name(pilot.DEV[-1])]["strict_prompt"]["steered_correct"] = 3
        self.assertEqual(pilot.select(tied), pilot.DEV[-1])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root/"plan.json", {"bank": {}})
            arm = pilot.arm_name(pilot.DEV[1])
            controls = {}
            def metrics(v):
                return dict(strict_prompt=v, loose_prompt=v)
            for q, b, a, e in (("x",False,True,True), ("y",True,True,False)):
                controls[q,"neutral"] = dict(metrics=metrics(b))
                controls[q,"angry"] = dict(metrics=metrics(a))
                write_json(root/"test"/arm/f"{q}.json",dict(q=q,arm=arm,response=e))
            with patch.object(pilot.ifeval,"score",side_effect=lambda c,b,rows:[metrics(r["response"]) for r in rows]):
                result=pilot.score(root,root,"test",["x","y"],controls,[pilot.DEV[1]])[arm]["strict_prompt"]
            self.assertEqual((result["wins"],result["losses"],result["recovered"],result["angry_only"]), (1,1,1,1))
