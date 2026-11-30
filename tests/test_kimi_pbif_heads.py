import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

import kimi_pbif_heads as heads


class HeadSteeringTest(unittest.TestCase):
    def test_out_of_fold_projection_ranks_outcome_head(self):
        rng = torch.Generator().manual_seed(13)
        x = torch.randn(80,2,24,4,generator=rng)
        y = torch.randn(80,2,generator=rng)
        x[:,:,3,0] = 5 + y
        scores = heads.rank_heads(x,y)
        self.assertEqual(scores.argmax().item(), 3)
        self.assertGreater(scores[3].item(), .98)
        groups = heads.head_groups(scores, x.mean((0,1)), count=3, heads=8)
        selected, control = groups["selected"], groups["random"]
        for a,b in zip(selected,control):
            self.assertEqual(a["layer"],b["layer"])
            torch.testing.assert_close(a["delta"].norm(), b["delta"].norm())
        self.assertFalse({(e["layer"],e["head"]) for e in selected} &
                         {(e["layer"],e["head"]) for e in control})

    def test_only_target_head_at_last_position_changes(self):
        projection = torch.nn.Linear(8,8,bias=False)
        projection.weight.data.copy_(torch.eye(8))
        x = torch.zeros(1,5,8)
        edits = [dict(layer=0,head=1,delta=torch.tensor([1.,-1.]))]
        with patch.object(heads,"WIDTH",2), heads.edit_heads([projection],edits,2.):
            for length in (5,1):
                output = projection(x[:,:length])
                expected = torch.zeros_like(output)
                expected[:,-1,2:4] = torch.tensor([2.,-2.])
                torch.testing.assert_close(output, expected)
        torch.testing.assert_close(projection(x), torch.zeros_like(x))

    def test_first_only_edits_prefill_once_per_layer_and_resets_per_response(self):
        modules = [torch.nn.Linear(4, 4, bias=False) for _ in range(2)]
        with torch.no_grad():
            for module in modules:
                module.weight.copy_(torch.eye(4))
        edits = [dict(layer=i, head=1, delta=torch.ones(2)) for i in range(2)]
        for _ in range(2):
            with patch.object(heads, "WIDTH", 2), heads.edit_heads(modules, edits, 2., first_only=True):
                for length, first in ((4, True), (1, False), (1, False)):
                    hidden = torch.zeros(1, length, 4)
                    expected = hidden.clone()
                    if first:
                        expected[0,-1,2:] = 2.
                    for module in modules:
                        torch.testing.assert_close(module(hidden), expected)
            self.assertTrue(all(not m._forward_pre_hooks for m in modules))

    def test_whole_answer_capture_weights_predictions_and_separates_layers(self):
        modules = [torch.nn.Identity(), torch.nn.Identity()]
        class NativeReplay:
            def generate(self, messages, max_new_tokens):
                for step in range(max_new_tokens):
                    for layer, module in enumerate(modules):
                        # Prefill includes older prompt positions that should never be pooled.
                        hidden = torch.full((1, 3 if step == 0 else 1, 4), 1000.)
                        hidden[0,-1] = torch.arange(4.) + 2*step + 10*layer
                        module(hidden)
                return None, "natural replay"

        with patch.object(heads, "HEADS", 2), patch.object(heads, "WIDTH", 2), patch.object(heads.fit.kimi, "seed"):
            base = {"params": {"max_new_tokens": 3}, "prompt": "Listen"}
            for whole, expected_count in ((False, 1), (True, 3)):
                result, count, text = heads.head_capture(NativeReplay(), modules, {"audio_file": "input.wav"},
                                                         base, whole_answer=whole)
                self.assertEqual((count, text), (expected_count, "natural replay"))
                first = torch.arange(4.).reshape(2, 2) + expected_count - 1
                torch.testing.assert_close(result, torch.stack([first, first + 10]))
                self.assertTrue(all(not m._forward_pre_hooks for m in modules))

    def test_whole_answer_preserves_split_and_has_own_protocol(self):
        split = dict(collection_ids=list(range(99)), test_ids=list(range(99, 198)), source_sha256="test")
        first = heads.config({"prompt": "Listen"}, split)
        whole = heads.config({"prompt": "Listen"}, split, whole_answer=True)
        self.assertNotEqual(first["protocol"], whole["protocol"])
        for key, size in (("rank_ids", 80), ("validation_ids", 19), ("test_ids", 99)):
            self.assertEqual(first[key], whole[key])
            self.assertEqual(len(whole[key]), size)
        self.assertEqual(len(set(whole["rank_ids"] + whole["validation_ids"] + whole["test_ids"])), 198)

    def test_original_heads_checks_reuse_saved_edits_and_split(self):
        groups = {g: [dict(layer=i, head=h, delta=torch.tensor([float(i+1)])) for i in range(8)]
                  for g, h in (("selected", 3), ("random", 5))}
        for group in groups.values():
            group[1]["layer"] = 14
        groups["selected"][2]["head"] = 22
        groups["selected"][1]["head"] = 0
        plan = dict(validation_ids=["val"], test_ids=["test"], protocol="original")
        base = dict(bank={"val": {}, "test": {}},
                    records=[dict(question_id=q, order=o, style=s) for q in ("val", "test")
                             for o in heads.ORDERS for s in ("neutral", "angry")])
        with tempfile.TemporaryDirectory() as tmp, patch.object(heads, "OUT", Path(tmp)):
            root = Path(tmp)
            heads.freeze(root/"run_config.json", plan)
            heads.freeze(root/"validation/run_config.json", {})
            heads.freeze(root/"head-selection.json", {})
            torch.save(dict(groups=groups, selection_sha256=heads.digest(root/"head-selection.json")),
                       root/"head-vectors.pt")
            heads.freeze(root/"strength.json", dict(strength=2, vectors_sha256=heads.digest(root/"head-vectors.pt"),
                         validation_config_sha256=heads.digest(root/"validation/run_config.json")))
            for stage, q, count in (("individual", "val", 32), ("heldout-first", "test", 4), ("heldout-tied", "test", 6)):
                with patch.object(heads.fit.spoken, "generate") as generate, patch.object(heads, "projections"), \
                        patch.object(heads, "edit_heads") as edit:
                    heads.trials(stage, plan, base)
                    recipe = generate.call_args.args[0]
                    guard = generate.call_args.kwargs["response_guard"]
                    self.assertEqual(len(recipe["records"]), count)
                    self.assertEqual(set(recipe["bank"]), {q})
                    for record in recipe["records"]:
                        self.assertEqual((record["question_id"], record["style"]), (q, "neutral"))
                        guard(None, record)
                        _, edits, strength = edit.call_args.args
                        self.assertEqual(strength, 2)
                        self.assertEqual(edit.call_args.kwargs["first_only"], stage == "heldout-first")
                        arm = record["arm"]
                        if stage == "individual":
                            self.assertEqual(len(edits), 1)
                            group, layer, head = arm.split("-")
                            expected = next(e for e in groups[group] if e["layer"] == int(layer[1:]))
                            self.assertEqual(edits[0]["head"], int(head[1:]))
                            torch.testing.assert_close(edits[0]["delta"], expected["delta"])
                        elif stage == "heldout-tied":
                            expected = {"L02-H22": [[2,22]], "L14-H00": [[14,0]],
                                        "L02-H22+L14-H00": [[2,22],[14,0]]}
                            self.assertEqual(recipe["head_locations"], expected)
                            self.assertEqual([[e["layer"],e["head"]] for e in edits], expected[arm])
                        else:
                            self.assertEqual(len(edits), 8)
                    if stage == "individual":
                        self.assertEqual(recipe["matched_heads"], [
                            [f"selected-L{a['layer']:02d}-H{a['head']:02d}", f"random-L{b['layer']:02d}-H{b['head']:02d}"]
                            for a,b in zip(groups["selected"],groups["random"])])

    def test_paired_primary_uses_whole_requests(self):
        scores = {}
        for i,order in enumerate(heads.ORDERS):
            scores["complete",order,"neutral"] = [False]*7
            scores["complete",order,"selected"] = [True]*(1+i)+[False]*(6-i)
        scores["partial",heads.ORDERS[0],"neutral"] = [True]*7
        scores["partial",heads.ORDERS[0],"selected"] = [False]*7
        result = heads.compare(["complete","partial"], scores, "selected","neutral")
        self.assertEqual((result["n"], result["rescued"], result["broken"]), (1,3,0))
        self.assertAlmostEqual(result["gain_pp"], 300/14)
