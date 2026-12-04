import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import kimi_pbif_joint_heads as joint


class JointSteeringTest(unittest.TestCase):
    def test_reuses_single_head_rows_and_applies_three_x1_edits_to_each_generation(self):
        controls, records, targets = {}, [], []
        for i in range(20):
            q = str(i)
            order = joint.heads.ORDERS[i % 2]
            controls[q] = dict(order=order, neutral=[False] * 7, angry=[True] + [False] * 6)
            targets.append([q, order, 0])
            for layer, head in joint.TRIO:
                records.append(dict(question_id=q, order=order, style="neutral", layer=layer, head=head,
                                    audio_file=q + ".wav", prompt=q, condition=f"{order}/L{layer:02d}-H{head:02d}"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vectors = torch.arange(28 * 28).reshape(28, 28, 1).float()
            torch.save(vectors, root / joint.sweep.VECTORS)
            source = dict(controls=controls, records=records, strength=1.,
                          vector_sha256=joint.digest(root / joint.sweep.VECTORS))
            (root / joint.sweep.CONFIG).write_text(json.dumps(source))
            ranking = dict(heads=joint.LABELS, covered=targets[:13], broken=[], eligible=targets)
            (root / "best-three.json").write_text(json.dumps(ranking))

            def generate(plan, folder, input_guard, response_guard):
                self.assertEqual(len(plan["records"]), 20)
                for record in plan["records"]:
                    self.assertEqual(record["order"], controls[record["question_id"]]["order"])
                    self.assertEqual(record["audio_file"], record["question_id"] + ".wav")
                    self.assertNotIn("layer", record)
                    with response_guard(None, record):
                        pass

            with patch.object(joint.sweep, "OUT", root), patch.object(joint, "OUT", root / "joint"), \
                    patch.object(joint.heads, "projections", return_value=[]), \
                    patch.object(joint.heads, "edit_heads") as edit, \
                    patch.object(joint.heads.fit.spoken, "generate", side_effect=generate):
                joint.run()
                self.assertEqual(edit.call_count, 20)
                for call in edit.call_args_list:
                    _, edits, strength = call.args
                    self.assertEqual(strength, 1.)
                    self.assertFalse(call.kwargs["first_only"])
                    self.assertEqual([(e["layer"], e["head"]) for e in edits], list(joint.TRIO))
                    for e in edits:
                        torch.testing.assert_close(e["delta"], vectors[e["layer"], e["head"]])

    def test_union_and_joint_answers_are_scored_separately(self):
        ref = dict(order="tau+1", neutral=[0, 0, 0, 1, 0, 0, 0], angry=[1, 1, 1, 1, 0, 0, 0])
        keys = [("q", ref["order"], i) for i in range(7)]
        plan = dict(controls={"q": ref}, single_head_union=keys[:2], single_head_breaks=[])
        r = joint.outcomes(plan, {"q": [1, 0, 1, 0, 1, 0, 0]})
        self.assertEqual(r["union_retained"], [keys[0]])
        self.assertEqual(r["union_missed"], [keys[1]])
        self.assertEqual(r["joint_only"], [keys[2]])
        self.assertEqual(r["broken"], [keys[3]])
        self.assertEqual(len(r["rescued"]), 3)
        self.assertEqual(r["requests_improved"], 1)
