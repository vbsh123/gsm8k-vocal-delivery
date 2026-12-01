from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import kimi_pbif_all_heads as sweep


class RecoverySweepTest(unittest.TestCase):
    def test_run_applies_unit_strength_and_rejects_double_strength(self):
        self.assertEqual(sweep.OUT.name, "kimi-pbif-all-heads-recovery-x1")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "sweep"
            folder.mkdir()
            vector = torch.tensor([[[2., -1.]]])
            torch.save(vector, folder / sweep.VECTORS)
            plan = dict(vector_sha256=sweep.digest(folder / sweep.VECTORS), strength=1.)
            config = folder / sweep.CONFIG
            config.write_text(json.dumps(plan))

            def generate(plan, folder, *, input_guard, response_guard):
                with response_guard(None, dict(layer=0, head=0)):
                    pass

            with patch.object(sweep, "OUT", folder), patch.object(sweep.subprocess, "run"), \
                    patch.object(sweep.heads.prior, "job_lock", return_value=nullcontext()), \
                    patch.object(sweep.heads, "projections", return_value=[]), \
                    patch.object(sweep.heads.fit.spoken, "generate", side_effect=generate), \
                    patch.object(sweep.heads, "edit_heads", return_value=nullcontext()) as edit:
                sweep.run()
                self.assertEqual(edit.call_args.args[2], 1.)
                torch.testing.assert_close(edit.call_args.args[1][0]["delta"], vector[0, 0])
                config.write_text(json.dumps(dict(plan, strength=2.)))
                with self.assertRaisesRegex(ValueError, "unit strength"):
                    sweep.run()
                edit.assert_called_once()

    def test_selection_is_winning_order_distinct_reproducible_and_capped(self):
        ids = list(range(40))
        scores = {}
        for q in ids:
            for i, order in enumerate(sweep.heads.ORDERS):
                scores[q, order, "neutral"] = [True, False, False, False, False, False, False]
                won = q % 4 in (i, 2)
                scores[q, order, "angry"] = [True, won, False, False, False, False, False]
        selected = sweep.choose_requests(ids, scores)
        self.assertEqual(selected, sweep.choose_requests(ids, scores))
        self.assertEqual(len({q for q, order in selected}), 20)
        self.assertTrue(all(sum(scores[q, o, "angry"]) > sum(scores[q, o, "neutral"]) for q, o in selected))
        self.assertEqual(len(sweep.choose_requests(ids[:4], scores)), 3)

    def test_target_recovery_distinguishes_new_wins_and_breakage(self):
        neutral = [1, 0, 0, 0, 0, 0, 0]
        angry = [1, 1, 1, 0, 0, 0, 0]
        steered = [0, 1, 0, 1, 0, 0, 0]
        self.assertEqual(sweep.metrics(neutral, angry, steered), (1, 1, 1, 2, 2, 1))
