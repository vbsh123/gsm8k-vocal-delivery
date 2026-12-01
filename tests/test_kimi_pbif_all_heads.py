import unittest

import kimi_pbif_all_heads as sweep


class RecoverySweepTest(unittest.TestCase):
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
