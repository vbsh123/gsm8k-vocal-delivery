import unittest

from v2.kimi_head_overlap import best_partnerships, completed_sets


class PartnershipTest(unittest.TestCase):
    def test_global_coverage_break_tiebreak_and_partial_head(self):
        controls = {q: {"order": "+", "neutral": [0, 0, 1], "angry": [1, 1, 1]} for q in ("x", "y")}
        rows = {}
        for h, replies in enumerate((("101", "001"), ("101", "001"), ("010", "011"), ("011", "011"), ("111",))):
            for q, reply in zip(controls, replies):
                rows[q, str(h)] = dict(layer=0, head=h, order="+", response=reply)
        eligible, results = completed_sets({"controls": controls}, rows, lambda q, s: list(map(int, s)))
        self.assertEqual(len(eligible), 4)
        self.assertEqual(len(results), 4)
        pairs = best_partnerships(results, 20)
        self.assertEqual(len(set(pairs)), 6)
        self.assertEqual(pairs[:2], [("L00-H00", "L00-H03"), ("L00-H01", "L00-H03")])
        self.assertEqual(best_partnerships(results, 1), pairs[:1])

    def test_tie_prefers_additional_coverage_over_best_individual(self):
        results = {"A": ({1, 2, 3}, set()), "B": ({1, 2}, set()), "C": ({3}, set())}
        self.assertEqual(best_partnerships(results, 1), [("B", "C")])
        self.assertEqual(best_partnerships({}, 10), [])
