import unittest

from v2.strict_corrections import compare


def row(i, s, f, style="neutral", prompt="q"):
    return dict(record=dict(question_id=i, prompt=prompt, style=style),
                metrics={"strict-match": s, "flexible-extract": f, "flexible-numeric": False})


def ifeval(s, f):
    return dict(record=dict(question_id="i"),
                metrics=dict(strict_prompt=all(s), loose_prompt=all(f),
                             strict_instructions=s, loose_instructions=f))


class StrictCorrectionsTest(unittest.TestCase):
    def test_transitions(self):
        before = [row(i, i >= 4, i % 2) for i in range(7)]
        after = [row(i, i != 4, i in (2, 3, 5)) for i in reversed(range(7))]
        result = compare(before, after)
        self.assertEqual((result["strict_fixes"], result["strict_losses"]), (4, 1))
        self.assertEqual(result["share_percent"], 25)
        for suffix in ("both", "before_only", "after_only", "neither"):
            self.assertEqual(result["fixes_relaxed_" + suffix], 1)

    def test_subset_and_styles(self):
        a = [row(1, 0, 1), row(2, 0, 1), row(1, 1, 1, "happy")]
        self.assertEqual(compare(a, a, baseline_style="neutral", style="happy",
                                 allow_subset=True)["share_percent"], 100)
        self.assertIsNone(compare(a[:1], a[:1])["share_percent"])
        with self.assertRaises(ValueError):
            compare(a[:1], a[:2], allow_subset=True)

    def test_ifeval(self):
        a = [ifeval([0, 0], [1, 0])]
        b = [ifeval([1, 1], [1, 1])]
        self.assertEqual(compare(a, b, "instruction")["share_percent"], 50)
        self.assertEqual(compare(a, b, "prompt")["share_percent"], 0)
        with self.assertRaises(ValueError):
            compare(a, [ifeval([1], [1])], "instruction")

    def test_reject_bad_pairs(self):
        x = row(1, 0, 0)
        for other in ([], [x, x], [row(2, 1, 1)], [row(1, "False", 1)],
                      [row(1, 1, 1, prompt="different")], [dict(record=x["record"], metrics={})]):
            with self.subTest(other=other), self.assertRaises(ValueError):
                compare([x], other)
