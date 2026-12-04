import unittest

import diffa_style_probe_recovery as recovery


class RecoveryTests(unittest.TestCase):
    def test_selects_ten_per_style_using_only_matched_natural_scores(self):
        ids = [f"q{i:02d}" for i in range(60)]
        bank = {q: {"natural": {"angry": i != 0, "neutral": i % 2 == 0,
                                "sad": i % 3 == 0, "happy": i % 4 == 0}}
                for i, q in enumerate(ids)}
        previous = {
            ("q01", "angry"): {"unsteered": {recovery.METRIC: False}},
            ("q03", "sad"): {"unsteered": {recovery.METRIC: False}},
            ("q06", "terrified"): {"unsteered": {recovery.METRIC: False}},
        }
        def screen(q, style):
            self.assertEqual(style, "terrified")
            return {recovery.METRIC: int(q[1:]) % 2 == 1}

        cohorts = recovery.select(bank, previous, screen)
        self.assertEqual(cohorts, recovery.select(dict(reversed(list(bank.items()))), previous, screen))
        for style, selected in cohorts.items():
            self.assertEqual(len(set(selected)), 10)
            self.assertTrue(set(selected).isdisjoint({"q00", "q01"}))
            for q in selected:
                if (q, style) in previous:
                    self.assertFalse(previous[q, style]["unsteered"][recovery.METRIC])
                elif style == "terrified":
                    self.assertFalse(screen(q, style)[recovery.METRIC])
                else:
                    self.assertFalse(bank[q]["natural"][style])
        self.assertEqual(cohorts["terrified"][0], "q06")

    def test_exhausted_pool_never_pads_with_passes(self):
        bank = {"q": {"natural": {s: True for s in (*recovery.STYLES, "angry")}}}
        self.assertTrue(all(not ids for ids in recovery.select(bank, {}, None).values()))
