import math
import unittest

import torch

import diffa_sad_angry_svd_geometry as geometry


class GeometryTest(unittest.TestCase):
    def test_rotated_axes_still_span_same_plane(self):
        basis = torch.eye(4, dtype=torch.double)[:, :2]
        rotate = torch.tensor(
            [[1.0, 1.0], [-1.0, 1.0]], dtype=torch.double
        ) / math.sqrt(2)
        result = geometry.alignment(basis, basis @ rotate)
        self.assertAlmostEqual(result["overlap"], 1.0)
        self.assertAlmostEqual(result["axis_cosines_abs"][0][0], 1 / math.sqrt(2))

    def test_heldout_opposite_shifts_and_disjoint_spaces(self):
        gen = torch.Generator().manual_seed(7)
        neutral = torch.randn(64, 6, dtype=torch.double, generator=gen)
        delta = torch.zeros_like(neutral)
        delta[:, :3] = 1 + torch.randn(64, 3, dtype=torch.double, generator=gen)
        a = neutral + delta
        saved = geometry.svd.fit_pairs(a, neutral)[0][:, :2]
        for sd, expected in (
            (neutral - delta, 1.0),
            (neutral + delta.roll(3, dims=1), 0.0),
        ):
            result = geometry.compare(a, neutral, sd, saved)
            r = result["ranks"]["3"]
            self.assertAlmostEqual(r["overlap"], expected, places=5)
            self.assertAlmostEqual(
                r["heldout_energy"]["angry_on_sad"], expected, places=5
            )
            self.assertAlmostEqual(r["heldout_energy"]["sad_on_sad"], 1.0, places=5)
            self.assertAlmostEqual(result["signed_mean_cosine"], -expected, places=5)
