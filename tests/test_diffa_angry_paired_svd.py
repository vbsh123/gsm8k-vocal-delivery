import unittest

import torch

import diffa_angry_paired_svd as svd


class PairedSVDTest(unittest.TestCase):
    def test_preserves_shared_shift_and_centroid(self):
        neutral = torch.arange(40).reshape(10, 4).double()
        deltas = torch.tensor([[3.0, 1, 0, 0], [3.0, -1, 0, 0]] * 5)
        basis, center, energy = svd.fit_pairs(neutral + deltas, neutral)
        self.assertEqual(basis.shape, (4, 2))
        self.assertAlmostEqual(energy[0], 0.9)
        self.assertAlmostEqual(energy[1], 0.1)
        torch.testing.assert_close(basis[:, 0].abs(), torch.tensor([1.0, 0, 0, 0]))
        torch.testing.assert_close(center, (neutral + deltas).mean(0).float())
        with self.assertRaisesRegex(ValueError, "zero"):
            svd.fit_pairs(neutral, neutral)

    def test_distance_to_paired_recording_can_improve_or_worsen(self):
        basis = torch.eye(2)[:, :1]
        start = torch.tensor([[[100.0, 0.0], [0.0, 2.0], [0.0, 4.0]]])
        angry = torch.tensor([[[-200.0, 0.0], [4.0, 80.0]]])
        for coordinate, before, after in [(3.0, 4.0, 1.0), (-2.0, 4.0, 6.0)]:
            result = svd.donor_distances(start, angry, 1, basis, torch.tensor([coordinate, 0.0]))
            self.assertEqual(result, dict(before=before, after=after, reduction=before - after))
