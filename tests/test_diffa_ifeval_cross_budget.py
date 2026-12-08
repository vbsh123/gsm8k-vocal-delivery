import unittest

import torch

from diffa_ifeval_cross_budget import match_norm


class CrossBudgetDirectionTests(unittest.TestCase):
    def test_rotate_source_independently_of_reference_orientation(self):
        source = torch.tensor([3., -4.])
        reference = torch.tensor([0., 10.])
        torch.testing.assert_close(match_norm(source, reference), torch.tensor([6., -8.]))
        torch.testing.assert_close(source, torch.tensor([3., -4.]))

    def test_invalid_fits(self):
        valid = torch.ones(2)
        for bad in (torch.zeros(2), torch.ones(3), torch.ones(1, 2), torch.tensor([1., float("nan")])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                match_norm(bad, valid)
            with self.subTest(reference=bad), self.assertRaises(ValueError):
                match_norm(valid, bad)
