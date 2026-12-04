from unittest import TestCase
import torch
import diffa_angry_subspace as experiment


class ConnectorSubspaceTest(TestCase):
    def test_paired_fit_ignores_wording_and_recovers_independent_style_axes(self):
        rng = torch.Generator().manual_seed(10)
        words = torch.randn(35, 1, 6, generator=rng).double() * 100
        styled = torch.zeros(35, 4, 6, dtype=torch.float64)
        for i in range(3):
            styled[:, i + 1, i] = 2 + torch.rand(35, generator=rng)
        basis, center = experiment.fit_space(words + styled)
        self.assertEqual(basis.shape, (6, 3))
        torch.testing.assert_close(basis.T @ basis, torch.eye(3))
        torch.testing.assert_close(basis[3:], torch.zeros(3, 3))
        speech = torch.randn(1, 9, 6, generator=rng)
        result = experiment.move(speech, 2, basis, center)
        torch.testing.assert_close(result[:, :2], speech[:, :2])
        torch.testing.assert_close(result[0, 2:].mean(0) @ basis, center @ basis)
        torch.testing.assert_close(result[:, :, 3:], speech[:, :, 3:])
        torch.testing.assert_close(experiment.move(result, 2, basis, center), result)
