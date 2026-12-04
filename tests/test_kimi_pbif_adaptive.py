import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import kimi_pbif_adaptive as run


class AdaptiveTest(unittest.TestCase):
    def test_edit_uses_current_audio_mean_only_and_preserves_orthogonal_features(self):
        basis = torch.eye(5)[:, :2]
        hidden = torch.arange(20).float().reshape(1, 4, 5)
        mask = torch.tensor([[False, True, True, False]])
        target = torch.tensor([3.0, 9.0])
        edited = run.edited_states(hidden, mask, basis, target)
        torch.testing.assert_close(edited[mask].mean(0) @ basis, target)
        torch.testing.assert_close(edited[~mask], hidden[~mask])
        torch.testing.assert_close(edited[mask][:, 2:], hidden[mask][:, 2:])
        torch.testing.assert_close(run.edited_states(edited, mask, basis, target), edited)
        noise = run.random_complement(basis)
        control = run.edited_states(hidden, mask, basis, target, noise)
        torch.testing.assert_close((control - hidden).norm(), (edited - hidden).norm())
        torch.testing.assert_close((control - hidden)[mask] @ basis, torch.zeros(2, 2))

    def test_behavioral_fit_excludes_content_and_scores_actual_interventions(self):
        with TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)):
            (run.OUT / "captures").mkdir()
            # Dominant between-question content is orthogonal to the angry contrast.
            for q, content in [("fit", 100.0), ("validation", -200.0)]:
                means = torch.zeros(2, 4, 2, 8)
                means[:, :, :, 1] = content
                means[:, 0, :, 0] = 3.0
                probs = torch.tensor([0.2, 0.8]).repeat(2, 4, 1)
                probs[:, 0] = torch.tensor([0.9, 0.1])
                torch.save(
                    dict(q=q, receipt="test", means=means, probs=probs), run.OUT / "captures" / f"{q}.pt"
                )
            candidates = run.fit_spaces(["fit"], "test")
            self.assertTrue(candidates)
            q = "validation"
            records = {(q, o, s): dict(style=s) for o in run.ORDERS for s in run.TRAIN_STYLES}

            def prediction(model, record, base, arm):
                a = torch.tensor([0.9, 0.1])
                b = torch.tensor([0.2, 0.8])
                return None, a if "placebo" not in arm or record["style"] == "angry" else b

            with patch.object(run, "prediction", side_effect=prediction):
                winner = run.validate(None, {}, records, [q], "test", candidates)
            self.assertEqual(winner["basis"].shape, (8, 1))
            self.assertAlmostEqual(abs(float(winner["basis"][0, 0])), 1.0)
            self.assertFalse(any(k[2] == "sad" for k in records))
            report = json.loads((run.OUT / "selection.json").read_text())
            scores = report["mean_squared_distance_reduction"]
            self.assertGreater(scores[report["selected"]], 0.0)
            self.assertEqual(scores[report["selected"] + "-random"], 0.0)

    def test_donor_patch_partition_and_no_donor_used_for_adaptive_case(self):
        with TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)):
            basis = torch.eye(4)[:, :1]
            winner = dict(layer=run.LAYERS[0], basis=basis, target=torch.tensor([2.0]))
            records = {("q", o, s): dict(style=s) for o in run.ORDERS for s in run.STYLES}
            arms = []

            def prediction(model, record, base, intervention=None):
                h = torch.zeros(len(run.LAYERS), 4)
                if record["style"] == "angry":
                    h[0, :2] = torch.tensor([3.0, 4.0])
                if intervention is not None:
                    arms.append(intervention)
                return h, torch.tensor([0.3, 0.7])

            with patch.object(run, "prediction", side_effect=prediction):
                run.diagnostic(None, {}, records, ["q"], "receipt", winner)
                run.diagnostic(None, {}, records, ["q"], "receipt", winner)
            self.assertEqual(len(arms), 2 * 4 * 4)
            self.assertIs(arms[0], winner)
            torch.testing.assert_close(arms[1]["fixed_shift"], torch.tensor([3.0, 0.0, 0.0, 0.0]))
            torch.testing.assert_close(arms[2]["fixed_shift"], torch.tensor([0.0, 4.0, 0.0, 0.0]))
            torch.testing.assert_close(
                arms[1]["fixed_shift"] + arms[2]["fixed_shift"], arms[3]["fixed_shift"]
            )

    def test_hook_edits_native_prefill_only_and_removes_itself(self):
        from types import SimpleNamespace

        class Layer(torch.nn.Module):
            def forward(self, hidden):
                return (hidden,)

        layer = Layer()
        alm = SimpleNamespace(forward=lambda hidden, **kwargs: layer(hidden)[0])
        model = SimpleNamespace(alm=alm)
        hidden = torch.zeros(1, 3, 2)
        mask = torch.tensor([[True, True, False]])
        with patch.object(run.kimi, "decoder_layers", return_value=[layer]):
            with run.edit(model, 0, torch.eye(2)[:, :1], torch.tensor([3.0])):
                moved = alm.forward(hidden, is_continuous_mask=mask)
                self.assertEqual(moved[0, :, 0].tolist(), [3.0, 3.0, 0.0])
                torch.testing.assert_close(
                    alm.forward(hidden[:, :1], is_continuous_mask=None), hidden[:, :1]
                )
        torch.testing.assert_close(alm.forward(hidden), hidden)
