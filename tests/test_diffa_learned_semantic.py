import torch
from torch import nn
from types import SimpleNamespace

from diffa_learned_semantic import Edit, checkpoint_blocks, loss


def test_das_replaces_only_projected_coordinates_with_different_lengths():
    torch.manual_seed(42)
    x = torch.randn(1, 7, 8)
    center = torch.randn(1, 1, 8)
    edit = Edit("das", center, rank=2)
    result = edit(x)
    basis = edit.basis.detach()
    torch.testing.assert_close(result @ basis, (center @ basis).expand(1, 7, 2))
    torch.testing.assert_close(result - x, ((result - x) @ basis) @ basis.T)
    torch.testing.assert_close(edit(x, x), x)
    torch.testing.assert_close(edit(result), result)


def test_behavior_gradient_survives_checkpoint_for_both_edits():
    torch.manual_seed(23)
    x = torch.randn(1, 6, 12)
    center = torch.randn(1, 4, 12)
    block = nn.Linear(12, 16).requires_grad_(False)
    teacher = torch.randn(1, 6, 16)
    for method in ("das", "loreft"):
        edit = Edit(method, center, rank=3)
        if method == "loreft":
            torch.testing.assert_close(edit(x), x)
        with checkpoint_blocks(SimpleNamespace(layers=[block])):
            objective = loss(block(edit(x)), teacher)
            objective.backward()
        assert block.weight.grad is None
        assert any(p.grad is not None and p.grad.norm() > 0 for p in edit.parameters())
