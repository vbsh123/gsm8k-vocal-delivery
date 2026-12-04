from unittest import TestCase
from unittest.mock import patch
import torch
import kimi_pbif_heads as heads


class WindowTest(TestCase):
    def test_prefill_and_first_seven_cached_steps_only(self):
        module = torch.nn.Linear(4, 4, bias=False)
        module.weight.data.copy_(torch.eye(4))
        edits = [dict(layer=0, head=1, delta=torch.ones(2))]
        with patch.object(heads, "WIDTH", 2), heads.edit_heads([module], edits, 1.0, first_n=8):
            for i in range(10):
                result = module(torch.zeros(1, 5 if i == 0 else 1, 4))
                self.assertEqual(result.sum().item(), 2.0 if i < 8 else 0.0)
                self.assertEqual(result[:, :-1].sum().item(), 0.0)
        self.assertEqual(module(torch.zeros(1, 1, 4)).sum().item(), 0.0)
