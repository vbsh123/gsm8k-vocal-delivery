import unittest
from types import SimpleNamespace

import torch

from diffa_ifeval_connector_swap import generate_pair


class SwapTest(unittest.TestCase):
    def test_only_acoustic_block_replaced_once_and_hook_removed(self):
        connector = torch.nn.Identity()
        model = SimpleNamespace(acoustic_connector=connector, config=SimpleNamespace(prompt_size=2))
        def generate(label, prompt):
            value = 1 if label == "neutral" else 4
            acoustic = connector(torch.full((1, 2, 3), value))
            semantic = torch.full((1, value, 3), value + 10)
            return torch.cat((acoustic, semantic), dim=1)
        backend = SimpleNamespace(model=model, generate=generate)
        angry, swap = generate_pair(backend, "angry", "neutral", "")
        neutral = generate("neutral", "")
        torch.testing.assert_close(swap[:, :2], angry[:, :2])
        torch.testing.assert_close(swap[:, 2:], neutral[:, 2:])
        self.assertFalse(torch.equal(neutral[:, :2], swap[:, :2]))
        self.assertEqual(len(connector._forward_hooks), 0)
