import unittest

import torch

from diffa_ifeval_first_1024 import BUDGET, PREFIX, steer_prefix


class Block(torch.nn.Module):
    def forward(self, x):
        return x, "cache"


class PrefixTest(unittest.TestCase):
    def test_relative_to_answer_start_on_every_forward(self):
        block = Block()
        direction = torch.tensor([1.0, -0.25])
        with steer_prefix(block, direction):
            for prompt in (3, 81):
                x = torch.zeros(1, prompt + BUDGET, 2, dtype=torch.bfloat16)
                y, cache = block(x)
                expected = torch.zeros_like(x)
                expected[:, prompt:prompt + PREFIX] = direction.to(x)
                torch.testing.assert_close(y, expected)
                self.assertEqual(cache, "cache")
                self.assertEqual(x.count_nonzero().item(), 0)
        self.assertIs(block(x)[0], x)

    def test_refuses_truncated_buffer_and_removes_hook(self):
        block = Block()
        x = torch.zeros(1, 1024, 2)
        with self.assertRaisesRegex(ValueError, "2048"):
            with steer_prefix(block, torch.ones(2)):
                block(x)
        self.assertIs(block(x)[0], x)
