import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from diffa_multiarith_neutral_semantic_swap import generate_swap


class NeutralSemanticSwapTest(unittest.TestCase):
    def test_native_length_and_neutral_acoustic_retained_in_full_decode(self):
        for size in (2, 6):
            with self.subTest(angry_semantic_length=size):
                src = ModuleType("src")
                modeling = ModuleType("src.modeling_DIFFA")
                src.modeling_DIFFA = modeling
                modeling.fast_dllm_generate = native = Mock(return_value="final answer")
                neutral = torch.arange(6).reshape(1, 6, 1)
                angry = torch.arange(2 + size).reshape(1, -1, 1) + 100
                ids = torch.tensor([[42]])
                backend = SimpleNamespace(
                    model=SimpleNamespace(config=SimpleNamespace(prompt_size=2)),
                    budget=512,
                )

                def generate(path, prompt):
                    value = modeling.fast_dllm_generate(
                        backend.model,
                        ids,
                        gen_length=512,
                        audio_info_lengths=torch.tensor([1]),
                        speech_embeds={"neutral": neutral, "angry": angry}[path],
                    )
                    return {"response": value}

                backend.generate = generate
                with patch.dict(
                    sys.modules, {"src": src, "src.modeling_DIFFA": modeling}
                ):
                    text, lengths = generate_swap(backend, "neutral", "angry", "solve")
                self.assertEqual(text, "final answer")
                self.assertEqual(lengths, {"neutral": 4, "angry": size})
                native.assert_called_once()
                torch.testing.assert_close(
                    native.call_args.kwargs["speech_embeds"],
                    torch.cat([neutral[:, :2], angry[:, 2:]], dim=1),
                )
                self.assertIs(modeling.fast_dllm_generate, native)
