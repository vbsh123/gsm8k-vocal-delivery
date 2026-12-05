import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


from diffa_terrified_centroid import shift_mean


def test_pre_l0_edit_preserves_acoustic_and_semantic_token_differences():
    import torch
    from diffa_learned_semantic import intervention

    speech = torch.arange(20, dtype=torch.float32).reshape(1, 5, 4)
    target = torch.tensor([[[3.0, 8.0, -7.0, 1.0]]])
    decoder = ModuleType("src.modeling_DIFFA")
    decoder.fast_dllm_generate = lambda *, speech_embeds: speech_embeds
    source = SimpleNamespace(modeling_DIFFA=decoder)
    with patch.dict(sys.modules, {"src": source, "src.modeling_DIFFA": decoder}):
        with intervention(lambda x: shift_mean(x, target), 2):
            edited = decoder.fast_dllm_generate(speech_embeds=speech)
    torch.testing.assert_close(edited[:, :2], speech[:, :2])
    torch.testing.assert_close(edited[:, 2:].mean(1, keepdim=True), target)
    torch.testing.assert_close(edited[:, 2:].diff(dim=1), speech[:, 2:].diff(dim=1))


def test_target_carrier_is_a_fixed_point():
    import torch

    for length in (1, 7):
        speech = torch.randn(1, length, 4).bfloat16()
        target = speech.float().mean(1, keepdim=True)
        edited = shift_mean(speech, target)
        assert edited.dtype == speech.dtype
        assert torch.equal(edited, speech)
