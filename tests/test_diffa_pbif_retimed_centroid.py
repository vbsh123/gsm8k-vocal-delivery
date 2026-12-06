import torch

import diffa_pbif_retimed_centroid as pilot
from run_queues.flipped_budget import WAV_HASHES


def test_retiming_recomputes_the_source_mean_on_the_target_grid():
    clips = pilot.pilot.read(pilot.comparison.timing.ALIGNMENT)["clips"]
    sad = clips[WAV_HASHES["sad"]]
    terrified = clips[WAV_HASHES["terrified"]]
    x = torch.arange(47, dtype=torch.float32)[None, :, None] ** 2
    ref = torch.linspace(-4, 6, 37)[None, :, None]
    target_mean = ref.mean(1, keepdim=True)
    timing = pilot.comparison.timing.edit_sequence(
        x, ref, sad, terrified, "timing-only"
    )
    result = pilot.retime_then_shift(
        x, ref=ref, target_mean=target_mean, source_clip=sad, target_clip=terrified
    )
    assert result.shape == ref.shape
    assert not torch.allclose(x.mean(), timing.mean())
    torch.testing.assert_close(result.mean(), target_mean.squeeze(), atol=1e-4, rtol=0)
    torch.testing.assert_close(
        result.diff(dim=1), timing.diff(dim=1), atol=1e-4, rtol=0
    )
