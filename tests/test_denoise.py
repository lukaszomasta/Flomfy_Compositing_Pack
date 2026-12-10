"""Run from the repo root: python -m pytest tests"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flomfy_comp import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402
from flomfy_comp.denoise import Denoise, unclip_blacks  # noqa: E402

SIGMA = 0.03


def plate(frames=9, h=96, w=128, seed=0):
    """A textured picture panning 2 px a frame, with grain on top. Returns (clean, noisy)."""
    g = torch.Generator().manual_seed(seed)
    big = torch.nn.functional.avg_pool2d(torch.rand(1, 3, h, w + 2 * frames, generator=g), 5, 1, 2)[0]
    ys = torch.linspace(0, 6.28, h)[:, None]
    big = big * 0.4 + 0.3 + 0.1 * torch.sin(ys * 3)[None]
    clean = torch.stack([big[:, :, 2 * i:2 * i + w].permute(1, 2, 0) for i in range(frames)])
    noisy = clean + torch.randn(clean.shape, generator=g) * SIGMA
    return clean, noisy


def run(image, **kw):
    args = dict(output="result", amount=1.0, chroma=1.5, frames=4, motion_tolerance=1.0, shadow_lift=0.0, mix=1.0)
    args.update(kw)
    return Denoise().run(image, **args)


def rms(t):
    return t.pow(2).mean().sqrt().item()


def test_registered():
    assert NODE_DISPLAY_NAME_MAPPINGS["FlomfyCompDenoise"] == "FlomfyComp Denoise"
    assert NODE_CLASS_MAPPINGS["FlomfyCompDenoise"] is Denoise


def test_temporal_removes_most_noise_and_keeps_the_picture():
    clean, noisy = plate()
    out, alpha = run(noisy)
    mid = slice(4, -4)
    before = rms((noisy - clean)[4, mid, mid])
    after = rms((out - clean)[4, mid, mid])
    assert after < 0.5 * before
    assert abs(out.mean().item() - noisy.mean().item()) < 2e-3
    assert out.shape == noisy.shape and alpha.shape == noisy.shape[:3]


def test_frames_0_still_denoises_measuring_on_the_neighbours():
    clean, noisy = plate()
    out, _ = run(noisy, frames=0)
    assert rms(out[4] - clean[4]) < 0.6 * rms(noisy[4] - clean[4])


def test_a_single_still_denoises():
    clean, noisy = plate()
    out, _ = run(noisy[4:5], frames=3)
    assert out.shape[0] == 1
    assert rms(out[0] - clean[4]) < 0.6 * rms(noisy[4] - clean[4])


def test_live_frame_is_one_frame_matching_the_full_run():
    _, noisy = plate()
    full, _ = run(noisy)
    one, a = run(noisy, live_frame=3)
    assert one.shape[0] == 1 and a.shape[0] == 1
    assert torch.allclose(one[0], full[3], atol=1e-4)


def test_noise_output_mix_and_mask():
    _, noisy = plate(frames=3)
    res, _ = run(noisy, frames=1)
    noise, _ = run(noisy, frames=1, output="noise")
    assert torch.allclose(noise, noisy - res, atol=1e-5)
    off, _ = run(noisy, frames=1, mix=0.0)
    assert torch.allclose(off, noisy)
    masked, _ = run(noisy, frames=1, mask=torch.zeros(1, 96, 128))
    assert torch.allclose(masked, noisy)
    inv, _ = run(noisy, frames=1, mask=torch.zeros(1, 96, 128), invert_mask=True)
    assert torch.allclose(inv, res, atol=1e-5)


def test_unclip_blacks_lowers_only_near_black():
    s = torch.full((3,), 0.05)
    lifted = s / (2 * torch.pi) ** 0.5   # what clipping noise of sigma s at true black averages to
    v = torch.tensor([lifted[0].item(), 0.5, 1.0])
    out = unclip_blacks(v, s, 1.0)
    assert abs(out[0].item()) < 2e-3
    assert torch.allclose(out[1:], v[1:], atol=1e-4)


def test_unclip_blacks_zero_and_negative_stay_close():
    # no solution below 0: values there are lowered as much as one at the floor, never run off
    s = torch.full((6,), 0.005)
    v = torch.tensor([1e-4, 1e-6, 0.0, -0.0005, -0.002, -0.03])
    out = unclip_blacks(v, s, 1.0)
    assert torch.isfinite(out).all()
    assert (out <= v).all()
    assert (v - out).max() < 6 * 0.005           # a few sigma at most
    drop = v - out
    assert torch.allclose(drop[2:], drop[2], atol=1e-6)  # the same drop all the way below the floor


def fine(t):
    """The finest detail of the brightness: t minus its 3x3 mean."""
    y = t.mean(-1)[:, None]
    return (y - torch.nn.functional.avg_pool2d(y, 3, 1, 1, count_include_pad=False))[:, 0, 2:-2, 2:-2]


def test_detail_recovery_gives_back_detail_without_the_grain():
    clean, noisy = plate()
    base = run(noisy, amount=2.0)[0][4]
    more = run(noisy, amount=2.0, detail=1.0)[0][4]
    truth = fine(clean[4:5])
    kept = lambda out: (fine(out[None]) * truth).sum() / (truth * truth).sum()
    assert kept(more) > kept(base)                                       # more of the picture's fine detail
    assert rms(more - clean[4]) < 1.15 * rms(base - clean[4])            # without bringing the grain back
    assert torch.equal(run(noisy, detail=0.0)[0], run(noisy)[0])         # off by default


def test_sharpen_sharpens_detail_and_limits_halos():
    clean, noisy = plate()
    base, sharp = run(noisy)[0][4], run(noisy, sharpen=1.0)[0][4]
    assert rms(fine(sharp[None])) > 1.1 * rms(fine(base[None]))
    free = run(noisy, sharpen=1.0, halo=1.0)[0][4]
    held = run(noisy, sharpen=1.0, halo=0.0)[0][4]
    y = base.mean(-1)[None, None]
    hi = torch.nn.functional.max_pool2d(y, 3, 1, 1)[0, 0]
    over = lambda out: (out.mean(-1) - hi).clamp(min=0).mean().item()
    assert over(held) < 0.5 * over(free)
    flat = torch.full((5, 64, 64, 3), 0.4) + torch.randn(5, 64, 64, 3, generator=torch.Generator().manual_seed(3)) * SIGMA
    assert rms(run(flat, sharpen=1.0)[0] - 0.4) < 1.15 * rms(run(flat)[0] - 0.4)  # leftover grain is not sharpened


def test_detail_and_sharpen_on_a_single_still():
    clean, noisy = plate(frames=1)
    out = run(noisy, detail=1.0, sharpen=0.5)[0]
    assert out.shape == noisy.shape and torch.isfinite(out).all()


def test_detail_and_sharpen_stay_finite_on_flat_and_clipped_areas():
    clean, noisy = plate()
    noisy[:, :30] = 1.0  # clipped: no detail at all
    out = run(noisy, detail=1.0, sharpen=1.0, sharpen_size=2.5)[0]
    assert torch.isfinite(out).all()
    assert (out[:, 4:26, 4:-4] - 1.0).abs().max() < 1e-3  # flat stays flat (bar bleed from the texture below)
