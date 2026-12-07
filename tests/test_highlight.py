"""Run from the repo root: python -m pytest tests"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flomfy_comp import NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402
from flomfy_comp.highlight import CURVES, HighlightCompress, compress  # noqa: E402


def test_name():
    assert NODE_DISPLAY_NAME_MAPPINGS["FlomfyCompHighlightCompress"] == "FlomfyComp Highlight Compress"


@pytest.mark.parametrize("curve", CURVES)
def test_curve_identity_below_threshold_and_smooth_at_it(curve):
    x = torch.tensor([-0.5, 0.0, 0.3, 0.8])
    assert torch.equal(compress(x, 0.8, 2.0, curve), x)
    e = 1e-4  # slope 1 just above the threshold: no kink
    y = compress(torch.tensor([0.8 + e], dtype=torch.float64), 0.8, 2.0, curve)
    assert abs((y.item() - 0.8) / e - 1) < 1e-3


@pytest.mark.parametrize("curve", CURVES)
def test_curve_is_monotone_and_compresses(curve):
    x = torch.logspace(0, 4, 200, dtype=torch.float64)
    y = compress(x, 0.8, 2.0, curve)
    assert (y[1:] >= y[:-1]).all()  # exponential reaches the ceiling (exp underflows) far out
    assert (y < x).all()
    if curve != "log":
        assert (y <= 2.0).all()


def test_log_passes_the_ceiling():
    assert compress(torch.tensor([1000.0]), 0.8, 2.0, "log").item() > 2.0


def test_keep_hue_keeps_ratios_and_per_channel_does_not():
    px = torch.tensor([[[[40.0, 10.0, 2.0]]]])
    node = HighlightCompress()
    keep = node.run(px, 0.8, 2.0, "rational", "max (keep hue)")["result"][0][0, 0, 0]
    assert keep.max().item() < 2.0
    assert torch.allclose(keep / keep[0], torch.tensor([1.0, 0.25, 0.05]), atol=1e-6)
    per = node.run(px, 0.8, 2.0, "rational", "per channel")["result"][0][0, 0, 0]
    assert per[1] / per[0] > 0.8  # bright colours drift towards white


def test_dark_pixels_untouched_alpha_kept_and_ui():
    img = torch.rand(2, 8, 8, 4) * 0.7
    out = HighlightCompress().run(img, 0.8, 2.0, "exponential", "luminance")
    assert torch.equal(out["result"][0], img[..., :3])
    assert torch.equal(out["result"][1], img[..., 3])
    st = out["ui"]["flomfy_stops"][0]
    assert len(st["in"]) == len(st["out"]) == 96 and st["hi"] >= 2


def test_ceiling_must_be_above_threshold():
    with pytest.raises(ValueError):
        HighlightCompress().run(torch.ones(1, 2, 2, 3), 2.0, 1.0, "rational", "per channel")
