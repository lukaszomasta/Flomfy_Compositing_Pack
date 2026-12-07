"""Run from the repo root: python -m pytest tests"""

import json
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flomfy_comp import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402
from flomfy_comp._common import histogram, load_settings  # noqa: E402
from flomfy_comp.colour import DEFAULTS as COLOUR_DEFAULTS, Colour, grade  # noqa: E402
from flomfy_comp.curves import Curves, apply_curve  # noqa: E402
from flomfy_comp.levels import Levels, levels  # noqa: E402
from flomfy_comp.resize import ResizeCrop  # noqa: E402
from flomfy_comp.transform import Transform2D  # noqa: E402


def test_ids_and_names():
    ids = {"FlomfyCompMerge", "FlomfyCompViewer", "FlomfyCompLevels", "FlomfyCompCurves", "FlomfyCompColour",
           "FlomfyCompTransform2D", "FlomfyCompResizeCrop", "FlomfyCompGenerator"}
    assert ids <= set(NODE_CLASS_MAPPINGS)
    assert all(NODE_DISPLAY_NAME_MAPPINGS[i].startswith("FlomfyComp ") for i in ids)


def test_load_settings_fills_defaults_and_rejects_bad_json():
    s = load_settings('{"r": {"gamma": 2}}', {"r": {"gamma": 1, "in_black": 0}, "g": {"gamma": 1}})
    assert s == {"r": {"gamma": 2, "in_black": 0}, "g": {"gamma": 1}}
    with pytest.raises(ValueError):
        load_settings("{nope", {})


def test_histogram_shape():
    h = histogram(torch.rand(2, 32, 32, 3), torch.ones(2, 32, 32, 1))
    assert set(h) == {"r", "g", "b", "a", "l"} and all(len(v) == 128 for v in h.values())
    assert max(h["r"]) == 1.0


def test_levels_math():
    x = torch.tensor([0.0, 0.25, 0.5, 1.0, 2.0])
    p = {"in_black": 0.25, "in_white": 0.75, "gamma": 1.0, "out_black": 0.0, "out_white": 1.0}
    assert torch.allclose(levels(x, p), torch.tensor([-0.5, 0.0, 0.5, 1.5, 3.5]))
    p = {"in_black": 0.0, "in_white": 1.0, "gamma": 2.0, "out_black": 0.0, "out_white": 1.0}
    assert levels(torch.tensor([0.25]), p).item() == pytest.approx(0.5)
    p = {"in_black": 0.0, "in_white": 1.0, "gamma": 1.0, "out_black": 0.1, "out_white": 0.9}
    assert levels(torch.tensor([0.5]), p).item() == pytest.approx(0.5)


def test_levels_node_default_is_identity_and_sends_histogram():
    img = torch.rand(2, 8, 8, 3) * 2 - 0.5
    out = Levels().run(img, json.dumps({}))
    assert torch.allclose(out["result"][0], img)
    assert "flomfy_hist" in out["ui"]
    s = {"a": {"in_black": 0, "in_white": 1, "gamma": 1, "out_black": 0, "out_white": 0.5}}
    _, a = Levels().run(img, json.dumps(s))["result"]
    assert torch.allclose(a, torch.full_like(a, 0.5))


def test_curves():
    x = torch.linspace(-0.5, 1.5, 21)
    assert torch.allclose(apply_curve(x, [[0, 0], [1, 1]]), x)
    inv = apply_curve(x, [[0, 1], [1, 0]])
    assert inv[5].item() == pytest.approx(1.0, abs=1e-3) and inv[15].item() == pytest.approx(0.0, abs=1e-3)
    s_curve = apply_curve(torch.tensor([0.25, 0.5, 0.75]), [[0, 0], [0.25, 0.15], [0.75, 0.85], [1, 1]])
    assert s_curve[0].item() == pytest.approx(0.15, abs=1e-3) and s_curve[1].item() == pytest.approx(0.5, abs=1e-3)
    mono = apply_curve(torch.linspace(0, 1, 200), [[0, 0], [0.2, 0.6], [0.4, 0.65], [1, 1]])
    assert torch.all(mono[1:] >= mono[:-1] - 1e-6)  # monotone: no overshoot
    flat = apply_curve(torch.tensor([0.0, 0.1, 0.9, 1.0, 1.5]), [[0.2, 0.3], [0.8, 0.7]])
    assert torch.allclose(flat, torch.tensor([0.3, 0.3, 0.7, 0.7, 0.7]), atol=1e-3)
    img = torch.rand(1, 4, 4, 3)
    assert torch.allclose(Curves().run(img, "")["result"][0], img)


def test_colour():
    img = torch.rand(1, 4, 4, 3)
    assert torch.allclose(Colour().run(img, json.dumps(COLOUR_DEFAULTS))[0], img, atol=1e-6)
    s = load_settings(json.dumps({"gain": [2, 1, 1, 0.5]}), COLOUR_DEFAULTS)
    out = grade(torch.full((1, 1, 1, 3), 0.25), s)
    assert torch.allclose(out.flatten(), torch.tensor([0.5, 0.5, 0.25]))
    s = load_settings(json.dumps({"lift": [0.1, 0, 0, 0], "gain": [1, 1, 1, 1]}), COLOUR_DEFAULTS)
    assert grade(torch.zeros(1, 1, 1, 3), s).flatten()[0].item() == pytest.approx(0.1)
    s = load_settings(json.dumps({"contrast": [2, 1, 1, 1]}), COLOUR_DEFAULTS)
    assert grade(torch.full((1, 1, 1, 3), 0.18), s).flatten()[0].item() == pytest.approx(0.18)  # pivot holds
    s = load_settings(json.dumps({"saturation": [0, 1, 1, 1]}), COLOUR_DEFAULTS)
    grey = grade(torch.tensor([[[[1.0, 0.0, 0.0]]]]), s).flatten()
    assert torch.allclose(grey, torch.full((3,), 0.2126))
    s = load_settings(json.dumps({"hue": [120]}), COLOUR_DEFAULTS)
    assert torch.allclose(grade(torch.tensor([[[[1.0, 0.0, 0.0]]]]), s).flatten(), torch.tensor([0.0, 1.0, 0.0]), atol=1e-5)


def dot_image(h=21, w=31, y=10, x=15):
    img = torch.zeros(1, h, w, 3)
    img[0, y, x] = 1.0
    return img


def bright(img):
    i = img[0, ..., 0].argmax().item()
    return divmod(i, img.shape[2])  # (row, col)


def test_transform_directions():
    node = Transform2D()
    img = dot_image()
    out, a = node.run(img, 5, 0, 0, 1, 1, True, "nearest")
    assert bright(out) == (10, 20) and out.shape == img.shape
    out, _ = node.run(img, 0, 3, 0, 1, 1, True, "nearest")
    assert bright(out) == (7, 15)  # +y is up
    out, _ = node.run(dot_image(y=10, x=20), 0, 0, 90, 1, 1, True, "nearest")
    assert bright(out) == (5, 15)  # counter-clockwise: right of centre goes above it
    out, _ = node.run(dot_image(y=10, x=18), 0, 0, 0, 2, 1, True, "nearest")
    lit = (out[0, ..., 0] > 0.5).nonzero().float()
    # 1px dot 3px right of centre (col 18) -> a 2px block centred 6px right of centre (col 21)
    assert lit[:, 1].mean().item() == pytest.approx(21.0, abs=0.6) and lit[:, 0].mean().item() == pytest.approx(9.5, abs=0.6)
    _, a = node.run(torch.ones(1, 10, 10, 3), 5, 0, 0, 1, 1, True, "bilinear")
    assert a[0, 5, 0] == 0 and a[0, 5, 9] == 1  # uncovered area has alpha 0


def test_resize_crop():
    node = ResizeCrop()
    img = torch.rand(2, 100, 200, 3)
    out, a = node.run(img, 10, 30, 0, 20, 0, 0, True, "area")
    assert out.shape == (2, 80, 160, 3) and a.shape == (2, 80, 160)
    assert torch.allclose(out, img[:, :80, 10:170])
    out, _ = node.run(img, 0, 0, 0, 0, 100, 0, True, "bilinear")
    assert out.shape == (2, 50, 100, 3)
    out, _ = node.run(img, 0, 0, 0, 0, 0, 25, True, "bicubic")
    assert out.shape == (2, 25, 50, 3)
    out, _ = node.run(img, 0, 0, 0, 0, 64, 64, False, "nearest")
    assert out.shape == (2, 64, 64, 3)
    with pytest.raises(ValueError):
        node.run(img, 100, 100, 0, 0, 0, 0, True, "area")


def test_every_node_float32_and_passes_alpha():
    img, alpha = torch.rand(1, 8, 8, 3).half(), torch.full((1, 8, 8), 0.5)
    for out in (Levels().run(img, "", alpha)["result"], Curves().run(img, "", alpha)["result"], Colour().run(img, "", alpha),
                Transform2D().run(img, 0, 0, 0, 1, 1, True, "bilinear", alpha), ResizeCrop().run(img, 0, 0, 0, 0, 0, 0, True, "area", alpha)):
        assert out[0].dtype == torch.float32 and torch.allclose(out[1], alpha)


@pytest.mark.parametrize("filt", ["nearest", "bicubic"])
def test_transform_flip_and_separate_scale(filt):
    node = Transform2D()
    img = torch.rand(1, 12, 16, 3)
    out, a = node.run(img, 0, 0, 0, -1, 1, False, filt)
    assert torch.allclose(out, img.flip(2), atol=1e-5) and (a == 1).all()  # horizontal flip
    out, _ = node.run(img, 0, 0, 0, 1, -1, False, filt)
    assert torch.allclose(out, img.flip(1), atol=1e-5)  # vertical flip
    out, _ = node.run(img, 0, 0, 0, -1, 5, True, filt)
    assert torch.allclose(out, img.flip(2), atol=1e-5)  # uniform: scale_y takes scale_x's size, keeps its sign
    out, _ = node.run(img, 0, 0, 0, 1, -0.3, True, filt)
    assert torch.allclose(out, img.flip(1), atol=1e-5)
    out, _ = node.run(img, 0, 0, 0, -1, -1, False, filt)
    assert torch.allclose(out, img.flip(1).flip(2), atol=1e-5)
    # scale_x 2 only: a dot 3px right of centre goes 6px right, its row stays
    out, _ = node.run(dot_image(y=10, x=18), 0, 0, 0, 2, 1, False, "nearest")
    lit = (out[0, ..., 0] > 0.5).nonzero().float()
    assert lit[:, 1].mean().item() == pytest.approx(21.0, abs=0.6) and (lit[:, 0] == 10).all()
