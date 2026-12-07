"""Run from the repo root: python -m pytest tests"""

import os
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flomfy_comp import NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402
from flomfy_comp._filters import KERNELS, kernel  # noqa: E402
from flomfy_comp.blur import FILTERS, Blur, kernel_1d  # noqa: E402
from flomfy_comp.resize import ResizeCrop  # noqa: E402
from flomfy_comp.transform import Transform2D  # noqa: E402


def test_names_and_defaults():
    assert NODE_DISPLAY_NAME_MAPPINGS["FlomfyCompBlur"] == "FlomfyComp Blur"
    assert Blur.INPUT_TYPES()["required"]["filter"][1]["default"] == "gaussian"
    assert Transform2D.INPUT_TYPES()["required"]["filter"][1]["default"] == "bicubic"
    assert ResizeCrop.INPUT_TYPES()["required"]["filter"][1]["default"] == "bicubic"
    for node in (Transform2D, ResizeCrop):
        assert {"simon", "lanczos4", "bicubic"} <= set(node.INPUT_TYPES()["required"]["filter"][0])


@pytest.mark.parametrize("name", KERNELS)
def test_kernels_interpolate(name):
    x = torch.tensor([0.0, 1.0, -1.0, 2.0, -2.0, 2.5])
    assert torch.allclose(kernel(name, x), torch.tensor([1.0, 0, 0, 0, 0, 0]), atol=1e-6)
    s = sum(kernel(name, torch.tensor([0.3 + i], dtype=torch.float64)) for i in range(-2, 3))
    assert abs(s.item() - 1) < 0.02  # close to a partition of unity


@pytest.mark.parametrize("name", KERNELS)
def test_transform_kernels_identity_and_shift(name):
    img = torch.rand(1, 16, 20, 3)
    out, a = Transform2D().run(img, 3, 0, 0, 1, 1, True, name)
    assert torch.allclose(out[:, :, 3:], img[:, :, :-3], atol=1e-5)  # whole-pixel move is exact
    assert (a[:, :, :3] == 0).all() and (a[:, :, 5:] == 1).all()


@pytest.mark.parametrize("name", KERNELS)
def test_resize_kernels_keep_flat_and_shape(name):
    flat = torch.full((1, 40, 60, 3), 0.37)
    for w in (30, 120):
        out, a = ResizeCrop().run(flat, 0, 0, 0, 0, w, 0, True, name)
        assert out.shape[1:3] == (w * 2 // 3, w) and torch.allclose(out, torch.tensor(0.37), atol=1e-5)
        assert torch.allclose(a, torch.tensor(1.0))


def test_resize_shrink_is_antialiased():
    stripes = torch.zeros(1, 8, 64, 3)
    stripes[:, :, ::2] = 1  # 1-pixel stripes: averaged out when shrunk 4x, not aliased
    out, _ = ResizeCrop().run(stripes, 0, 0, 0, 0, 16, 8, False, "lanczos4")
    assert torch.allclose(out[:, :, 2:-2], torch.tensor(0.5), atol=0.02)  # borders repeat the edge pixel


@pytest.mark.parametrize("name", FILTERS)
def test_blur_kernels(name):
    k = kernel_1d(name, 5)
    assert abs(k.sum().item() - 1) < 1e-5 and torch.allclose(k, k.flip(0))
    assert k.argmax().item() == (len(k) - 1) // 2 or name == "box"


@pytest.mark.parametrize("name", FILTERS)
def test_blur_keeps_flat_with_repeat_edge_and_darkens_without(name):
    flat = torch.full((1, 30, 40, 3), 0.6)
    out, a = Blur().run(flat, name, 6, True)
    assert torch.allclose(out, torch.tensor(0.6), atol=1e-4) and torch.allclose(a, torch.tensor(1.0), atol=1e-4)
    out, a = Blur().run(flat, name, 6, False)
    assert a[0, 0, 0] < 0.5 and abs(a[0, 15, 20].item() - 1) < 1e-4
    # colour is unpremultiplied, so the edge keeps its colour while alpha falls
    assert torch.allclose(out[0, 0, 0], torch.tensor(0.6), atol=1e-3)


def test_blur_spreads_a_dot_and_keeps_energy():
    img = torch.zeros(1, 41, 41, 3)
    img[0, 20, 20] = 1
    out, _ = Blur().run(img, "gaussian", 4, True)
    assert abs(out[0, ..., 0].sum().item() - 1) < 1e-3
    assert out[0, 20, 20, 0] > out[0, 20, 24, 0] > out[0, 20, 30, 0] >= -1e-6
    out0, _ = Blur().run(img, "box", 0, True)
    assert torch.equal(out0, img)


def test_blur_large_size_is_fast():
    img = torch.rand(1, 1080, 1920, 3)
    t = time.time()
    Blur().run(img, "gaussian", 200, True)
    assert time.time() - t < 10
