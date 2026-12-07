"""Run from the repo root: python -m pytest tests"""

import json
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flomfy_comp.roto import Roto, bezier_polygon, rasterize, render_frame, shape_points  # noqa: E402

K = 0.5522847498  # bezier circle constant


def square(x0, y0, x1, y1):
    return [[x0, y0, 0, 0, 0, 0], [x1, y0, 0, 0, 0, 0], [x1, y1, 0, 0, 0, 0], [x0, y1, 0, 0, 0, 0]]


def circle(cx, cy, r):
    k = K * r
    return [[cx, cy - r, -k, 0, k, 0], [cx + r, cy, 0, -k, 0, k], [cx, cy + r, k, 0, -k, 0], [cx - r, cy, 0, k, 0, -k]]


def shape(points_by_frame, **kw):
    return {"name": "s", "visible": True, "invert": False, "opacity": 1, "feather": 0, "mode": "over",
            "keys": {str(f): p for f, p in points_by_frame.items()}, **kw}


def test_square_is_pixel_exact():
    m = rasterize(bezier_polygon(square(10, 20, 30, 25)), 50, 50)
    assert m.sum().item() == pytest.approx(20 * 5)
    assert m[22, 15] == 1 and m[19, 15] == 0 and m[22, 9] == 0 and m[22, 30] == 0


def test_half_pixel_edge_is_antialiased():
    m = rasterize(bezier_polygon(square(10.5, 10, 20, 20)), 30, 30)
    assert m[15, 10].item() == pytest.approx(0.5, abs=0.13)


def test_circle_area():
    m = rasterize(bezier_polygon(circle(100, 100, 60)), 200, 200)
    assert m.sum().item() == pytest.approx(math.pi * 60 * 60, rel=0.01)


def test_feather_keeps_area_and_softens():
    hard = rasterize(bezier_polygon(square(40, 40, 60, 60)), 100, 100)
    soft = rasterize(bezier_polygon(square(40, 40, 60, 60)), 100, 100, feather=8)
    assert soft.sum().item() == pytest.approx(hard.sum().item(), rel=0.02)
    assert 0.3 < soft[50, 40].item() < 0.7 and soft[50, 50].item() > 0.95


def test_keys_interpolate_linearly_and_hold():
    s = shape({10: square(0, 0, 10, 10), 20: square(10, 0, 20, 10)})
    assert shape_points(s, 0) == square(0, 0, 10, 10)
    assert shape_points(s, 15)[0][0] == pytest.approx(5)
    assert shape_points(s, 99) == square(10, 0, 20, 10)


def test_modes_invert_opacity():
    a = shape({0: square(0, 0, 10, 10)})
    b = shape({0: square(5, 0, 10, 10)}, mode="subtract")
    m = render_frame([a, b], 0, 10, 20, {})
    assert m.sum().item() == pytest.approx(50)
    m = render_frame([shape({0: square(0, 0, 10, 10)}, invert=True, opacity=0.5)], 0, 10, 20, {})
    assert m.sum().item() == pytest.approx(0.5 * 100)
    m = render_frame([a, shape({0: square(5, 0, 15, 10)}, mode="intersect")], 0, 10, 20, {})
    assert m.sum().item() == pytest.approx(50)
    m = render_frame([shape({0: square(0, 0, 10, 10)}, visible=False)], 0, 10, 20, {})
    assert m.sum().item() == 0


def test_node_animates_and_combines():
    s = {"shapes": [shape({0: square(0, 0, 4, 4), 2: square(4, 0, 8, 4)})]}
    img = torch.rand(3, 8, 8, 3)
    out = Roto().run(img, json.dumps(s), "replace")
    image, alpha = out["result"]
    assert torch.allclose(image, img) and alpha.shape == (3, 8, 8)
    assert alpha[0, 1, 1] == 1 and alpha[2, 1, 1] == 0 and alpha[2, 1, 5] == 1
    assert alpha[1, :4, :].sum().item() == pytest.approx(16)  # halfway: moved 2px
    _, alpha = Roto().run(img, json.dumps(s), "multiply", torch.full((3, 8, 8), 0.5))["result"]
    assert alpha[0, 1, 1].item() == pytest.approx(0.5)
    _, alpha = Roto().run(img, json.dumps({"shapes": []}), "over", torch.full((3, 8, 8), 0.5))["result"]
    assert torch.allclose(alpha, torch.full_like(alpha, 0.5))
    with pytest.raises(ValueError):
        Roto().run(img, "{bad", "replace")
