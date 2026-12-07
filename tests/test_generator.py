import os
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flomfy_comp.generator import Generator, parse_colour  # noqa: E402


def test_parse_colour():
    assert parse_colour("[1.5, 0.25, -0.1]") == [1.5, 0.25, -0.1]
    assert parse_colour("#ff8000") == pytest.approx([1.0, 128 / 255, 0.0])
    assert parse_colour("#f80") == pytest.approx([1.0, 136 / 255, 0.0])
    assert parse_colour("") == [0.5, 0.5, 0.5]
    with pytest.raises(ValueError):
        parse_colour("[1, 2]")
    with pytest.raises(ValueError):
        parse_colour("#12345")


def test_solid():
    img, a = Generator().run("solid colour", 40, 20, 16, 0, "[2.0, 0.5, 0.25]")
    assert img.shape == (1, 20, 40, 3) and a.shape == (1, 20, 40) and (a == 1).all()
    assert torch.allclose(img[0, 7, 9], torch.tensor([2.0, 0.5, 0.25]))


def test_checkerboard():
    img, _ = Generator().run("checkerboard", 40, 20, 4, 0, "")  # 10px squares
    assert img.shape == (1, 20, 40, 3)
    assert img[0, 0, 0, 0] == 1 and img[0, 0, 10, 0] == 0.5 and img[0, 10, 0, 0] == 0.5 and img[0, 10, 10, 0] == 1
    assert set(img.unique().tolist()) == {0.5, 1.0}


def test_voronoi():
    g = Generator()
    a, _ = g.run("voronoi", 64, 36, 4, 0, "")
    b, _ = g.run("voronoi", 64, 36, 4, 0, "")
    c, _ = g.run("voronoi", 64, 36, 4, 1, "")
    assert torch.equal(a, b) and not torch.equal(a, c)  # same variation, same picture
    n = len(a[0].reshape(-1, 3).unique(dim=0))
    assert 4 <= n <= 5 * 3 * 2  # about density x (density * h / w) cells
    t = time.time()
    g.run("voronoi", 1920, 1088, 16, 0, "")
    assert time.time() - t < 5
