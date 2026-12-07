"""Run from the repo root: python -m pytest tests"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flomfy_comp import NODE_CLASS_MAPPINGS  # noqa: E402
from flomfy_comp.merge import OPERATIONS, MergeImages, merge  # noqa: E402
from flomfy_comp.viewer import Viewer  # noqa: E402


def px(v):
    """One-pixel (1,1,1,3) colour or (1,1,1,1) alpha tensor."""
    return torch.tensor(v, dtype=torch.float32).reshape(1, 1, 1, -1)


def test_node_ids_are_stable():
    assert "FlomfyCompMerge" in NODE_CLASS_MAPPINGS


def test_all_thirty_operations():
    assert len(OPERATIONS) == 29 and "matte" not in OPERATIONS


@pytest.mark.parametrize("op,A,B,a,b,expected", [
    ("over", 0.5, 0.2, 0.5, 1.0, 0.25 + 0.2 * 0.5),
    ("under", 0.5, 0.2, 0.5, 0.5, 0.25 * 0.5 + 0.1),
    ("plus", 0.8, 0.7, 1, 1, 1.5),
    ("minus", 0.8, 0.3, 1, 1, 0.5),
    ("from", 0.3, 0.8, 1, 1, 0.5),
    ("multiply", 0.5, 0.4, 1, 1, 0.2),
    ("multiply", -0.5, -0.4, 1, 1, -0.5),
    ("screen", 0.5, 0.5, 1, 1, 0.75),
    ("screen", 2.0, 0.5, 1, 1, 2.0),
    ("average", 0.2, 0.6, 1, 1, 0.4),
    ("difference", 0.2, 0.6, 1, 1, 0.4),
    ("divide", 0.5, 0.25, 1, 1, 2.0),
    ("divide", 0.5, 0.0, 1, 1, 0.5),
    ("exclusion", 0.5, 0.5, 1, 1, 0.5),
    ("geometric", 0.5, 0.5, 1, 1, 0.5),
    ("geometric", 0.0, 0.5, 1, 1, 0.0),
    ("hypot", 0.3, 0.4, 1, 1, 0.5),
    ("max", 0.3, 0.4, 1, 1, 0.4),
    ("min", 0.3, 0.4, 1, 1, 0.3),
    ("copy", 0.3, 0.4, 1, 1, 0.3),
    ("in", 0.6, 0.4, 1, 0.5, 0.3),
    ("out", 0.6, 0.4, 1, 0.5, 0.3),
    ("mask", 0.6, 0.4, 0.5, 1, 0.2),
    ("stencil", 0.6, 0.4, 0.25, 1, 0.3),
    ("atop", 0.6, 0.4, 0.5, 0.5, 0.3 * 0.5 + 0.2 * 0.5),
    ("xor", 0.6, 0.4, 0.5, 0.5, 0.3 * 0.5 + 0.2 * 0.5),
    ("color-dodge", 0.5, 0.25, 1, 1, 0.5),
    ("color-burn", 0.5, 0.75, 1, 1, 0.5),
    ("overlay", 0.5, 0.25, 1, 1, 0.25),
    ("hard-light", 0.25, 0.5, 1, 1, 0.25),
    ("hard-light", 0.75, 0.5, 1, 1, 0.75),
    ("hard-light", 1.0, 0.3, 1, 1, 1.0),
    ("hard-light", 1.5, 0.5, 1, 1, 1.5),
    ("soft-light", 0.5, 0.3, 1, 1, 0.3),
    ("soft-light", 0.0, 0.5, 1, 1, 0.25),
    ("soft-light", 1.0, 0.25, 1, 1, 0.5),
    ("soft-light", 1.0, 0.64, 1, 1, 0.8),
    ("conjoint-over", 0.5, 0.4, 0.5, 0.5, 0.5 * 0.5 + 0.2 * 0.0),
    ("conjoint-over", 0.9, 0.4, 0.9, 0.5, 0.9 * 0.9),
    ("disjoint-over", 0.5, 0.4, 0.5, 0.4, 0.25 + 0.16),
])
def test_operation_values(op, A, B, a, b, expected):
    # Straight inputs: the node premultiplies them.
    rgb, _ = merge(px([A] * 3), px([a]), px([B] * 3), px([b]), op)
    assert rgb[0, 0, 0, 0].item() == pytest.approx(expected, abs=1e-5)


def test_over_alpha_and_mix_and_mask():
    A, a, B, b = px([1.0] * 3), px([0.5]), px([0.0] * 3), px([0.0])
    rgb, alpha = merge(A, a, B, b, "over")
    assert alpha.item() == pytest.approx(0.5)
    assert rgb[..., 0].item() == pytest.approx(0.5)
    rgb, alpha = merge(A, a, B, b, "over", mix=0.5)
    assert rgb[..., 0].item() == pytest.approx(0.25)
    rgb, _ = merge(A, a, B, b, "over", mask=px([0.0]))
    assert rgb[..., 0].item() == pytest.approx(0.0)


def test_premultiplied_mode_does_not_multiply_again():
    rgb, _ = merge(px([0.5] * 3), px([0.5]), px([0.0] * 3), px([1.0]), "over", premultiplied=True)
    assert rgb[..., 0].item() == pytest.approx(0.5)


def test_no_nans_on_edge_values():
    vals = torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.0])
    A, B = torch.meshgrid(vals, vals, indexing="ij")
    A, B = A.reshape(1, 5, 5, 1).expand(-1, -1, -1, 3), B.reshape(1, 5, 5, 1).expand(-1, -1, -1, 3)
    for a_val in (0.0, 0.5, 1.0):
        for b_val in (0.0, 0.5, 1.0):
            a = torch.full((1, 5, 5, 1), a_val)
            b = torch.full((1, 5, 5, 1), b_val)
            for op in OPERATIONS:
                rgb, alpha = merge(A, a, B, b, op)
                assert torch.isfinite(rgb).all() and torch.isfinite(alpha).all(), op


def test_node_sizes_batches_and_rgba():
    node = MergeImages()
    A = torch.ones((1, 4, 4, 4))
    A[..., 3] = 0.0  # fully transparent RGBA
    B = torch.full((3, 8, 6, 3), 0.25)
    image, alpha = node.run(A, B, "over", 1.0, "straight (premultiply here)")
    assert image.shape == (3, 8, 6, 3) and alpha.shape == (3, 8, 6)
    assert torch.allclose(image, B)
    image, _ = node.run(torch.ones((1, 4, 4, 3)), B, "over", 1.0, "straight (premultiply here)")
    assert image[0, 4, 3, 0] == 1.0 and image[0, 0, 0, 0] == 0.25  # A centred, opaque
    image, _ = node.run(torch.ones((2, 10, 10, 3)), B, "over", 1.0, "premultiplied",
                        front_matte=torch.ones((1, 10, 10)), mask=torch.ones((8, 6)))
    assert torch.allclose(image, torch.ones_like(image))
    image, _ = node.run(torch.ones((5, 8, 6, 3)), B[:1], "over", 1.0, "premultiplied")
    assert image.shape[0] == 5  # still back held under a moving front


def test_merge_is_float32():
    image, _ = MergeImages().run(torch.rand((1, 4, 4, 3)).half(), torch.rand((1, 4, 4, 3)).half(), "plus", 1.0, "premultiplied")
    assert image.dtype == torch.float32


def test_viewer_preview_files(tmp_path, monkeypatch):
    import flomfy_comp.preview as preview

    class FakePaths:
        @staticmethod
        def get_temp_directory():
            return str(tmp_path)

    monkeypatch.setattr(preview, "folder_paths", FakePaths)
    ui = Viewer().run(torch.rand((3, 600, 1000, 3)).half())["ui"]
    assert len(ui["flomfy_frames"]) == 3 and len(ui["flomfy_alpha"]) == 3 and ui["flomfy_size"] == [1000, 600]
    from PIL import Image
    im = Image.open(tmp_path / "flomfy_comp" / ui["flomfy_frames"][0]["filename"])
    assert im.size == (1000, 600)  # full: the output resolution
    im = Image.open(tmp_path / "flomfy_comp" / ui["flomfy_proxy_frames"][0]["filename"])
    assert im.size == (512, 307)
    assert len(ui["flomfy_proxy_alpha"]) == 3
