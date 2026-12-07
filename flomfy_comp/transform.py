"""Flomfy 2D Transform: move, rotate and scale around the image centre. The output keeps the input's
resolution (anything moved off frame is cropped); uncovered areas are black with alpha 0.

Compositing conventions (Nuke / Flame): +y moves up, positive rotation is counter-clockwise.
Colour is filtered premultiplied and divided back by the filtered alpha, so edges do not go dark.
Filters: bicubic (default), simon and lanczos4 (see _filters.py), bilinear, nearest. The kernel is not
widened when scaling down, so a large shrink can alias: use Flomfy Resize/Crop for that.
"""

import math

import torch

from ._common import ALPHA_INPUT, CATEGORY_TRANSFORM, image_and_alpha, outputs
from ._filters import KERNELS, sample_2d

FILTERS = ["bicubic", "simon", "lanczos4", "bilinear", "nearest"]


def transform(rgb, a, x, y, rotate, scale, filter_name="bicubic"):
    n, h, w, _ = rgb.shape
    if x == 0 and y == 0 and rotate == 0 and scale == 1:
        return rgb, a
    t = torch.cat([rgb * a, a], dim=-1).movedim(-1, 1)  # (N,4,H,W), premultiplied
    # Output pixel -> source pixel, in pixel units around the centre (y down in image space).
    r = math.radians(rotate)
    c, s = math.cos(r), math.sin(r)
    k = 1.0 / max(scale, 1e-6)
    # inverse of: scale, rotate counter-clockwise (screen), translate (x right, y up)
    m00, m01 = c * k, -s * k
    m10, m11 = s * k, c * k
    tx, ty = x, -y
    if filter_name in KERNELS:
        # source position of each output pixel centre: src = M (dst - T), around the centre
        u = torch.arange(w, dtype=torch.float64) + 0.5 - w / 2.0
        v = torch.arange(h, dtype=torch.float64) + 0.5 - h / 2.0
        dv, du = torch.meshgrid(v - ty, u - tx, indexing="ij")
        sx = m00 * du + m01 * dv + w / 2.0 - 0.5
        sy = m10 * du + m11 * dv + h / 2.0 - 0.5
        out = torch.cat([_sample_frame(t[i:i + 1], sx, sy, filter_name) for i in range(n)])
    else:
        out = _grid_sample(t, n, h, w, m00, m01, m10, m11, tx, ty, filter_name)
    out_a = out[..., 3:]
    out_rgb = torch.where(out_a > 1e-6, out[..., :3] / out_a.clamp(min=1e-6), torch.zeros_like(out[..., :3]))
    return out_rgb, out_a.clamp(min=0)


def _compute_device():
    try:
        import comfy.model_management as mm  # inside ComfyUI: its chosen device
        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _sample_frame(t, sx, sy, filter_name):
    """One frame through the kernel sampler, on the GPU when there is one (about 4x faster at 4K);
    falls back to the CPU when the GPU is out of memory."""
    dev = _compute_device()
    if dev.type != "cpu":
        try:
            return sample_2d(t.to(dev), sx.to(dev), sy.to(dev), filter_name).to(t.device)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
    return sample_2d(t, sx, sy, filter_name)


def _grid_sample(t, n, h, w, m00, m01, m10, m11, tx, ty, filter_name):
    # grid_sample works in normalised coords: convert pixel offsets with the half sizes
    hw, hh = w / 2.0, h / 2.0
    theta = torch.tensor([[
        [m00, m01 * hh / hw, -(m00 * tx + m01 * ty) / hw],
        [m10 * hw / hh, m11, -(m10 * tx + m11 * ty) / hh],
    ]], dtype=t.dtype, device=t.device).expand(n, 2, 3)
    grid = torch.nn.functional.affine_grid(theta, list(t.shape), align_corners=False)
    return torch.nn.functional.grid_sample(t, grid, mode=filter_name, padding_mode="zeros",
                                           align_corners=False).movedim(1, -1)


class Transform2D:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "x": ("FLOAT", {"default": 0.0, "min": -100000, "max": 100000, "step": 1, "tooltip": "Pixels, + moves right."}),
                "y": ("FLOAT", {"default": 0.0, "min": -100000, "max": 100000, "step": 1, "tooltip": "Pixels, + moves up."}),
                "rotate": ("FLOAT", {"default": 0.0, "min": -3600, "max": 3600, "step": 0.1, "tooltip": "Degrees, + is counter-clockwise."}),
                "scale": ("FLOAT", {"default": 1.0, "min": 0.001, "max": 100, "step": 0.01}),
                "filter": (FILTERS, {"default": "bicubic",
                                     "tooltip": "bicubic: Keys cubic. simon: sharper cubic. lanczos4: sharpest, can ring."}),
            },
            "optional": {"alpha": ALPHA_INPUT},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    CATEGORY = CATEGORY_TRANSFORM
    DESCRIPTION = "Move, rotate and scale around the centre. Keeps the input resolution; uncovered areas get alpha 0."

    def run(self, image, x, y, rotate, scale, filter, alpha=None):
        rgb, a = image_and_alpha(image, alpha)
        return outputs(*transform(rgb, a, x, y, rotate, scale, filter))


NODE_CLASS_MAPPINGS = {"FlomfyCompTransform2D": Transform2D}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompTransform2D": "Flomfy 2D Transform"}
