"""FlomfyComp Resize/Crop: crop pixels off each edge, then resize. Width or height 0 keeps that size;
with keep_proportions the height follows the width (or the width follows the height when width is 0).
Filters: bicubic (default), simon and lanczos4 (see _filters.py; antialiased when shrinking), area,
bilinear, nearest."""

import torch

from ._common import ALPHA_INPUT, CATEGORY_TRANSFORM, image_and_alpha, outputs
from ._filters import KERNELS, resample_axis

FILTERS = ["bicubic", "simon", "lanczos4", "area", "bilinear", "nearest"]


def target_size(w, h, width, height, keep):
    if keep and width > 0:
        return width, max(1, round(h * width / w))
    if keep and height > 0:
        return max(1, round(w * height / h)), height
    return width or w, height or h


def resize(t, width, height, filter_name):
    """t: (N,H,W,C)."""
    if t.shape[1:3] == (height, width):
        return t
    if filter_name in KERNELS:
        return resample_axis(resample_axis(t, height, 1, filter_name), width, 2, filter_name)
    x = t.movedim(-1, 1)
    kw = {} if filter_name in ("area", "nearest") else {"align_corners": False, "antialias": True}
    mode = "nearest-exact" if filter_name == "nearest" else filter_name
    return torch.nn.functional.interpolate(x, size=(height, width), mode=mode, **kw).movedim(1, -1)


class ResizeCrop:
    @classmethod
    def INPUT_TYPES(cls):
        px = {"default": 0, "min": 0, "max": 65536, "step": 1}
        return {
            "required": {
                "image": ("IMAGE",),
                "crop_left": ("INT", dict(px)),
                "crop_right": ("INT", dict(px)),
                "crop_top": ("INT", dict(px)),
                "crop_bottom": ("INT", dict(px)),
                "width": ("INT", dict(px, tooltip="0 = keep (after the crop).")),
                "height": ("INT", dict(px, tooltip="0 = keep (after the crop). Ignored with keep_proportions when width is set.")),
                "keep_proportions": ("BOOLEAN", {"default": True}),
                "filter": (FILTERS, {"default": "bicubic",
                                     "tooltip": "bicubic: Keys cubic. simon: sharper cubic. lanczos4: sharpest, can ring. "
                                                "All three are antialiased when shrinking."}),
            },
            "optional": {"alpha": ALPHA_INPUT},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    CATEGORY = CATEGORY_TRANSFORM
    DESCRIPTION = "Crop pixels off each edge, then resize (0 = keep; keep_proportions follows the width)."

    def run(self, image, crop_left, crop_right, crop_top, crop_bottom, width, height, keep_proportions, filter, alpha=None):
        rgb, a = image_and_alpha(image, alpha)
        _, h, w, _ = rgb.shape
        if crop_left + crop_right >= w or crop_top + crop_bottom >= h:
            raise ValueError(f"crop removes the whole {w}x{h} image")
        t = torch.cat([rgb, a], dim=-1)[:, crop_top:h - crop_bottom, crop_left:w - crop_right]
        tw, th = target_size(t.shape[2], t.shape[1], width, height, keep_proportions)
        t = resize(t, tw, th, filter)
        return outputs(t[..., :3], t[..., 3:].clamp(min=0))


NODE_CLASS_MAPPINGS = {"FlomfyCompResizeCrop": ResizeCrop}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompResizeCrop": "FlomfyComp Resize/Crop"}
