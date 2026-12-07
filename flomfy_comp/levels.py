"""FlomfyComp Levels: After Effects style Levels for the RGB master and R, G, B, A separately.

Settings live in one JSON string, edited by the Levels panel in web/grade_widgets.js (histogram,
input black / gamma / white and output black / white per channel). Per-channel levels apply first,
then the RGB master (as in Photoshop / After Effects). Float in, float out: nothing is clipped.
"""

import json

import torch

from ._common import ALPHA_INPUT, CATEGORY_COLOUR, histogram, image_and_alpha, load_settings, outputs

CHANNELS = ("rgb", "r", "g", "b", "a")
IDENTITY = {"in_black": 0.0, "in_white": 1.0, "gamma": 1.0, "out_black": 0.0, "out_white": 1.0}
DEFAULTS = {c: dict(IDENTITY) for c in CHANNELS}


def levels(x, p):
    """x: tensor. p: in_black, in_white, gamma, out_black, out_white. Gamma > 1 brightens (as in AE)."""
    if p == IDENTITY:
        return x
    span = p["in_white"] - p["in_black"]
    x = (x - p["in_black"]) / (span if abs(span) > 1e-6 else 1e-6)
    g = max(float(p["gamma"]), 1e-4)
    if g != 1.0:
        x = torch.where(x > 0, x.clamp(min=0) ** (1.0 / g), x)  # negatives pass through linearly
    return p["out_black"] + x * (p["out_white"] - p["out_black"])


class Levels:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "settings": ("STRING", {"default": json.dumps(DEFAULTS), "tooltip": "Edited by the Levels panel."}),
            },
            "optional": {"alpha": ALPHA_INPUT},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    CATEGORY = CATEGORY_COLOUR
    DESCRIPTION = "After Effects style Levels: RGB master plus R, G, B and A, with a histogram."

    def run(self, image, settings, alpha=None):
        s = load_settings(settings, DEFAULTS)
        rgb, a = image_and_alpha(image, alpha)
        hist = histogram(rgb, a)
        rgb = torch.stack([levels(rgb[..., i], s[c]) for i, c in enumerate("rgb")], dim=-1)
        rgb = levels(rgb, s["rgb"])
        a = levels(a, s["a"])
        return {"ui": {"flomfy_hist": [hist]}, "result": outputs(rgb, a)}


NODE_CLASS_MAPPINGS = {"FlomfyCompLevels": Levels}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompLevels": "FlomfyComp Levels"}
