"""FlomfyComp Colour: Nuke Grade / ColorCorrect style lift, gamma, gain, contrast, saturation and hue.

Each control has a master value and R, G, B values (hue is master only: a hue rotation turns the
colour as a whole, so it has no single-channel form). The panel in web/grade_widgets.js edits one
JSON string. Per channel: lift adds to the master lift, every other control multiplies the master.

Order: lift/gain (out = lift + x * (gain - lift)), gamma, contrast around 0.18 grey,
saturation (Rec.709 luma), hue rotation around the grey axis. Negative values pass through gamma and
contrast linearly. Nothing is clipped.
"""

import json
import math

import torch

from ._common import ALPHA_INPUT, CATEGORY_COLOUR, image_and_alpha, load_settings, outputs

CONTROLS = ("lift", "gamma", "gain", "contrast", "saturation")
DEFAULTS = {"lift": [0.0, 0.0, 0.0, 0.0], "gamma": [1.0, 1.0, 1.0, 1.0], "gain": [1.0, 1.0, 1.0, 1.0],
            "contrast": [1.0, 1.0, 1.0, 1.0], "saturation": [1.0, 1.0, 1.0, 1.0], "hue": [0.0]}
PIVOT = 0.18
LUMA = (0.2126, 0.7152, 0.0722)


def per_channel(values, additive):
    """[master, r, g, b] -> (r, g, b) effective values."""
    m = float(values[0])
    return [m + float(v) if additive else m * float(v) for v in values[1:4]]


def hue_matrix(degrees):
    """Rotation by `degrees` around the grey (1,1,1) axis, as a 3x3 matrix applied to RGB rows."""
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    k = 1.0 / 3.0
    sq = math.sqrt(k)
    return torch.tensor([
        [c + (1 - c) * k, k * (1 - c) - sq * s, k * (1 - c) + sq * s],
        [k * (1 - c) + sq * s, c + (1 - c) * k, k * (1 - c) - sq * s],
        [k * (1 - c) - sq * s, k * (1 - c) + sq * s, c + (1 - c) * k],
    ])


def grade(rgb, s):
    def vec(v):
        return torch.tensor(v, dtype=rgb.dtype, device=rgb.device)

    lift, gain = vec(per_channel(s["lift"], True)), vec(per_channel(s["gain"], False))
    x = lift + rgb * (gain - lift)
    gamma = vec(per_channel(s["gamma"], False)).clamp(min=1e-4)
    if not torch.all(gamma == 1):
        x = torch.where(x > 0, x.clamp(min=0) ** (1.0 / gamma), x)
    contrast = vec(per_channel(s["contrast"], False))
    if not torch.all(contrast == 1):
        x = torch.where(x > 0, PIVOT * (x.clamp(min=0) / PIVOT) ** contrast, x * contrast)
    sat = vec(per_channel(s["saturation"], False))
    if not torch.all(sat == 1):
        luma = (x * vec(LUMA)).sum(-1, keepdim=True)
        x = luma + (x - luma) * sat
    hue = float(s["hue"][0])
    if hue % 360:
        x = x @ hue_matrix(hue).to(x).T
    return x


class Colour:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "settings": ("STRING", {"default": json.dumps(DEFAULTS), "tooltip": "Edited by the Colour panel."}),
            },
            "optional": {"alpha": ALPHA_INPUT},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    CATEGORY = CATEGORY_COLOUR
    DESCRIPTION = "Lift, gamma, gain, contrast, saturation (master + R, G, B) and hue, like Nuke's Grade."

    def run(self, image, settings, alpha=None):
        s = load_settings(settings, DEFAULTS)
        rgb, a = image_and_alpha(image, alpha)
        return outputs(grade(rgb, s), a)


NODE_CLASS_MAPPINGS = {"FlomfyCompColour": Colour}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompColour": "FlomfyComp Colour"}
