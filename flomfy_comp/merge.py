"""Merge: combine image A with image B using a compositing operation (over, plus, screen, ...).

Conventions (as in a compositing package):
  A, B  = colour of the front (A) and back (B) inputs, premultiplied by their alpha
  a, b  = alpha (matte) of front and back (1 = opaque)
The operation runs on R, G, B and on alpha (with A=a, B=b there), so the output alpha
follows the same rule. B is the background: the output has B's size and frame count.
"""

import torch

from ._common import CATEGORY_MERGE, match_frames, place_on_canvas, split_alpha

EPS = 1e-8


def _div(x, y):
    """x / y, with 0 where y is 0."""
    safe = torch.where(y.abs() > EPS, y, torch.ones_like(y))
    return torch.where(y.abs() > EPS, x / safe, torch.zeros_like(x))


def _atop(A, B, a, b):
    return A * b + B * (1 - a)


def _average(A, B, a, b):
    return (A + B) / 2


def _color_burn(A, B, a, b):
    return 1 - (1 - B) / torch.clamp(torch.maximum(A, 1 - B), min=EPS)


def _color_dodge(A, B, a, b):
    return B / torch.clamp(torch.maximum(1 - A, B), min=EPS)


def _conjoint_over(A, B, a, b):
    return torch.where(a > b, A, A + B * (1 - _div(a, b)))


def _copy(A, B, a, b):
    return A


def _difference(A, B, a, b):
    return (A - B).abs()


def _disjoint_over(A, B, a, b):
    return torch.where(a + b < 1, A + B, A + _div(B * (1 - a), b))


def _divide(A, B, a, b):
    return torch.where(B > 0, _div(A, B), A)


def _exclusion(A, B, a, b):
    return A + B - 2 * A * B


def _from(A, B, a, b):
    return B - A


def _geometric(A, B, a, b):
    return torch.where((A > 0) & (B > 0), _div(2 * A * B, A + B), torch.zeros_like(A))


def _hard_light(A, B, a, b):
    # Adobe / Flame: multiply where A <= 0.5, screen where A > 0.5. Values above 1 pass through.
    return torch.where(A <= 0.5, 2 * A * B, 1 - 2 * (1 - A) * (1 - B))


def _hypot(A, B, a, b):
    return torch.sqrt(A * A + B * B)


def _in(A, B, a, b):
    return A * b


def _mask(A, B, a, b):
    return B * a


def _max(A, B, a, b):
    return torch.maximum(A, B)


def _min(A, B, a, b):
    return torch.minimum(A, B)


def _minus(A, B, a, b):
    return A - B


def _multiply(A, B, a, b):
    return torch.where((A < 0) & (B < 0), A, A * B)


def _out(A, B, a, b):
    return A * (1 - b)


def _over(A, B, a, b):
    return A + B * (1 - a)


def _overlay(A, B, a, b):
    return torch.where(2 * B < 1, 2 * A * B, 1 - 2 * (1 - A) * (1 - B))


def _plus(A, B, a, b):
    return A + B


def _screen(A, B, a, b):
    inside = (A > 0) & (A < 1) & (B > 0) & (B < 1)
    return torch.where(inside, A + B - A * B, torch.maximum(A, B))


def _soft_light(A, B, a, b):
    # Adobe (W3C compositing spec): A <= 0.5 darkens B, A > 0.5 lightens it; A = 0.5 leaves B unchanged.
    d = torch.where(B <= 0.25, ((16 * B - 12) * B + 4) * B, torch.sqrt(B.clamp(min=0)))
    return torch.where(A <= 0.5, B - (1 - 2 * A) * B * (1 - B), B + (2 * A - 1) * (d - B))


def _stencil(A, B, a, b):
    return B * (1 - a)


def _under(A, B, a, b):
    return A * (1 - b) + B


def _xor(A, B, a, b):
    return A * (1 - b) + B * (1 - a)


OPERATIONS = {
    "atop": _atop,
    "average": _average,
    "color-burn": _color_burn,
    "color-dodge": _color_dodge,
    "conjoint-over": _conjoint_over,
    "copy": _copy,
    "difference": _difference,
    "disjoint-over": _disjoint_over,
    "divide": _divide,
    "exclusion": _exclusion,
    "from": _from,
    "geometric": _geometric,
    "hard-light": _hard_light,
    "hypot": _hypot,
    "in": _in,
    "mask": _mask,
    "max": _max,
    "min": _min,
    "minus": _minus,
    "multiply": _multiply,
    "out": _out,
    "over": _over,
    "overlay": _overlay,
    "plus": _plus,
    "screen": _screen,
    "soft-light": _soft_light,
    "stencil": _stencil,
    "under": _under,
    "xor": _xor,
}

ALPHA_STRAIGHT = "straight (premultiply here)"
ALPHA_PREMULT = "premultiplied"
ALPHA_MODES = [ALPHA_STRAIGHT, ALPHA_PREMULT]


def merge(A, a, B, b, operation, mix=1.0, mask=None, premultiplied=False):
    """Core merge on (N,H,W,3) colour and (N,H,W,1) alpha tensors of equal size.
    Returns premultiplied colour and alpha."""
    if not premultiplied:
        A, B = A * a, B * b
    op = OPERATIONS[operation]
    rgb = op(A, B, a, b)
    alpha = op(a, b, a, b)
    amount = mix if mask is None else mask * mix
    if not (mask is None and mix >= 1.0):
        rgb = B + (rgb - B) * amount
        alpha = b + (alpha - b) * amount
    return rgb, alpha


class MergeImages:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "front": ("IMAGE", {"tooltip": "Front (A). Placed centred on the back if its size differs."}),
                "back": ("IMAGE", {"tooltip": "Back (B). Sets the output size and frame count (a single-frame back is held for the length of the front)."}),
                "operation": (list(OPERATIONS), {"default": "over"}),
                "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "Blend from the back (0) to the merged result (1)."}),
                "alpha_mode": (ALPHA_MODES, {"default": ALPHA_STRAIGHT,
                                             "tooltip": "straight: colours are multiplied by alpha before merging "
                                                        "(normal ComfyUI images). premultiplied: colours already are."}),
            },
            "optional": {
                "front_matte": ("MASK", {"tooltip": "Matte of the front, 1 = opaque. Default: the front's 4th channel, "
                                                    "else opaque. LoadImage's MASK is inverted (1 = transparent): "
                                                    "add an InvertMask."}),
                "back_matte": ("MASK", {"tooltip": "Matte of the back, 1 = opaque. Default: the back's 4th channel, "
                                                   "else opaque."}),
                "mask": ("MASK", {"tooltip": "Limits the merge: where 0, the output is the back."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    CATEGORY = CATEGORY_MERGE
    DESCRIPTION = "Composite the front (A) onto the back (B) with a merge operation (over, plus, screen, multiply, ...). Output is premultiplied."

    def run(self, front, back, operation, mix, alpha_mode, front_matte=None, back_matte=None, mask=None):
        B_rgb, b = split_alpha(back.float(), back_matte)  # always merge in float32
        height, width = B_rgb.shape[1:3]
        # The back sets the length, except a still back, which is held under a moving front.
        frames = front.shape[0] if B_rgb.shape[0] == 1 else B_rgb.shape[0]
        B_rgb = match_frames(B_rgb, frames)
        A_rgb, a = split_alpha(front.to(B_rgb), front_matte)
        A_rgb = place_on_canvas(match_frames(A_rgb, frames), height, width)
        a = place_on_canvas(match_frames(a, frames), height, width)
        if mask is not None:
            m = mask if mask.dim() == 3 else mask.unsqueeze(0)
            m = place_on_canvas(match_frames(m.unsqueeze(-1).to(B_rgb), frames), height, width)
        else:
            m = None
        rgb, alpha = merge(A_rgb, a, B_rgb, match_frames(b, frames), operation,
                           mix, m, premultiplied=alpha_mode == ALPHA_PREMULT)
        return rgb.contiguous(), alpha[..., 0].contiguous()


NODE_CLASS_MAPPINGS = {"FlomfyCompMerge": MergeImages}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompMerge": "FlomfyComp Merge"}
