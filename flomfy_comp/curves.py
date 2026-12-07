"""FlomfyComp Curves: After Effects style Curves for the RGB master and R, G, B, A separately.

Settings live in one JSON string of control points per channel, edited by the Curves panel in
web/grade_widgets.js. The curve through the points is a monotone cubic (no overshoot); the panel draws
the same curve. Per-channel curves apply first, then the RGB master. Between the canvas edge and the
first / last point the curve is flat. Values outside 0..1 continue along the end slope when the end
point sits on the edge (so float images keep their range), and stay flat otherwise.
"""

import json

import numpy as np
import torch

from ._common import ALPHA_INPUT, CATEGORY_COLOUR, histogram, image_and_alpha, load_settings, outputs

CHANNELS = ("rgb", "r", "g", "b", "a")
IDENTITY = [[0.0, 0.0], [1.0, 1.0]]
DEFAULTS = {c: [list(p) for p in IDENTITY] for c in CHANNELS}
LUT_SIZE = 4096


def monotone_tangents(xs, ys):
    """Fritsch-Carlson tangents for a monotone cubic through the points (same as the JS panel)."""
    n = len(xs)
    d = [(ys[i + 1] - ys[i]) / max(xs[i + 1] - xs[i], 1e-9) for i in range(n - 1)]
    m = [d[0]] + [(d[i - 1] + d[i]) / 2 for i in range(1, n - 1)] + [d[-1]]
    for i in range(n - 1):
        if d[i] == 0:
            m[i] = m[i + 1] = 0.0
        else:
            a, b = m[i] / d[i], m[i + 1] / d[i]
            s = a * a + b * b
            if s > 9:
                t = 3 / s ** 0.5
                m[i], m[i + 1] = t * a * d[i], t * b * d[i]
    return m


def curve_lut(points):
    """(LUT over 0..1, slope at 0, slope at 1) for sorted control points."""
    pts = sorted((float(x), float(y)) for x, y in points)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    grid = np.linspace(0.0, 1.0, LUT_SIZE)
    if len(pts) == 1:
        return np.full(LUT_SIZE, ys[0]), 0.0, 0.0
    m = monotone_tangents(xs, ys)
    out = np.empty(LUT_SIZE)
    for j, x in enumerate(grid):
        if x <= xs[0]:  # flat between the canvas edge and the first / last point (as in AE / Photoshop)
            out[j] = ys[0]
            continue
        if x >= xs[-1]:
            out[j] = ys[-1]
            continue
        i = int(np.searchsorted(xs, x, side="right")) - 1
        h = xs[i + 1] - xs[i]
        t = (x - xs[i]) / h
        h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
        h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        out[j] = h00 * ys[i] + h10 * h * m[i] + h01 * ys[i + 1] + h11 * h * m[i + 1]
    slope0 = m[0] if xs[0] <= 0 else 0.0  # beyond an end point the curve is flat, as drawn in the panel
    slope1 = m[-1] if xs[-1] >= 1 else 0.0
    return out, slope0, slope1


def apply_curve(x, points):
    if [list(map(float, p)) for p in sorted(points)] == IDENTITY:
        return x
    lut, s0, s1 = curve_lut(points)
    lut = torch.as_tensor(lut, dtype=x.dtype, device=x.device)
    pos = x.clamp(0, 1) * (LUT_SIZE - 1)
    lo = pos.floor().long().clamp(max=LUT_SIZE - 2)
    frac = pos - lo
    y = lut[lo] * (1 - frac) + lut[lo + 1] * frac
    y = torch.where(x < 0, lut[0] + x * s0, y)
    return torch.where(x > 1, lut[-1] + (x - 1) * s1, y)


class Curves:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "settings": ("STRING", {"default": json.dumps(DEFAULTS), "tooltip": "Edited by the Curves panel."}),
            },
            "optional": {"alpha": ALPHA_INPUT},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    CATEGORY = CATEGORY_COLOUR
    DESCRIPTION = "After Effects style Curves: RGB master plus R, G, B and A, with a histogram."

    def run(self, image, settings, alpha=None):
        s = load_settings(settings, DEFAULTS)
        rgb, a = image_and_alpha(image, alpha)
        hist = histogram(rgb, a)
        rgb = torch.stack([apply_curve(rgb[..., i], s[c]) for i, c in enumerate("rgb")], dim=-1)
        rgb = apply_curve(rgb, s["rgb"])
        a = apply_curve(a, s["a"])
        return {"ui": {"flomfy_hist": [hist]}, "result": outputs(rgb, a)}


NODE_CLASS_MAPPINGS = {"FlomfyCompCurves": Curves}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompCurves": "FlomfyComp Curves"}
