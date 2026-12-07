"""FlomfyComp Highlight Compress: bring very bright values down smoothly, above a threshold.

Below `threshold` nothing changes. Above it a curve takes over that starts with slope 1 (no kink at the
threshold) and bends the values down. With d = x - threshold and k = ceiling - threshold:

  rational     t + d / (1 + d / k)              reaches the ceiling only at infinity (Reinhard-like)
  exponential  t + k * (1 - exp(-d / k))        reaches the ceiling sooner: a firmer shoulder
  log          t + k * ln(1 + d / k)            no ceiling: the brightest values stay apart, just closer
                                                (passes the ceiling where x = t + 1.72 k)

`channels` sets what the curve is applied to:
  max (keep hue)  the largest of R, G, B is compressed and all three are scaled by the same factor:
                  colour ratios stay, so a hot red stays red
  per channel     R, G and B are compressed on their own: bright colours drift towards white, like film
  luminance       Rec.709 luma is compressed and R, G, B scaled with it: one channel can stay above the ceiling

Float in, float out. Values below the threshold (and negatives) pass through. Alpha is not touched.
"""

import math

import torch

from ._common import ALPHA_INPUT, CATEGORY_COLOUR, image_and_alpha, outputs

CURVES = ["rational", "exponential", "log"]
CHANNELS = ["max (keep hue)", "per channel", "luminance"]
HIST_BINS = 96
HIST_LO = -6.0          # stops (log2), the left edge of the panel's graph
HIST_SAMPLES = 400_000


def compress(x, threshold, ceiling, curve):
    """The highlight curve on a tensor."""
    k = max(float(ceiling) - float(threshold), 1e-6)
    d = (x - threshold).clamp(min=0)
    if curve == "exponential":
        y = threshold + k * (1 - torch.exp(-d / k))
    elif curve == "log":
        y = threshold + k * torch.log1p(d / k)
    else:
        y = threshold + d / (1 + d / k)
    return torch.where(x > threshold, y, x)


def measure(rgb, channels):
    if channels == "luminance":
        return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    return rgb.max(dim=-1).values


def highlight_compress(rgb, threshold, ceiling, curve, channels):
    if channels == "per channel":
        return compress(rgb, threshold, ceiling, curve)
    m = measure(rgb, channels)
    scale = torch.where(m > threshold, compress(m, threshold, ceiling, curve) / m.clamp(min=1e-12), torch.ones_like(m))
    return rgb * scale.unsqueeze(-1)


def stops_histogram(before, after, channels):
    """Histograms (in stops, log2) of the measured value before and after, for the panel's graph.
    The counts are sent as log(1 + n), so the few pixels in the highlights still show."""
    n, h, w, _ = before.shape
    frames = torch.linspace(0, n - 1, min(n, 8)).round().long().unique()
    stride = max(1, int((len(frames) * h * w / HIST_SAMPLES) ** 0.5))
    pick = lambda t: t[frames, ::stride, ::stride].reshape(-1, 3).float().cpu()  # noqa: E731
    b, a = pick(before), pick(after)
    mb = b.max(dim=-1).values if channels != "luminance" else measure(b, channels)
    ma = a.max(dim=-1).values if channels != "luminance" else measure(a, channels)
    peak = float(mb.max()) if mb.numel() else 0.0
    hi = min(16.0, max(2.0, math.ceil(math.log2(max(peak, 1e-6)) + 0.5)))
    out = {"lo": HIST_LO, "hi": hi, "peak_in": round(peak, 4), "peak_out": round(float(ma.max()) if ma.numel() else 0.0, 4)}
    for key, v in (("in", mb), ("out", ma)):
        stops = torch.log2(v[v > 0].clamp(min=2 ** HIST_LO))
        counts = torch.log1p(torch.histc(stops, bins=HIST_BINS, min=HIST_LO, max=hi))
        top = counts.max().item() or 1.0
        out[key] = [round(c / top, 4) for c in counts.tolist()]
    return out


class HighlightCompress:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "threshold": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1000.0, "step": 0.01,
                                        "tooltip": "Values above this are compressed; below it nothing changes."}),
                "ceiling": ("FLOAT", {"default": 2.0, "min": 0.01, "max": 1000.0, "step": 0.01,
                                      "tooltip": "Where the highlights end up. rational / exponential never go above it; "
                                                 "log passes it slowly. Must be above the threshold."}),
                "curve": (CURVES, {"default": "rational",
                                   "tooltip": "rational: soft shoulder up to the ceiling. exponential: firmer shoulder. "
                                              "log: no limit, keeps detail between very bright values."}),
                "channels": (CHANNELS, {"default": "max (keep hue)",
                                        "tooltip": "max (keep hue): colour ratios stay. per channel: hot colours go towards "
                                                   "white. luminance: by brightness, one channel may stay above the ceiling."}),
            },
            "optional": {"alpha": ALPHA_INPUT},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    CATEGORY = CATEGORY_COLOUR
    DESCRIPTION = "Compresses highlights above a threshold towards a ceiling (soft clip), with a histogram in stops."

    def run(self, image, threshold, ceiling, curve, channels, alpha=None):
        if ceiling <= threshold:
            raise ValueError(f"ceiling ({ceiling}) must be above the threshold ({threshold}).")
        rgb, a = image_and_alpha(image, alpha)
        out = highlight_compress(rgb, threshold, ceiling, curve, channels)
        hist = stops_histogram(rgb, out, channels)
        return {"ui": {"flomfy_stops": [hist]}, "result": outputs(out, a)}


NODE_CLASS_MAPPINGS = {"FlomfyCompHighlightCompress": HighlightCompress}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompHighlightCompress": "FlomfyComp Highlight Compress"}
