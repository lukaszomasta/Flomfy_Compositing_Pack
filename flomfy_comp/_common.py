"""Shared helpers for Flomfy Compositing Pack nodes.

Pack conventions: every node takes `image` (IMAGE) and an optional `alpha` (MASK, 1 = opaque) and
returns both, so the alpha travels down the chain. Math runs in float32 and is not clamped.
"""

import json

import torch

CATEGORY_ROOT = "Flomfy Comp"
CATEGORY_MERGE = f"{CATEGORY_ROOT}/merge"
CATEGORY_COLOUR = f"{CATEGORY_ROOT}/colour"
CATEGORY_TRANSFORM = f"{CATEGORY_ROOT}/transform"
CATEGORY_VIEW = f"{CATEGORY_ROOT}/view"

ALPHA_INPUT = ("MASK", {"tooltip": "Alpha, 1 = opaque. Default: the image's 4th channel, else opaque. "
                                   "LoadImage's MASK is inverted (1 = transparent): add an InvertMask."})


def split_alpha(image, mask):
    """(N,H,W,3) colour and (N,H,W,1) alpha. Alpha comes from the mask input if given,
    else from a 4th channel, else 1 (opaque)."""
    rgb = image[..., :3]
    if rgb.shape[-1] < 3:  # greyscale: repeat to RGB
        rgb = rgb[..., :1].expand(*rgb.shape[:-1], 3)
    if mask is not None:
        alpha = mask if mask.dim() == 3 else mask.unsqueeze(0)
        alpha = alpha.unsqueeze(-1).to(rgb)
        if alpha.shape[1:3] != rgb.shape[1:3]:
            alpha = torch.nn.functional.interpolate(
                alpha.movedim(-1, 1), size=rgb.shape[1:3], mode="bilinear", align_corners=False
            ).movedim(1, -1)
    elif image.shape[-1] == 4:
        alpha = image[..., 3:4]
    else:
        alpha = torch.ones_like(rgb[..., :1])
    return rgb, alpha


def match_frames(t, frames):
    """Fit a batch to `frames`: one frame is repeated, longer batches are cut, shorter ones hold the last frame."""
    n = t.shape[0]
    if n == frames:
        return t
    if n == 1:
        return t.expand(frames, *t.shape[1:])
    if n > frames:
        return t[:frames]
    return torch.cat([t, t[-1:].expand(frames - n, *t.shape[1:])], dim=0)


def place_on_canvas(t, height, width):
    """Centre t (N,h,w,C) on a (N,height,width,C) canvas of zeros, cropping if larger."""
    n, h, w, c = t.shape
    if (h, w) == (height, width):
        return t
    out = torch.zeros((n, height, width, c), dtype=t.dtype, device=t.device)
    # offsets of A inside the canvas (negative = A is cropped)
    oy, ox = (height - h) // 2, (width - w) // 2
    sy, sx = max(0, -oy), max(0, -ox)
    dy, dx = max(0, oy), max(0, ox)
    ch, cw = min(h - sy, height - dy), min(w - sx, width - dx)
    out[:, dy:dy + ch, dx:dx + cw] = t[:, sy:sy + ch, sx:sx + cw]
    return out


def image_and_alpha(image, alpha=None):
    """float32 (N,H,W,3) colour and (N,H,W,1) alpha, the alpha fitted to the image's frame count."""
    rgb, a = split_alpha(image.float(), alpha)
    return rgb, match_frames(a, rgb.shape[0])


def outputs(rgb, alpha):
    """The (image, alpha) pair every pack node returns."""
    return rgb.contiguous(), alpha[..., 0].contiguous()


def load_settings(text, defaults):
    """Parse a node's JSON settings string, filling anything missing from `defaults`."""
    try:
        data = json.loads(text) if text and text.strip() else {}
    except json.JSONDecodeError as e:
        raise ValueError(f"settings are not valid JSON: {e}") from e
    out = json.loads(json.dumps(defaults))
    for key, value in data.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key].update(value)
        elif key in out:
            out[key] = value
    return out


HIST_BINS = 128
HIST_SAMPLES = 400_000  # pixels sampled per histogram (frames and pixels are strided to about this)


def histogram(rgb, alpha):
    """Histograms of R, G, B, A and luma (Rec.709) in 0..1, for the Levels/Curves editors.
    Each list is scaled so its tallest bin, ignoring the end bins (clipped values pile up there), is 1."""
    n, h, w, _ = rgb.shape
    frames = torch.linspace(0, n - 1, min(n, 8)).round().long().unique()
    stride = max(1, int((len(frames) * h * w / HIST_SAMPLES) ** 0.5))
    px = torch.cat([rgb[frames, ::stride, ::stride], alpha[frames, ::stride, ::stride]], dim=-1).reshape(-1, 4)
    luma = px[:, 0] * 0.2126 + px[:, 1] * 0.7152 + px[:, 2] * 0.0722
    out = {}
    for key, values in (("r", px[:, 0]), ("g", px[:, 1]), ("b", px[:, 2]), ("a", px[:, 3]), ("l", luma)):
        counts = torch.histc(values.clamp(0, 1).float().cpu(), bins=HIST_BINS, min=0, max=1)
        peak = counts[1:-1].max().item() or counts.max().item() or 1.0
        out[key] = [round(min(1.0, c / peak), 4) for c in counts.tolist()]
    return out
