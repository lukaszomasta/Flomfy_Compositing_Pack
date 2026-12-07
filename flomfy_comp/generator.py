"""FlomfyComp Generator: makes an image from nothing (no inputs).

  solid colour   one colour, set in the node's colour panel (wheel, H S V, R G B floats, hex)
  checkerboard   white (1.0) and grey (0.5) squares; `density` = squares across the width, top-left white
  voronoi        cells with random colours; `density` = cells across the width, `variation` picks the layout

The output is one frame, fully opaque (alpha 1). Values are not colour managed: the colour you set is
the value written (hex #ff8000 -> 1.0, 0.502, 0.0).
"""

import json
import math

import torch

from ._common import CATEGORY_ROOT

CATEGORY_GENERATE = f"{CATEGORY_ROOT}/generate"
PATTERNS = ["solid colour", "checkerboard", "voronoi"]
DEFAULT_COLOUR = [0.5, 0.5, 0.5]


def parse_colour(text):
    """[r, g, b] floats from the colour widget: a JSON list, or a hex string (#rrggbb / #rgb)."""
    text = (text or "").strip()
    if not text:
        return list(DEFAULT_COLOUR)
    if text.startswith("#") or (len(text) in (3, 6) and all(c in "0123456789abcdefABCDEF" for c in text)):
        h = text.lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) != 6:
            raise ValueError(f"colour: bad hex value {text!r}")
        return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"colour: expected [r, g, b] or a hex value, got {text!r}") from e
    if isinstance(value, dict):
        value = [value.get(k, 0) for k in ("r", "g", "b")]
    if not (isinstance(value, list) and len(value) == 3):
        raise ValueError(f"colour: expected three values, got {text!r}")
    return [float(v) for v in value]


def _pixel_centres(width, height):
    x = torch.arange(width, dtype=torch.float32) + 0.5
    y = torch.arange(height, dtype=torch.float32) + 0.5
    return torch.meshgrid(y, x, indexing="ij")  # (H, W) each


def solid(width, height, rgb):
    return torch.tensor(rgb, dtype=torch.float32).expand(height, width, 3).clone()


def checkerboard(width, height, density):
    size = width / max(density, 1e-6)  # square side in pixels
    yy, xx = _pixel_centres(width, height)
    odd = (torch.floor(xx / size) + torch.floor(yy / size)).remainder(2)
    v = 1.0 - 0.5 * odd  # top-left square white
    return v.unsqueeze(-1).expand(height, width, 3).clone()


def voronoi(width, height, density, seed):
    """Jittered-grid voronoi: one random point and colour per grid cell, each pixel takes the colour of the
    nearest point (the 3x3 neighbouring cells are enough for a jittered grid)."""
    size = width / max(density, 1e-6)
    gx, gy = math.ceil(width / size) + 1, math.ceil(height / size) + 1
    gen = torch.Generator().manual_seed(int(seed))
    points = torch.rand(gy, gx, 2, generator=gen)  # (jitter x, jitter y) inside each cell
    colours = torch.rand(gy, gx, 3, generator=gen)
    yy, xx = _pixel_centres(width, height)
    cx, cy = torch.floor(xx / size).long(), torch.floor(yy / size).long()
    best = torch.full((height, width), float("inf"))
    index = torch.zeros((height, width), dtype=torch.long)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx, ny = cx + dx, cy + dy
            inside = (nx >= 0) & (nx < gx) & (ny >= 0) & (ny < gy)
            nx, ny = nx.clamp(0, gx - 1), ny.clamp(0, gy - 1)
            p = points[ny, nx]
            px, py = (nx + p[..., 0]) * size, (ny + p[..., 1]) * size
            d = (px - xx) ** 2 + (py - yy) ** 2
            d = torch.where(inside, d, torch.full_like(d, float("inf")))
            closer = d < best
            best = torch.where(closer, d, best)
            index = torch.where(closer, ny * gx + nx, index)
    return colours.reshape(-1, 3)[index]


def generate(pattern, width, height, density, seed, colour):
    if pattern == "checkerboard":
        img = checkerboard(width, height, density)
    elif pattern == "voronoi":
        img = voronoi(width, height, density, seed)
    else:
        img = solid(width, height, parse_colour(colour))
    return img.unsqueeze(0).contiguous(), torch.ones((1, height, width), dtype=torch.float32)


class Generator:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pattern": (PATTERNS, {"default": "solid colour"}),
                "width": ("INT", {"default": 1920, "min": 1, "max": 16384, "step": 1}),
                "height": ("INT", {"default": 1088, "min": 1, "max": 16384, "step": 1}),
                "density": ("FLOAT", {"default": 16.0, "min": 0.1, "max": 1000.0, "step": 0.5,
                                      "tooltip": "checkerboard: squares across the width. voronoi: cells across the width."}),
                "variation": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF,
                                 "tooltip": "voronoi: picks the cell layout and colours."}),
                "colour": ("STRING", {"default": json.dumps(DEFAULT_COLOUR),
                                      "tooltip": "solid colour: [r, g, b] floats or a hex value; set it in the colour panel."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    CATEGORY = CATEGORY_GENERATE
    DESCRIPTION = "Solid colour, white/grey checkerboard or random-colour voronoi, at any resolution."

    def run(self, pattern, width, height, density, variation, colour):
        return generate(pattern, width, height, density, variation, colour)


NODE_CLASS_MAPPINGS = {"FlomfyCompGenerator": Generator}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompGenerator": "FlomfyComp Generator"}
