"""FlomfyComp Roto: animated bezier shapes rendered to a matte, like Nuke's old Bezier node, with several
shapes per node. The shapes are drawn on the input plate in the node's own editor (web/roto_editor.js).

Settings (one JSON string, written by the editor):
  {"shapes": [{"name", "visible", "invert", "opacity", "feather", "mode",
               "keys": {"<frame>": [[x, y, in_x, in_y, out_x, out_y], ...]}}]}
Points are image pixels (origin top-left, y down); in/out are tangent handles relative to their point.
Every key of a shape has the same number of points. Between keys each point moves linearly; before
the first key and after the last the shape holds. Shapes are filled with the nonzero winding rule and
combine in list order (mode: over, subtract, intersect, max). Feather is a (near-)gaussian edge,
centred on the outline, about `feather` pixels wide.

Outputs: the image unchanged, and alpha = the roto matte combined with any incoming alpha (`combine`).
"""

import hashlib
import json

import numpy as np
import torch

from ._common import ALPHA_INPUT, CATEGORY_ROOT, image_and_alpha, outputs
from .preview import save_preview

CATEGORY_ROTO = f"{CATEGORY_ROOT}/roto"
MODES = ("over", "subtract", "intersect", "max")
COMBINE = ["replace", "multiply", "over", "subtract"]
SUBROWS = 4  # vertical samples per pixel (horizontal coverage is exact)


def shape_points(shape, frame):
    """The shape's points at `frame`: linear between keys, held before the first and after the last."""
    keys = sorted((int(k), v) for k, v in shape.get("keys", {}).items())
    if not keys:
        return []
    if frame <= keys[0][0]:
        return keys[0][1]
    if frame >= keys[-1][0]:
        return keys[-1][1]
    for (f0, p0), (f1, p1) in zip(keys, keys[1:]):
        if f0 <= frame <= f1:
            t = (frame - f0) / (f1 - f0)
            return [[a + (b - a) * t for a, b in zip(q0, q1)] for q0, q1 in zip(p0, p1)]
    return keys[-1][1]


def bezier_polygon(points):
    """Closed bezier through the points -> polygon (list of (x, y)), sampled by segment length."""
    poly = []
    n = len(points)
    for i in range(n):
        x0, y0, _, _, ox, oy = points[i]
        x3, y3, ix, iy, _, _ = points[(i + 1) % n]
        p0, p1 = np.array([x0, y0]), np.array([x0 + ox, y0 + oy])
        p2, p3 = np.array([x3 + ix, y3 + iy]), np.array([x3, y3])
        length = np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1) + np.linalg.norm(p3 - p2)
        steps = int(np.clip(length / 2, 1, 400)) if (ox or oy or ix or iy) else 1
        t = np.arange(steps)[:, None] / steps
        pts = ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3
        poly.extend(map(tuple, pts))
    return poly


def _box_blur(t, radius, dim):
    """Running box blur (zero outside) of `radius` pixels along `dim`, via a cumulative sum."""
    n = t.shape[dim]
    c = torch.cumsum(t, dim=dim)
    c = torch.cat([torch.zeros_like(c.narrow(dim, 0, 1)), c], dim=dim)  # c[i] = sum of t[:i]
    idx = torch.arange(n)
    hi = (idx + radius + 1).clamp(max=n)
    lo = (idx - radius).clamp(min=0)
    return (c.index_select(dim, hi) - c.index_select(dim, lo)) / (2 * radius + 1)


def gaussian_blur(m, sigma):
    """Blur a (H, W) tensor: three box blurs, a close approximation of a gaussian of `sigma` pixels."""
    radius = max(1, int(round(((12 * sigma * sigma / 3 + 1) ** 0.5 - 1) / 2)))
    for _ in range(3):
        m = _box_blur(_box_blur(m, radius, 0), radius, 1)
    return m


def coverage(poly, x0, y0, bw, bh, ss):
    """Anti-aliased coverage (bh, bw) of a polygon over the pixels from (x0, y0), nonzero winding rule.
    Rows are sampled `ss` times per pixel; across a row the coverage is exact (the area each crossing
    leaves in its pixel), so vertices are never rounded."""
    px = np.array([p[0] for p in poly], dtype=np.float64)
    py = np.array([p[1] for p in poly], dtype=np.float64)
    xa, ya, xb, yb = px, py, np.roll(px, -1), np.roll(py, -1)
    keep = ya != yb
    xa, ya, xb, yb = xa[keep], ya[keep], xb[keep], yb[keep]
    rows_total = bh * ss
    lo, hi = np.minimum(ya, yb), np.maximum(ya, yb)
    # sub-row j samples y0 + (j + 0.5) / ss; an edge crosses the sub-rows with lo <= y < hi
    r0 = np.clip(np.ceil((lo - y0) * ss - 0.5), 0, rows_total).astype(np.int64)
    r1 = np.clip(np.ceil((hi - y0) * ss - 0.5), 0, rows_total).astype(np.int64)
    counts = r1 - r0
    edge = np.repeat(np.arange(len(r0)), counts)
    rows = r0[edge] + (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts))
    yc = y0 + (rows + 0.5) / ss
    x = xa[edge] + (yc - ya[edge]) * (xb[edge] - xa[edge]) / (yb[edge] - ya[edge])
    x = np.clip(x - x0, 0, bw)
    col = np.floor(x).astype(np.int64)
    frac = (x - col).astype(np.float32)
    sign = np.where(yb[edge] > ya[edge], 1.0, -1.0).astype(np.float32)
    # each crossing starts (or ends) the inside at its exact position: split it over its pixel and the next
    acc = np.zeros((rows_total, bw + 2), dtype=np.float32)
    np.add.at(acc, (rows, col), sign * (1 - frac))
    np.add.at(acc, (rows, col + 1), sign * frac)
    wind = np.minimum(np.abs(np.cumsum(acc, axis=1)[:, :bw]), 1.0)
    return wind.reshape(bh, ss, bw).mean(axis=1)


def rasterize(poly, height, width, feather=0.0):
    """Anti-aliased coverage (H, W) of a polygon in pixel coordinates, with an optional feather.
    Only the polygon's bounding box (plus the feather) is rendered."""
    out = torch.zeros(height, width)
    if len(poly) < 3:
        return out
    sigma = max(0.0, float(feather)) / 2.0  # the visible edge is about two sigmas wide
    pad = int(sigma * 3) + 2
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    x0, y0 = max(0, int(np.floor(min(xs))) - pad), max(0, int(np.floor(min(ys))) - pad)
    x1, y1 = min(width, int(np.ceil(max(xs))) + pad), min(height, int(np.ceil(max(ys))) + pad)
    if x1 <= x0 or y1 <= y0:
        return out
    bw, bh = x1 - x0, y1 - y0
    cov = torch.from_numpy(coverage(poly, x0, y0, bw, bh, SUBROWS))
    if sigma > 0:
        cov = gaussian_blur(cov, sigma)
    out[y0:y1, x0:x1] = cov
    return out


def render_frame(shapes, frame, height, width, cache):
    """The combined matte of all visible shapes at `frame`. `cache` reuses identical shape rasters
    (a shape without animation is rendered once for all frames)."""
    matte = torch.zeros(height, width)
    for shape in shapes:
        if not shape.get("visible", True):
            continue
        points = shape_points(shape, frame)
        if len(points) < 3:
            continue
        feather = float(shape.get("feather", 0))
        key = (json.dumps(points), feather)
        m = cache.get(key)
        if m is None:
            m = cache[key] = rasterize(bezier_polygon(points), height, width, feather)
        if shape.get("invert", False):
            m = 1 - m
        m = m * float(shape.get("opacity", 1.0))
        mode = shape.get("mode", "over")
        if mode == "subtract":
            matte = matte * (1 - m)
        elif mode == "intersect":
            matte = matte * m
        elif mode == "max":
            matte = torch.maximum(matte, m)
        else:
            matte = matte + m * (1 - matte)
    return matte


def combine_alpha(alpha, matte, how):
    if how == "multiply":
        return alpha * matte
    if how == "over":
        return matte + alpha * (1 - matte)
    if how == "subtract":
        return alpha * (1 - matte)
    return matte


def parse_shapes(settings):
    try:
        data = json.loads(settings) if settings and settings.strip() else {}
    except json.JSONDecodeError as e:
        raise ValueError(f"roto settings are not valid JSON: {e}") from e
    shapes = data.get("shapes", [])
    for s in shapes:
        if s.get("mode", "over") not in MODES:
            raise ValueError(f"unknown roto shape mode {s.get('mode')!r}")
    return shapes


def plate_fingerprint(rgb):
    """Cheap content hash of the input, to tell whether the plate frames need writing again."""
    n, h, w, _ = rgb.shape
    sample = rgb[:, :: max(1, h // 32), :: max(1, w // 32)]
    return hashlib.sha1(sample.contiguous().cpu().numpy().tobytes() + str(tuple(rgb.shape)).encode()).hexdigest()


# node id -> (plate fingerprint, ui payload): a settings edit re-runs the node with the same plate,
# so the editor's frames are written only when the plate itself changes. File names only, no images.
_plates = {}


class Roto:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The plate: shapes are drawn on it and the matte has its size."}),
                "settings": ("STRING", {"default": json.dumps({"shapes": []}), "tooltip": "Edited by the roto editor."}),
                "combine": (COMBINE, {"default": "replace",
                                      "tooltip": "How the roto matte meets an incoming alpha: replace it, multiply, over (union) or subtract."}),
            },
            "optional": {
                "alpha": ALPHA_INPUT,
                # set only by live updates (web/comp_shared.js); the editor removes the socket from the node
                "live_frame": ("FLOMFY_LIVE_FRAME", {"tooltip": "Internal: the frame a live update renders."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    # An output node, so it runs (and the editor gets its plate) even with nothing connected after it yet.
    # Unchanged, it comes from cache.
    OUTPUT_NODE = True
    CATEGORY = CATEGORY_ROTO
    DESCRIPTION = "Animated bezier shapes drawn on the plate in the node's editor, rendered to the alpha."

    def run(self, image, settings, combine, alpha=None, unique_id=None, live_frame=None):
        shapes = parse_shapes(settings)
        rgb, a = image_and_alpha(image, alpha)
        if live_frame is not None:
            # live update: one frame, the plate the editor shows stays as it is
            f = int(live_frame)
            if rgb.shape[0] > 1:
                rgb, a = rgb[min(f, rgb.shape[0] - 1)].unsqueeze(0), a[min(f, a.shape[0] - 1)].unsqueeze(0)
            matte = render_frame(shapes, f, rgb.shape[1], rgb.shape[2], {}).to(a).unsqueeze(0)
            out_a = combine_alpha(a[..., 0], matte, combine).unsqueeze(-1)
            known = _plates.get(unique_id)
            return {"ui": known[1] if known else {}, "result": outputs(rgb, out_a)}
        n, h, w, _ = rgb.shape
        cache = {}
        matte = torch.stack([render_frame(shapes, f, h, w, cache) for f in range(n)]).to(a)
        out_a = combine_alpha(a[..., 0], matte, combine).unsqueeze(-1)
        fp = plate_fingerprint(rgb)
        known = _plates.get(unique_id)
        if known and known[0] == fp:
            ui = known[1]
        else:
            ui = save_preview(rgb)
            _plates[unique_id] = (fp, ui)
        return {"ui": ui, "result": outputs(rgb, out_a)}


NODE_CLASS_MAPPINGS = {"FlomfyCompRoto": Roto}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompRoto": "FlomfyComp Roto"}
