"""Resampling filters shared by FlomfyComp Resize/Crop and FlomfyComp 2D Transform (named as in Nuke):

  bicubic   Keys / Catmull-Rom cubic (B=0, C=0.5): sharp, a little overshoot. The default.
  simon     cubic B=0, C=0.75: sharper than bicubic, more overshoot.
  lanczos4  Lanczos, 4 pixels wide (2 lobes each side): sharpest, can ring on hard edges.

All three reach 2 pixels each side. They can overshoot (values below 0 / above 1 near edges): nothing is
clipped, only alpha is kept from going negative.
"""

import math

import torch

KERNELS = ("bicubic", "simon", "lanczos4")
RADIUS = 2


def _cubic(x, b, c):
    x = x.abs()
    x2, x3 = x * x, x * x * x
    near = ((12 - 9 * b - 6 * c) * x3 + (-18 + 12 * b + 6 * c) * x2 + (6 - 2 * b)) / 6
    far = ((-b - 6 * c) * x3 + (6 * b + 30 * c) * x2 + (-12 * b - 48 * c) * x + (8 * b + 24 * c)) / 6
    return torch.where(x < 1, near, torch.where(x < 2, far, torch.zeros_like(x)))


def _lanczos(x, a=2):
    px = math.pi * x
    safe = torch.where(x == 0, torch.ones_like(x), px)
    v = a * torch.sin(safe) * torch.sin(safe / a) / (safe * safe)
    whole = (x - torch.round(x)).abs() < 1e-9  # sin(pi * n) is not exactly 0 in floats: snap whole offsets
    v = torch.where(whole, torch.zeros_like(x), v)
    return torch.where(x == 0, torch.ones_like(x), torch.where(x.abs() < a, v, torch.zeros_like(x)))


def kernel(name, x):
    if name == "simon":
        return _cubic(x, 0.0, 0.75)
    if name == "lanczos4":
        return _lanczos(x, 2)
    return _cubic(x, 0.0, 0.5)


def resample_axis(t, out_len, dim, name):
    """Resize tensor `t` along `dim` to `out_len` samples with the kernel `name`. When shrinking the kernel
    is stretched by the ratio (antialiasing). Edges repeat the border pixel."""
    n = t.shape[dim]
    if n == out_len:
        return t
    ratio = n / out_len
    stretch = max(ratio, 1.0)
    support = RADIUS * stretch
    taps = int(math.ceil(2 * support)) + 1
    centre = (torch.arange(out_len, dtype=torch.float64) + 0.5) * ratio - 0.5
    first = torch.floor(centre - support).long() + 1
    idx = first[:, None] + torch.arange(taps)[None, :]                       # (out, taps)
    w = kernel(name, (idx.double() - centre[:, None]) / stretch)
    w = (w / w.sum(dim=1, keepdim=True)).to(t.dtype).to(t.device)
    idx = idx.clamp(0, n - 1).to(t.device)
    out = None
    for j in range(taps):
        shape = [1] * t.dim()
        shape[dim] = out_len
        part = t.index_select(dim, idx[:, j]) * w[:, j].reshape(shape)
        out = part if out is None else out + part
    return out


def sample_2d(t, sx, sy, name):
    """Sample t (N, C, H, W) at source pixel positions sx, sy (H', W' each, pixel centres at integers)
    with a separable 4x4 kernel. Outside the image is 0. Returns (N, H', W', C)."""
    n, c, h, w = t.shape
    flat = t.movedim(1, -1).reshape(n, h * w, c)  # pixel rows: one gather picks all channels
    taps = 2 * RADIUS

    def axis_weights(s, size):
        base = torch.floor(s)
        frac = (s - base).float()
        start = base.long() - RADIUS + 1
        ws = [kernel(name, frac - (k - RADIUS + 1)) for k in range(taps)]
        total = sum(ws)
        idx, out = [], []
        for k in range(taps):
            p = start + k
            inside = (p >= 0) & (p < size)
            out.append(ws[k] / total * inside)
            idx.append(p.clamp(0, size - 1))
        return idx, out

    xi, wx = axis_weights(sx, w)
    yi, wy = axis_weights(sy, h)
    out = torch.zeros(n, sx.numel(), c, dtype=t.dtype, device=t.device)
    for j in range(taps):
        row = yi[j] * w
        for i in range(taps):
            weight = (wx[i] * wy[j]).reshape(1, -1, 1).to(t.dtype)
            out += flat.index_select(1, (row + xi[i]).reshape(-1)) * weight
    return out.reshape(n, *sx.shape, c)
