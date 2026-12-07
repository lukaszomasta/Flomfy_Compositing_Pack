"""FlomfyComp Blur: box, triangle, quadratic or gaussian blur.

`size` is the reach of the blur in pixels, the same for every filter:
  box        flat, out to `size` pixels each side
  triangle   tent, falling to 0 at `size` pixels
  quadratic  quadratic B-spline (smooth bell), falling to 0 at `size` pixels
  gaussian   sigma = size / 2 (the visible edge is about `size` wide, as FlomfyComp Roto's feather), cut at 3 sigma

repeat_edge: outside the frame the border pixels repeat, so the edges do not darken and alpha does not
fall off. Off: outside the frame is black with alpha 0 (Nuke's default).

Colour is blurred premultiplied and divided back by the blurred alpha, so transparent pixels do not bleed
dark into the edges. The convolution runs through an FFT per frame, so large sizes cost the same as small.
"""

import math

import torch

from ._common import ALPHA_INPUT, CATEGORY_ROOT, image_and_alpha, outputs

CATEGORY_FILTER = f"{CATEGORY_ROOT}/filter"
FILTERS = ["gaussian", "box", "triangle", "quadratic"]
SUBSAMPLES = 8  # the kernel is averaged over this many points per pixel, so small and fractional sizes stay smooth


def kernel_1d(name, size):
    """Normalised 1-D kernel (odd length) for `size` pixels."""
    size = float(size)
    reach = 1.5 * size if name == "gaussian" else size
    r = int(math.ceil(reach - 0.5)) if reach > 0.5 else 0
    x = (torch.arange(-r * SUBSAMPLES, (r + 1) * SUBSAMPLES, dtype=torch.float64) + 0.5) / SUBSAMPLES - 0.5
    u = x.abs() / size
    if name == "box":
        k = (u <= 1).double()
    elif name == "triangle":
        k = (1 - u).clamp(min=0)
    elif name == "quadratic":
        v = u * 1.5  # B-spline support 1.5 -> size
        k = torch.where(v < 0.5, 0.75 - v * v, torch.where(v < 1.5, 0.5 * (v - 1.5) ** 2, torch.zeros_like(v)))
    else:
        sigma = size / 2
        k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k.reshape(2 * r + 1, SUBSAMPLES).mean(dim=1)
    if k.sum() <= 0:  # tiny box: just the centre
        k = torch.zeros(2 * r + 1, dtype=torch.float64)
        k[r] = 1
    return (k / k.sum()).float()


def convolve_axis(t, k, dim, repeat_edge):
    """Convolve t along `dim` with kernel k (odd length), via FFT. Padding: repeat edge or zeros."""
    r = (len(k) - 1) // 2
    if r == 0:
        return t
    n = t.shape[dim]
    if repeat_edge:
        idx = torch.arange(-r, n + r, device=t.device).clamp(0, n - 1)
        padded = t.index_select(dim, idx)
    else:
        shape = list(t.shape)
        shape[dim] = r
        z = torch.zeros(shape, dtype=t.dtype, device=t.device)
        padded = torch.cat([z, t, z], dim=dim)
    length = padded.shape[dim] + len(k) - 1
    nfft = 1 << (length - 1).bit_length()
    spec = torch.fft.rfft(padded, n=nfft, dim=dim) * torch.fft.rfft(k.to(t.device), n=nfft).reshape(
        [-1 if d == dim % t.dim() else 1 for d in range(t.dim())])
    full = torch.fft.irfft(spec, n=nfft, dim=dim)
    return full.narrow(dim, 2 * r, n)  # 'valid' part lined up with the input


def blur(rgb, a, name, size, repeat_edge):
    if size <= 0:
        return rgb, a
    k = kernel_1d(name, size)
    out_rgb, out_a = [], []
    for f in range(rgb.shape[0]):  # a frame at a time keeps the FFT buffers small
        t = torch.cat([rgb[f] * a[f], a[f]], dim=-1)  # (H, W, 4) premultiplied
        t = convolve_axis(convolve_axis(t, k, 0, repeat_edge), k, 1, repeat_edge)
        fa = t[..., 3:]
        out_rgb.append(torch.where(fa > 1e-6, t[..., :3] / fa.clamp(min=1e-6), torch.zeros_like(t[..., :3])))
        out_a.append(fa.clamp(0, 1) if (a[f] >= 0).all() and (a[f] <= 1).all() else fa)
    return torch.stack(out_rgb), torch.stack(out_a)


class Blur:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "filter": (FILTERS, {"default": "gaussian"}),
                "size": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 2000.0, "step": 0.5,
                                   "tooltip": "Reach of the blur in pixels (gaussian: sigma = size / 2)."}),
                "repeat_edge": ("BOOLEAN", {"default": True,
                                            "tooltip": "Repeat the border pixels outside the frame, so the edges do not darken."}),
            },
            "optional": {"alpha": ALPHA_INPUT},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    CATEGORY = CATEGORY_FILTER
    DESCRIPTION = "Box, triangle, quadratic or gaussian blur; repeat_edge keeps the borders from darkening."

    def run(self, image, filter, size, repeat_edge, alpha=None):
        rgb, a = image_and_alpha(image, alpha)
        return outputs(*blur(rgb, a, filter, size, repeat_edge))


NODE_CLASS_MAPPINGS = {"FlomfyCompBlur": Blur}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompBlur": "FlomfyComp Blur"}
