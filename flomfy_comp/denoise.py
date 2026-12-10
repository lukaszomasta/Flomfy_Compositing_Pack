"""FlomfyComp Denoise: removes grain and noise (the compositing kind, not the diffusion one).

Two stages, the noise measured from the pictures themselves (no analysis region to set):

1. Temporal. The `frames` frames either side are moved onto each frame (optical flow: a coarse-to-fine
   Lucas-Kanade on the GPU, plain torch, no model to download) and averaged with it where they agree. Agreement is judged against the noise: a neighbour's pixel counts
   while it differs from this frame by about what the noise accounts for, and fades out past that
   (`motion_tolerance` scales how far). Where things move in ways the flow cannot follow, little is
   averaged and the noise stays for stage 2.
2. Spatial. What noise is left is filtered at four scales of detail (about 1, 2, 4 and 8 pixels; an
   a-trous wavelet) in brightness and two colour differences. At each scale the noise is measured per
   brightness band, and detail is kept where it stands above that noise (a Wiener gain), so edges and
   texture survive and flat areas are smoothed. Two passes: the first one's result tells the second
   what is picture (an empirical Wiener filter, as BM3D's second step). `amount` scales the noise this
   stage removes; `chroma` multiplies it for the colour differences.

The noise is always measured on the difference to the nearest frame once moved onto this one, where the
picture cancels and only noise is left, so texture is never taken for noise. That holds with frames at 0
too (nothing averaged, the neighbours only measure). Only a single still is measured on the picture.

shadow_lift: very noisy plates have milky shadows because the camera clipped the noise at black, which
lifts their average. With it on, values near black are lowered by what clipped noise of the measured
strength would have added (1: all of it).

The maths works on whatever values come in (display-referred, log or scene-linear): the noise is measured
against brightness bands of the plate itself. Math in float32, nothing clamped.

Live updates (the viewer scrubbing while a value changes) compute only the shown frame, with its
neighbours: comp_shared.js passes this node the whole input and a live_frame.
"""

import math

import torch
import torch.nn.functional as F

from ._common import ALPHA_INPUT, CATEGORY_ROOT, image_and_alpha, match_frames, outputs

CATEGORY_FILTER = f"{CATEGORY_ROOT}/filter"
OUTPUTS = ["result", "noise"]

FLOW_MAX_SIDE = 2200   # flow is worked out on a copy no larger than this (halved until it fits), then scaled up
FLOW_ITERS = 4         # Lucas-Kanade steps per pyramid level
FLOW_WINDOW = 2.5      # sigma of the window the Lucas-Kanade sums are taken over, in pixels of each level
FLOW_SMOOTH = 1.5      # sigma of the confidence-weighted smoothing of the flow after each step
BANDS = 12             # brightness bands the noise is measured in
SCALES = 4             # wavelet scales: about 1, 2, 4, 8 pixels
MATCH_BOX = 2          # radius of the box the frame-to-frame difference is averaged over (5x5)
# Pure white noise of strength 1 at each wavelet scale (measured), and the 20th percentile of a 3x3 mean
# of its squared finest detail (0.583 of the variance there).
WHITE_SCALE = (0.8906, 0.2008, 0.0856, 0.0415)
QUIET_RATIO = 0.583

# Orthonormal opponent space: brightness and two colour differences. Orthonormal, so white noise keeps
# its strength in every channel and the way back is the transpose.
_OPP = torch.tensor([[1 / math.sqrt(3), 1 / math.sqrt(3), 1 / math.sqrt(3)],
                     [1 / math.sqrt(2), 0.0, -1 / math.sqrt(2)],
                     [1 / math.sqrt(6), -2 / math.sqrt(6), 1 / math.sqrt(6)]])


def _device():
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_opp(t):
    """(..., 3) RGB -> (..., 3) brightness, colour difference 1, colour difference 2."""
    return t @ _OPP.to(t).T


def from_opp(t):
    return t @ _OPP.to(t)


# ---------------------------------------------------------------- noise per brightness band

def band_edges(luma):
    """Brightness bands of equal pixel count: (BANDS+1 edges, the open ends infinite; BANDS centres)."""
    sample = luma.flatten()[:: max(1, luma.numel() // 200_000)].float()
    q = torch.quantile(sample, torch.linspace(0, 1, 2 * BANDS + 1, device=luma.device))
    edges, centres = q[0::2].clone(), q[1::2].clone()
    edges[0], edges[-1] = -float("inf"), float("inf")
    # strictly increasing centres (a flat plate makes equal quantiles)
    centres = torch.cummax(centres + torch.arange(BANDS, device=luma.device) * 1e-7, 0).values
    return edges, centres


def band_profile(values, luma, bands, stat, valid=None):
    """Per brightness band, `stat` ("median" or "mad") of `values` (H, W, C), over the pixels where `valid`
    (H, W, bool) is set. Returns (BANDS, C). Empty bands borrow their neighbour's value."""
    idx = torch.bucketize(luma.flatten(), bands[0][1:-1])  # 0 .. BANDS-1
    v = values.reshape(-1, values.shape[-1])
    if valid is not None:
        keep = valid.flatten()
        idx, v = idx[keep], v[keep]
    step = max(1, v.shape[0] // 400_000)
    idx, v = idx[::step], v[::step]
    out = torch.full((BANDS, v.shape[1]), float("nan"), device=v.device)
    for b in range(BANDS):
        sel = v[idx == b]
        if sel.shape[0] < 64:
            continue
        if stat == "mad":
            out[b] = sel.abs().median(dim=0).values / 0.6745
        elif stat == "low":  # the quietest fifth: flat areas, where only noise is left
            out[b] = torch.quantile(sel, 0.2, dim=0)
        else:
            out[b] = sel.median(dim=0).values
    # fill empty bands from the nearest filled one
    good = ~torch.isnan(out[:, 0])
    if not good.any():
        return torch.zeros_like(out)
    gi = torch.nonzero(good)[:, 0]
    for b in range(BANDS):
        if not good[b]:
            out[b] = out[gi[(gi - b).abs().argmin()]]
    return out


def per_pixel(profile, luma, bands):
    """Interpolate a (BANDS, C) profile at every pixel's brightness -> (H, W, C)."""
    centres = bands[1]
    x = luma.clamp(centres[0], centres[-1]).contiguous()
    hi = torch.searchsorted(centres, x).clamp(1, BANDS - 1)
    lo = hi - 1
    t = ((x - centres[lo]) / (centres[hi] - centres[lo]).clamp(min=1e-9)).unsqueeze(-1)
    return profile[lo] * (1 - t) + profile[hi] * t


# ---------------------------------------------------------------- temporal stage

def _gauss(sigma, device):
    r = max(1, int(math.ceil(2.5 * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _sep_blur(t, k):
    """Separable blur of t (1, C, H, W) with the 1-D kernel k, edges repeated."""
    c, r = t.shape[1], (len(k) - 1) // 2
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def _grad(t):
    gx = F.pad(t[..., :, 2:] - t[..., :, :-2], (1, 1, 0, 0), mode="replicate") * 0.5
    gy = F.pad(t[..., 2:, :] - t[..., :-2, :], (0, 0, 1, 1), mode="replicate") * 0.5
    return gx, gy


def _warp_nchw(img, flow):
    """img (1, C, H, W) sampled at x + flow (1, 2, H, W)."""
    _, _, h, w = img.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=img.device, dtype=img.dtype),
                            torch.arange(w, device=img.device, dtype=img.dtype), indexing="ij")
    grid = torch.stack([(xs + flow[0, 0] + 0.5) / w * 2 - 1, (ys + flow[0, 1] + 0.5) / h * 2 - 1], dim=-1)
    return F.grid_sample(img, grid[None], mode="bilinear", padding_mode="border", align_corners=False)


def lk_flow(a, b):
    """Dense optical flow (H, W, 2) with a(x) ~ b(x + flow), for brightness a, b (H, W): coarse-to-fine
    Lucas-Kanade, each step followed by a smoothing of the flow weighted by how well it is determined."""
    pa, pb = [a[None, None]], [b[None, None]]
    k1 = _gauss(1.0, a.device)
    while min(pa[-1].shape[2:]) > 48:
        pa.append(F.avg_pool2d(_sep_blur(pa[-1], k1), 2))
        pb.append(F.avg_pool2d(_sep_blur(pb[-1], k1), 2))
    flow = torch.zeros(1, 2, *pa[-1].shape[2:], device=a.device)
    kw, ks = _gauss(FLOW_WINDOW, a.device), _gauss(FLOW_SMOOTH, a.device)
    for level in range(len(pa) - 1, -1, -1):
        i0, i1 = pa[level], pb[level]
        if flow.shape[2:] != i0.shape[2:]:
            flow = F.interpolate(flow, size=i0.shape[2:], mode="bilinear", align_corners=False) * 2
        i0x, i0y = _grad(i0)
        for _ in range(FLOW_ITERS):
            i1w = _warp_nchw(i1, flow)
            it = i1w - i0
            gx, gy = _grad(i1w)
            gx, gy = (gx + i0x) / 2, (gy + i0y) / 2
            sums = _sep_blur(torch.cat([gx * gx, gx * gy, gy * gy, gx * it, gy * it], 1), kw)
            a11, a12, a22 = sums[:, 0:1] + 1e-4, sums[:, 1:2], sums[:, 2:3] + 1e-4
            b1, b2 = sums[:, 3:4], sums[:, 4:5]
            det = a11 * a22 - a12 * a12
            step = torch.cat([-(a22 * b1 - a12 * b2) / det, -(a11 * b2 - a12 * b1) / det], 1).clamp(-2, 2)
            flow = flow + step
            conf = (det / (a11 + a22)).clamp(min=0)
            flow = _sep_blur(flow * conf, ks) / _sep_blur(conf, ks).clamp(min=1e-12)
    return flow[0].permute(1, 2, 0)


class _Flow:
    """Optical flow between frames of one clip, at a reduced size, on the GPU when there is one."""

    def __init__(self, frames_rgb, device):
        n, h, w, _ = frames_rgb.shape
        self.scale = 1
        while max(h, w) / self.scale > FLOW_MAX_SIDE:
            self.scale *= 2
        self.frames = frames_rgb
        self.ref = None
        self.h, self.w = h, w
        self.device = device
        self._luma = {}

    def set_ref(self, i):
        """Frame i is the one being denoised: its brightness range (0.1 % .. 99.9 %) maps every frame to
        0..1 for the flows made for it, so a frame and its neighbours are compared on one scale. Taken from
        the frame alone (not the clip), as an OpenFX host only hands over the frames around it."""
        if self.ref == i:
            return
        self.ref = i
        y = self.frames[i, ::4, ::4].to(self.device).mean(dim=-1).flatten().float()
        y = y[:: max(1, y.numel() // 500_000)]
        self.lo, self.hi = torch.quantile(y, 0.001).item(), torch.quantile(y, 0.999).item()
        self._luma = {}

    def luma(self, i):
        """Brightness for the flow: the reference frame's range to 0..1, then a display-like curve (any
        fixed curve keeps frames comparable; this one spreads the shadows of linear plates)."""
        if i not in self._luma:
            y = self.frames[i].to(self.device).mean(dim=-1)
            y = ((y - self.lo) / max(self.hi - self.lo, 1e-6)).clamp(0, 1) ** (1 / 2.2)
            if self.scale > 1:
                y = F.avg_pool2d(y[None, None], self.scale)[0, 0]
            self._luma[i] = y
        return self._luma[i]

    def __call__(self, ref, other):
        """Flow (H, W, 2) in full-size pixels: frame `ref` at x looks like frame `other` at x + flow."""
        f = lk_flow(self.luma(ref), self.luma(other))
        if self.scale > 1:
            f = F.interpolate(f.permute(2, 0, 1)[None], size=(self.h, self.w), mode="bilinear",
                              align_corners=False)[0].permute(1, 2, 0) * self.scale
        return f


CUBIC_A = -0.75  # cubic convolution: bilinear's half-pixel blur cost the averaged frames ~20% of their fine detail


def _cubic_weights(t):
    """Weights of the taps at -1, 0, 1, 2 for a position t (0..1) past tap 0."""
    a = CUBIC_A
    near = lambda x: ((a + 2) * x - (a + 3)) * x * x + 1
    far = lambda x: ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
    return far(t + 1), near(t), near(1 - t), far(2 - t)


def warp(img, flow):
    """Sample img (H, W, C) at x + flow, bicubic, positions held to the frame (its edge repeated).
    Returns the warped image and where it fell inside the frame."""
    h, w, _ = img.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=img.device, dtype=img.dtype),
                            torch.arange(w, device=img.device, dtype=img.dtype), indexing="ij")
    sx, sy = xs + flow[..., 0], ys + flow[..., 1]
    cx, cy = sx.clamp(0, w - 1), sy.clamp(0, h - 1)
    x0, y0 = cx.floor(), cy.floor()
    wx, wy = _cubic_weights(cx - x0), _cubic_weights(cy - y0)
    x0, y0 = x0.long(), y0.long()
    out = torch.zeros_like(img)
    for j in range(4):
        yy = (y0 + (j - 1)).clamp(0, h - 1)
        row = torch.zeros_like(img)
        for i in range(4):
            row += img[yy, (x0 + (i - 1)).clamp(0, w - 1)] * wx[i][..., None]
        out += row * wy[j][..., None]
    inside = ((sx >= -0.5) & (sx <= w - 0.5) & (sy >= -0.5) & (sy <= h - 0.5)).to(img.dtype)
    return out, inside


def box(t, r):
    """Mean over a (2r+1)^2 box, edges repeated. t (H, W, C)."""
    if r <= 0:
        return t
    x = F.pad(t.permute(2, 0, 1)[None], (r, r, r, r), mode="replicate")
    return F.avg_pool2d(x, 2 * r + 1, stride=1)[0].permute(1, 2, 0)


def temporal(flow, i, n_side, tolerance):
    """Frame i averaged with its moved neighbours where they agree.
    Returns (fused RGB, effective number of frames averaged per pixel (H, W, 1), raw noise sigma per pixel
    and RGB channel (H, W, 3), a noise-only picture (H, W, 3) and where it is valid (H, W)); the last three
    None when there are no neighbours.
    The noise-only picture is the difference to the nearest neighbour, divided by sqrt 2: the picture's
    detail cancels there, so the spatial stage can measure the noise at each scale without mistaking
    texture (foliage, cloth) for it.
    With n_side 0 the nearest neighbours are still moved onto the frame to measure the noise, but nothing
    is averaged."""
    flow.set_ref(i)
    ref = flow.frames[i].to(flow.device)
    n = flow.frames.shape[0]
    others = [j for d in range(1, max(n_side, 1) + 1) for j in (i - d, i + d) if 0 <= j < n]
    if not others:
        return ref, torch.ones_like(ref[..., :1]), None, None, None, []
    luma = ref.mean(dim=-1)
    bands = band_edges(luma)
    warped = []
    for j in others:
        wj, inside = warp(flow.frames[j].to(flow.device), flow(i, j))
        d2 = box((wj - ref) ** 2, MATCH_BOX)       # per channel, averaged over a small box
        warped.append((j, wj, inside, d2))
    # what a matching pixel's squared difference is: two frames' noise, 2 sigma^2. Measured per band from
    # the nearest neighbours (best flow), as the median, since most of the frame matches.
    near = [d2 for (j, _, inside, d2) in warped if abs(j - i) == 1]
    match = torch.stack([band_profile(d2, luma, bands, "median") for d2 in near]).min(dim=0).values
    match_px = per_pixel(match, luma, bands).clamp(min=1e-12)          # (H, W, 3)
    sigma = (match_px / 2).sqrt()                                       # raw noise per channel
    acc, wsum, wsq = ref.clone(), torch.ones_like(ref[..., :1]), torch.ones_like(ref[..., :1])
    tol = max(tolerance, 1e-3)
    noise, noise_err = None, None
    for j, wj, inside, d2 in warped:
        err = (d2 / match_px).mean(dim=-1, keepdim=True)
        if abs(j - i) <= n_side:
            excess = (err - 1).clamp(min=0)
            weight = torch.exp(-(excess / (0.5 * tol)) ** 2) * inside.unsqueeze(-1)
            acc += wj * weight
            wsum += weight
            wsq += weight * weight
        if abs(j - i) == 1:  # the better matching of the two nearest neighbours, per pixel
            e = torch.where(inside.unsqueeze(-1) > 0, err, torch.full_like(err, float("inf")))
            diff = (ref - wj) / math.sqrt(2)
            if noise is None:
                noise, noise_err = diff, e
            else:
                better = e < noise_err
                noise = torch.where(better, diff, noise)
                noise_err = torch.where(better, e, noise_err)
    nearest = [(wj, inside) for (j, wj, inside, _) in warped if abs(j - i) == 1]
    return acc / wsum, wsum * wsum / wsq, sigma, noise, (noise_err < 1.3)[..., 0], nearest


# ---------------------------------------------------------------- spatial stage

_B3 = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32) / 16


def _atrous_smooth(t, level):
    """B3-spline smoothing with holes of 2^level. t (1, C, H, W), edges mirrored."""
    step = 2 ** level
    k = _B3.to(t)
    c = t.shape[1]
    pad = 2 * step
    out = t
    for dim in (2, 3):
        p = (0, 0, pad, pad) if dim == 2 else (pad, pad, 0, 0)
        mode = "reflect" if min(t.shape[2], t.shape[3]) > pad else "replicate"
        x = F.pad(out, p, mode=mode)
        shape = (1, 1, 5, 1) if dim == 2 else (1, 1, 1, 5)
        dil = (step, 1) if dim == 2 else (1, step)
        out = F.conv2d(x, k.reshape(shape).expand(c, -1, -1, -1).contiguous(), dilation=dil, groups=c)
    return out


# Detail recovery and sharpening (final pass, brightness only).
# Two tests tell picture from grain in what the filter removes:
#  - it holds still: the same detail in the frame and in its nearest neighbours (moved onto it), whose grain
#    is independent. The average product of their details, a local mean, estimates the picture's energy
#    alone; for grain only it scatters around 0 by about 0.2 sigma^2 (scratch calibration), so what is
#    above AGREE_FLOOR sigma^2 counts.
#  - it has a direction: grain's structure tensor is nearly round (coherence about 0.07 on average, 0.2-0.3
#    at the 95th percentile); edges, hair, threads are long. Coherence COH_LO..COH_HI maps to 0..1.
AGREE_FLOOR = 0.5
COH_LO, COH_HI = 0.3, 0.7
UNCLIP_FLOOR = 0.002  # shadow lift: values below this many sigma are lowered as one there
SHARPEN_SNR = 4.0
  # sharpening weight: pilot energy / (pilot energy + SHARPEN_SNR * noise power)


def _local(t, level):
    """Local mean over about the scale's own size. t (1, C, H, W)."""
    return _sep_blur(t, _gauss(1.5 * 2 ** level, t.device))


def _coherence(d, level):
    """How line-like d (1, 1, H, W) is around each pixel: 0 round, 1 a single direction."""
    gx, gy = _grad(d)
    j = _local(torch.cat([gx * gx, gx * gy, gy * gy], 1), level)
    a, b, c = j[:, 0:1], j[:, 1:2], j[:, 2:3]
    return (((a - c) ** 2 + 4 * b * b) / ((a + c) ** 2).clamp(min=1e-30)).clamp(0, 1)


def _sharpen_weights(size):
    """How much of the sharpening each scale gets: a bump centred on the scale of `size` pixels."""
    centre = math.log2(max(size, 0.5))
    return [math.exp(-0.5 * ((level - centre) / 0.75) ** 2) for level in range(SCALES)]


def _wavelet_pass(opp, pilot, luma_ref, bands, profiles, gains, left, look=None):
    """One pass over the four scales. Without a pilot: keep = (energy - noise) / energy of the detail
    itself. With one: keep = pilot energy / (pilot energy + noise), the pilot's detail standing for the
    picture. `look` (final pass): detail recovery and sharpening, see above; then also returns the brightness
    without the sharpening (for the halo limit), else None."""
    cur = opp.permute(2, 0, 1)[None]
    pcur = pilot.permute(2, 0, 1)[None] if pilot is not None else None
    result = torch.zeros_like(cur)
    plain = None
    if look is not None:
        obs = look["obs"]  # (1, K, H, W) brightness of the raw frame and its nearest neighbours, or None
        if obs is not None:
            seen = look["seen"]  # (1, K, H, W) 1 where that frame has the pixel (a neighbour may not)
            pairs = [(a, b) for a in range(obs.shape[1]) for b in range(a + 1, obs.shape[1])]
        sw = _sharpen_weights(look["size"])
    for level in range(SCALES):
        smooth = _atrous_smooth(cur, level)
        detail = (cur - smooth)[0].permute(1, 2, 0)
        left_noise = per_pixel(profiles[level], luma_ref, bands) * left  # the noise in this scale, per channel
        noise_power = (left_noise * gains) ** 2
        if pcur is None:
            energy = box(detail * detail, 1)
            keep = ((energy - noise_power) / energy.clamp(min=1e-20)).clamp(0, 1)
        else:
            psmooth = _atrous_smooth(pcur, level)
            pdetail = (pcur - psmooth)[0].permute(1, 2, 0)
            penergy = box(pdetail * pdetail, 1)
            keep = penergy / (penergy + noise_power).clamp(min=1e-20)
            pcur = psmooth
        if look is not None:
            k0, np0 = keep[..., 0], noise_power[..., 0]
            if look["detail"] > 0:
                d0 = detail[..., 0][None, None]
                fused_energy = box(detail[..., :1] ** 2, 1)[..., 0]
                stands_out = ((fused_energy - np0) / fused_energy.clamp(min=1e-20)).clamp(0, 1)
                line = ((_coherence(d0, level)[0, 0] - COH_LO) / (COH_HI - COH_LO)).clamp(0, 1)
                sure = line * stands_out
                if obs is not None:
                    osmooth = _atrous_smooth(obs, level)
                    od = obs - osmooth
                    obs = osmooth
                    prod = sum(od[:, a] * od[:, b] * seen[:, a] * seen[:, b] for a, b in pairs)
                    pw_l = _local(sum(seen[:, a] * seen[:, b] for a, b in pairs)[None], level)
                    picture = (_local(prod[None], level) / pw_l.clamp(min=1e-3) * (pw_l > 0.25))[0, 0]
                    sigma2 = per_pixel(profiles[level], luma_ref, bands)[..., 0] ** 2
                    held = (picture - AGREE_FLOOR * sigma2).clamp(min=0)
                    sure = torch.maximum(sure, held / (held + np0).clamp(min=1e-20))
                k0 = k0 + look["detail"] * sure * (1 - k0)
            if look["sharpen"] > 0:
                plain = detail[..., 0] * k0 + (plain if plain is not None else 0)
            if look["sharpen"] > 0 and sw[level] > 0.01:
                pe0 = penergy[..., 0]
                true0 = left_noise[..., 0] ** 2  # not scaled by amount: at amount 0 the grain is still grain
                snr = pe0 / (pe0 + SHARPEN_SNR * true0).clamp(min=1e-20)
                k0 = k0 * (1 + look["sharpen"] * sw[level] * snr)
            keep = torch.cat([k0[..., None], keep[..., 1:]], dim=-1)
        result += (detail * keep).permute(2, 0, 1)[None]
        cur = smooth
    if plain is not None:
        plain = plain + cur[0, 0]
    return (result + cur)[0].permute(1, 2, 0), plain


def _halo_radius(size):
    return max(1, int(math.floor(size + 0.5)))


def _limit_halos(sharp, plain, halo, size):
    """Keep the sharpened brightness within the plain one's neighbourhood range (radius about the sharpen
    size), widened by `halo` of that range: edges get crisper without bright or dark rims.
    sharp, plain (H, W) -> (H, W)"""
    r = _halo_radius(size)
    p = plain[None, None]
    hi = F.max_pool2d(F.pad(p, (r, r, r, r), mode="replicate"), 2 * r + 1, 1)[0, 0]
    lo = -F.max_pool2d(F.pad(-p, (r, r, r, r), mode="replicate"), 2 * r + 1, 1)[0, 0]
    room = (hi - lo) * halo
    return torch.minimum(torch.maximum(sharp, lo - room), hi + room)


def spatial(opp, luma_ref, neff, amount, chroma, noise=None, valid=None, detail=0.0, sharpen=0.0,
            sharpen_size=1.0, halo=0.1, obs=None):
    """Filter the wavelet detail of opp (H, W, 3) where it does not stand above the noise, in two passes.

    The noise of each scale is measured per brightness band and channel on the noise-only picture
    (opponent space, from the temporal stage). Without one (a single still), it is measured on opp's
    finest scale only, in the quietest fifth of each band, and the coarser scales follow as for white
    noise: coarse texture is never taken for noise, at the cost of leaving coarse (blotchy) noise.
    After averaging neff frames, sigma / sqrt(neff) of it is left.
    detail / sharpen (0..1, 0..2): recovery and sharpening in the final pass; obs (1, K, H, W): the raw
    frame's and its nearest neighbours' brightness (opponent channel 0), for the recovery's "holds still" test,
    with (1, K, H, W) where each has the pixel: obs = (planes, seen)."""
    if amount <= 0 and sharpen <= 0:
        return opp
    amount = max(amount, 0.0)
    bands = band_edges(luma_ref)
    gains = torch.tensor([amount, amount * chroma, amount * chroma], device=opp.device)
    left = neff.clamp(min=1).rsqrt() if noise is not None else 1.0
    profiles = []
    if noise is not None:
        ncur = noise.permute(2, 0, 1)[None]
        for level in range(SCALES):
            nsmooth = _atrous_smooth(ncur, level)
            profiles.append(band_profile((ncur - nsmooth)[0].permute(1, 2, 0), luma_ref, bands, "mad", valid))
            ncur = nsmooth
    else:
        fine = opp.permute(2, 0, 1)[None]
        fine = (fine - _atrous_smooth(fine, 0))[0].permute(1, 2, 0)
        white = (band_profile(box(fine * fine, 1), luma_ref, bands, "low") / QUIET_RATIO).sqrt() / WHITE_SCALE[0]
        profiles = [white * WHITE_SCALE[level] for level in range(SCALES)]
    pilot, _ = _wavelet_pass(opp, None, luma_ref, bands, profiles, gains, left)
    look = None
    if detail > 0 or sharpen > 0:
        look = {"detail": detail, "sharpen": sharpen, "size": sharpen_size,
                "obs": obs[0] if obs is not None and noise is not None else None,
                "seen": obs[1] if obs is not None else None}
    out, plain = _wavelet_pass(opp, pilot, luma_ref, bands, profiles, gains, left, look)
    if plain is not None:
        out = torch.cat([_limit_halos(out[..., 0], plain, halo, sharpen_size)[..., None], out[..., 1:]], dim=-1)
    return out


# ---------------------------------------------------------------- black clipping

def _phi(x):
    return torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def _Phi(x):
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


def unclip_blacks(v, sigma, strength):
    """Where noise of strength sigma was clipped at 0, the average y of what is left is
    m Phi(m/s) + s phi(m/s) for a true value m. Solve for m (Newton) and move toward it by `strength`."""
    s = sigma.clamp(min=1e-6)
    # there is no m for v <= 0 (Newton runs off): below UNCLIP_FLOOR * s a value is lowered as much as one there
    u = torch.maximum(v, UNCLIP_FLOOR * s)
    m = u.clone()
    for _ in range(8):
        z = m / s
        f = m * _Phi(z) + s * _phi(z) - u
        m = m - f / _Phi(z).clamp(min=1e-3)
    m = torch.minimum(m, u) - (u - v)  # only ever lowers
    return v + (m - v) * strength


# ---------------------------------------------------------------- node

def denoise_frames(rgb, frames, amount, chroma, tolerance, shadow_lift, only=None, detail=0.0, sharpen=0.0,
                   sharpen_size=1.0, halo=0.1):
    """Denoise every frame of rgb (N, H, W, 3), or only frame `only`. Returns (M, H, W, 3) on the CPU."""
    device = _device()
    n = rgb.shape[0]
    todo = [only] if only is not None else list(range(n))
    n_side = min(frames, n - 1)
    flow = _Flow(rgb, device) if n > 1 else None  # with frames 0 the neighbours still measure the noise
    out = []
    for i in todo:
        if flow is not None:
            fused, neff, sigma_raw, noise, valid, nearest = temporal(flow, i, n_side, tolerance)
        else:
            fused, neff, sigma_raw, noise, valid, nearest = rgb[i].to(device), None, None, None, None, []
            neff = torch.ones_like(fused[..., :1])
        ref_luma = rgb[i].to(device).mean(dim=-1)
        if noise is not None and valid.float().mean() < 0.05:  # nothing matched: measure on the picture
            noise, valid = None, None
        obs = None
        if detail > 0 and nearest:
            # a neighbour's pixels from outside its frame (edge repeated) carry no picture: `seen` leaves them out
            planes = [to_opp(rgb[i].to(device))[..., 0]] + [to_opp(wj)[..., 0] for wj, _ in nearest]
            seen = [torch.ones_like(planes[0])] + [inside.float() for _, inside in nearest]
            obs = (torch.stack(planes)[None], torch.stack(seen)[None])
        clean = from_opp(spatial(to_opp(fused), ref_luma, neff, amount, chroma,
                                 to_opp(noise) if noise is not None else None, valid,
                                 detail, sharpen, sharpen_size, halo, obs))
        if shadow_lift > 0:
            if sigma_raw is None:  # a single still: the finest scale's spread stands in for the raw noise
                bands = band_edges(ref_luma)
                fine = rgb[i].to(device) - box(rgb[i].to(device), 1)
                sigma_raw = per_pixel(band_profile(fine, ref_luma, bands, "mad"), ref_luma, bands) * 1.06
            clean = unclip_blacks(clean, sigma_raw, shadow_lift)
        out.append(clean.cpu())
    return torch.stack(out)


class Denoise:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "output": (OUTPUTS, {"default": "result", "tooltip": "noise: what is removed (plate minus result)."}),
                "amount": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05,
                                     "tooltip": "How much of the noise left after the frames are averaged is filtered out "
                                                "(1: what the measured noise calls for; 0: no filtering, the frames are still averaged)."}),
                "chroma": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 10.0, "step": 0.1,
                                     "tooltip": "How much harder colour noise is filtered than brightness noise."}),
                "frames": ("INT", {"default": 7, "min": 0, "max": 15,
                                   "tooltip": "How many frames either side are moved onto each frame and averaged. "
                                              "More: less noise, a slower render. 0: nothing averaged (the nearest frames still measure the noise)."}),
                "motion_tolerance": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 5.0, "step": 0.05,
                                               "tooltip": "How readily a neighbouring frame's pixel is taken as the same picture. "
                                                          "Lower: less ghosting where things move, more noise left there."}),
                "shadow_lift": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                          "tooltip": "Lowers milky, noise-lifted shadows by what noise clipped at black adds "
                                                     "(1: all of it). Leave at 0 for plates whose blacks are right."}),
                "detail": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                     "tooltip": "Gives back fine detail the filter took for noise where it is sure it is picture: "
                                                "detail that lines up (edges, hair, threads) or that the nearest frames show too. "
                                                "1: all of it."}),
                "sharpen": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                      "tooltip": "Sharpens brightness where the detail stands well above the noise left, so "
                                                 "flat areas and leftover grain are not sharpened."}),
                "sharpen_size": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 8.0, "step": 0.25,
                                           "tooltip": "Size of the detail sharpened, in pixels: 1 crisp fine detail, 4 and up "
                                                      "larger forms (local contrast)."}),
                "halo": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "How far sharpened edges may go past the brightest and darkest pixels near them "
                                              "(as a part of their range). 0: no bright or dark rims."}),
                "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "alpha": ALPHA_INPUT,
                "mask": ("MASK", {"tooltip": "Where to denoise (1 = fully). Default: everywhere."}),
                "invert_mask": ("BOOLEAN", {"default": False}),
                # set only by live updates (web/comp_shared.js), never wired by the user
                "live_frame": ("FLOMFY_LIVE_FRAME", {"tooltip": "Internal: the frame a live update renders."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "alpha")
    FUNCTION = "run"
    CATEGORY = CATEGORY_FILTER
    DESCRIPTION = ("Removes grain and noise: neighbouring frames are moved onto each frame and averaged where they "
                   "agree, then the noise left is filtered at four scales of detail. Measures the noise itself. "
                   "Optional detail recovery and noise-aware sharpening.")

    def run(self, image, output, amount, chroma, frames, motion_tolerance, shadow_lift, mix,
            alpha=None, mask=None, invert_mask=False, live_frame=None, detail=0.0, sharpen=0.0, sharpen_size=1.0,
            halo=0.1):
        rgb, a = image_and_alpha(image, alpha)
        only = None
        if live_frame is not None:
            only = min(max(0, int(live_frame)), rgb.shape[0] - 1)
        clean = denoise_frames(rgb, frames, amount, chroma, motion_tolerance, shadow_lift, only, detail, sharpen,
                               sharpen_size, halo)
        src = rgb if only is None else rgb[only:only + 1]
        if only is not None:
            a = a[only:only + 1]
        m = torch.full_like(src[..., :1], float(mix))
        if mask is not None:
            mm = mask if mask.dim() == 3 else mask.unsqueeze(0)
            mm = mm.unsqueeze(-1).float()
            if mm.shape[1:3] != src.shape[1:3]:
                mm = F.interpolate(mm.movedim(-1, 1), size=src.shape[1:3], mode="bilinear",
                                   align_corners=False).movedim(1, -1)
            if only is not None and mm.shape[0] > 1:
                mm = mm[min(only, mm.shape[0] - 1)].unsqueeze(0)
            mm = match_frames(mm, src.shape[0])
            m = m * (1 - mm if invert_mask else mm)
        result = src + (clean - src) * m
        if output == "noise":
            result = src - result
        return outputs(result, a)


NODE_CLASS_MAPPINGS = {"FlomfyCompDenoise": Denoise}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompDenoise": "FlomfyComp Denoise"}
