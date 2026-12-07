"""On-node preview: JPEGs of every frame (colour and alpha) in ComfyUI's temp folder, shown by
web/comp_viewer.js with a scrub timeline. Two sizes: "full" (the output resolution) and "proxy"
(512px, like the OCIO Read preview); the viewer toggles between them without a re-run."""

import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

try:
    import folder_paths
except ImportError:  # running outside ComfyUI (tests): no preview
    folder_paths = None

FULL_SIZE = 4096  # longest side cap of "full"; smaller results are written at their own resolution
PROXY_SIZE = 512
_encoder = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1), thread_name_prefix="flomfy_preview")
SUBFOLDER = "flomfy_comp"


def _save_jpeg(arr, path):
    """arr: (h, w, c) uint8, c = 3 or 1. PIL releases the GIL while encoding, so threads run in parallel."""
    Image.fromarray(arr[..., 0] if arr.shape[-1] == 1 else arr).save(path, quality=92)


def save_preview(image, alpha=None):
    """image (N,H,W,3), alpha (N,H,W) or None (colour only). Returns the node's "ui" dict ({} outside ComfyUI)."""
    if folder_paths is None:
        return {}
    n, h, w, _ = image.shape
    out_dir = os.path.join(folder_paths.get_temp_directory(), SUBFOLDER)
    os.makedirs(out_dir, exist_ok=True)
    run = uuid.uuid4().hex[:12]  # temp folder is wiped when ComfyUI starts
    variants = [("full", FULL_SIZE)]
    if max(h, w) > PROXY_SIZE:  # else the proxy would be the same file as full
        variants.append(("proxy", PROXY_SIZE))
    tags = ("rgb", "a") if alpha is not None else ("rgb",)
    files = {(v, tag): [] for v, _ in variants for tag in ("rgb", "a")}
    jobs = []
    for i in range(n):
        frame = torch.cat([image[i], alpha[i].unsqueeze(-1)], dim=-1) if alpha is not None else image[i]
        for variant, limit in variants:
            scale = min(1.0, limit / max(h, w))
            sized = frame
            if scale < 1.0:
                size = (max(1, round(h * scale)), max(1, round(w * scale)))
                sized = torch.nn.functional.interpolate(frame.movedim(-1, 0).unsqueeze(0), size=size,
                                                        mode="area").squeeze(0).movedim(0, -1)
            sized = (sized.clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy()
            for tag, part in zip(tags, (sized[..., :3], sized[..., 3:])):
                name = f"{run}_{variant}_{tag}_{i:05d}.jpg"
                jobs.append(_encoder.submit(_save_jpeg, np.ascontiguousarray(part), os.path.join(out_dir, name)))
                files[(variant, tag)].append({"filename": name, "subfolder": SUBFOLDER, "type": "temp"})
    for job in jobs:
        job.result()
    proxy = "proxy" if len(variants) > 1 else "full"
    return {"flomfy_frames": files[("full", "rgb")], "flomfy_alpha": files[("full", "a")],
            "flomfy_proxy_frames": files[(proxy, "rgb")], "flomfy_proxy_alpha": files[(proxy, "a")],
            "flomfy_size": [w, h]}
