"""Live-update helper (not for users: DEV_ONLY keeps it out of the Add Node menu).

While a setting is being changed, web/comp_shared.js queues a "live" run that computes only the frame
the FlomfyComp Viewer shows. It does so by rewriting that run's prompt: every IMAGE / MASK that flows
into the changed part of the graph from outside it goes through this node, which keeps one frame. Normal
runs never contain it, so their cache entries are untouched. When the changes stop, a normal run fills
in every frame.
"""

from ._common import CATEGORY_ROOT


def pick(t, frame):
    """Frame `frame` of a batch, holding the last frame of a shorter one (as match_frames does)."""
    return t if t is None else t[min(max(0, frame), t.shape[0] - 1)].unsqueeze(0)


class LiveFrame:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"frame": ("INT", {"default": 0, "min": 0, "max": 1_000_000})},
            "optional": {"image": ("IMAGE",), "mask": ("MASK",)},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    FUNCTION = "run"
    CATEGORY = f"{CATEGORY_ROOT}/internal"
    DEV_ONLY = True
    DESCRIPTION = "Internal: keeps one frame for a FlomfyComp live update."

    def run(self, frame, image=None, mask=None):
        if mask is not None and mask.dim() == 2:
            mask = mask.unsqueeze(0)
        return pick(image, frame), pick(mask, frame)


NODE_CLASS_MAPPINGS = {"FlomfyCompLiveFrame": LiveFrame}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompLiveFrame": "FlomfyComp Live Frame (internal)"}
