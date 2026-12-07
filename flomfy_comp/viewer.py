"""FlomfyComp Viewer: the pack's only preview. Shows its input on the node with a scrub timeline
(web/comp_viewer.js) and re-runs from cache when a Flomfy Comp node upstream changes a setting."""

from ._common import ALPHA_INPUT, CATEGORY_VIEW, image_and_alpha
from .preview import save_preview


class Viewer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {"alpha": ALPHA_INPUT},
        }

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY_VIEW
    DESCRIPTION = "Shows the image on the node (proxy/full, RGB/alpha, scrub timeline). Updates live when a Flomfy Comp node upstream changes."

    def run(self, image, alpha=None):
        rgb, a = image_and_alpha(image, alpha)
        return {"ui": save_preview(rgb, a[..., 0])}


NODE_CLASS_MAPPINGS = {"FlomfyCompViewer": Viewer}
NODE_DISPLAY_NAME_MAPPINGS = {"FlomfyCompViewer": "FlomfyComp Viewer"}
