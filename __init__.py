"""Flomfy Compositing Pack: compositing nodes for ComfyUI (merge operations, ...)."""

from .flomfy_comp import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# Frontend: the on-node viewer with a scrub timeline (web/comp_viewer.js).
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
