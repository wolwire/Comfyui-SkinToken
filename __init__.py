import logging
import sys
from pathlib import Path

log = logging.getLogger("skintokens")

NODE_ROOT = Path(__file__).parent.absolute()
if str(NODE_ROOT) not in sys.path:
    sys.path.insert(0, str(NODE_ROOT))

log.info("Loading ComfyUI-SkinTokens nodes")
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
