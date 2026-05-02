"""ComfyUI-SkinTokens prestartup setup."""

import shutil
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
COMFYUI_DIR = SCRIPT_DIR.parent.parent


def copy_asset(name: str) -> None:
    source = SCRIPT_DIR / "assets" / name
    target_dir = COMFYUI_DIR / "input" / "3d"
    target = target_dir / name
    if not source.exists() or target.exists():
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


copy_asset("giraffe.glb")
