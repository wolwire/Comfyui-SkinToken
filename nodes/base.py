import atexit
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

NODE_ROOT = Path(__file__).resolve().parent.parent
if str(NODE_ROOT) not in sys.path:
    sys.path.insert(0, str(NODE_ROOT))

MODEL_CKPTS = [
    "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt",
]

HF_PATHS = [
    "None",
]

SUPPORTED_MESH_EXTENSIONS = (
    ".obj",
    ".ply",
    ".stl",
    ".off",
    ".gltf",
    ".glb",
    ".fbx",
    ".dae",
    ".3ds",
    ".blend",
)

try:
    import folder_paths

    COMFYUI_INPUT_FOLDER = folder_paths.get_input_directory()
    COMFYUI_OUTPUT_FOLDER = folder_paths.get_output_directory()
except Exception:
    folder_paths = None
    COMFYUI_INPUT_FOLDER = None
    COMFYUI_OUTPUT_FOLDER = None

BPY_SERVER_PROCESS: Optional[subprocess.Popen] = None


def repo_path(path: Optional[str]) -> Optional[str]:
    if path in (None, "", "None"):
        return None
    if os.path.isabs(path):
        return path
    return str(NODE_ROOT / path)


def get_mesh_files(source_folder: str = "input") -> List[str]:
    if source_folder == "output":
        folder = COMFYUI_OUTPUT_FOLDER
    else:
        folder = COMFYUI_INPUT_FOLDER

    files: List[str] = []
    if folder is not None and os.path.exists(folder):
        for root, _, names in os.walk(folder):
            for name in names:
                if name.lower().endswith(SUPPORTED_MESH_EXTENSIONS):
                    files.append(os.path.relpath(os.path.join(root, name), folder))

    if source_folder == "input":
        assets_dir = NODE_ROOT / "assets"
        if assets_dir.exists():
            for path in assets_dir.iterdir():
                if path.is_file() and path.name.lower().endswith(SUPPORTED_MESH_EXTENSIONS):
                    files.append(f"assets/{path.name}")

    return sorted(set(files))


def resolve_mesh_path(source_folder: str, file_path: str) -> str:
    if os.path.isabs(file_path):
        return file_path

    base_folder = COMFYUI_OUTPUT_FOLDER if source_folder == "output" else COMFYUI_INPUT_FOLDER
    candidates = []
    if base_folder is not None:
        candidates.append(os.path.join(base_folder, file_path))
        if source_folder == "input":
            candidates.append(os.path.join(base_folder, "3d", file_path))
    candidates.append(str(NODE_ROOT / file_path))
    candidates.append(str(NODE_ROOT / "assets" / file_path))
    candidates.append(str(NODE_ROOT / "assets" / os.path.basename(file_path)))

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0] if candidates else file_path


def resolve_output_path(output_name: str) -> str:
    output_path = output_name or "skintokens_tokenrig.glb"
    if not os.path.splitext(output_path)[1]:
        output_path += ".glb"
    if not os.path.isabs(output_path) and COMFYUI_OUTPUT_FOLDER is not None:
        output_path = os.path.join(COMFYUI_OUTPUT_FOLDER, output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    return output_path


def get_torch_device():
    try:
        import comfy.model_management

        return comfy.model_management.get_torch_device()
    except Exception:
        return "cuda"


def start_bpy_server() -> subprocess.Popen:
    popen_kwargs = dict(
        args=[sys.executable, str(NODE_ROOT / "bpy_server.py")],
        cwd=str(NODE_ROOT),
        stdout=None,
        stderr=None,
    )
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["preexec_fn"] = os.setsid

    proc = subprocess.Popen(**popen_kwargs)

    def cleanup() -> None:
        try:
            if proc.poll() is not None:
                return
            if os.name == "nt":
                proc.terminate()
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass

    atexit.register(cleanup)
    return proc


def ensure_bpy_server(timeout: float = 30.0) -> None:
    import requests

    from src.server.spec import BPY_SERVER

    global BPY_SERVER_PROCESS
    try:
        requests.get(f"{BPY_SERVER}/ping", timeout=1)
        return
    except Exception:
        pass

    if BPY_SERVER_PROCESS is None or BPY_SERVER_PROCESS.poll() is not None:
        BPY_SERVER_PROCESS = start_bpy_server()

    t0 = time.time()
    while True:
        try:
            requests.get(f"{BPY_SERVER}/ping", timeout=1)
            return
        except Exception:
            if time.time() - t0 > timeout:
                raise RuntimeError("SkinTokens bpy_server failed to start")
            time.sleep(0.5)
