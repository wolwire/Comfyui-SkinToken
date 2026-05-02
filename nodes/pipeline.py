import os
import tempfile
from pathlib import Path
from typing import Any, List, Optional

from .base import ensure_bpy_server, get_torch_device, repo_path

model = None
tokenizer = None
transform = None
CURRENT_MODEL_CKPT: Optional[str] = None
CURRENT_HF_PATH: Optional[str] = None


def _runtime():
    from src.data.dataset import DatasetConfig, RigDatasetModule
    from src.data.transform import Transform
    from src.data.vertex_group import voxel_skin
    from src.model.tokenrig import TokenRigResult
    from src.server.spec import BPY_SERVER, bytes_to_object, get_model, object_to_bytes
    from src.tokenizer.parse import get_tokenizer

    return {
        "DatasetConfig": DatasetConfig,
        "RigDatasetModule": RigDatasetModule,
        "Transform": Transform,
        "voxel_skin": voxel_skin,
        "TokenRigResult": TokenRigResult,
        "BPY_SERVER": BPY_SERVER,
        "bytes_to_object": bytes_to_object,
        "get_model": get_model,
        "object_to_bytes": object_to_bytes,
        "get_tokenizer": get_tokenizer,
    }


def post_bpy_payload(endpoint: str, payload: Any) -> Any:
    import requests

    rt = _runtime()
    payload_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f"skintokens_{endpoint}_", suffix=".pt", delete=False) as f:
            f.write(rt["object_to_bytes"](payload))
            payload_path = f.name
        response = requests.post(
            f"{rt['BPY_SERVER']}/{endpoint}",
            data=rt["object_to_bytes"]({"payload_path": payload_path}),
        )
        response.raise_for_status()
        result = rt["bytes_to_object"](response.content)
        if isinstance(result, dict) and result.get("error") is not None:
            raise RuntimeError(result.get("traceback") or result["error"])
        return result
    finally:
        if payload_path is not None:
            try:
                os.remove(payload_path)
            except OSError:
                pass


def load_tokenrig_model(model_ckpt: str, hf_path: Optional[str] = None) -> str:
    global model, tokenizer, transform, CURRENT_MODEL_CKPT, CURRENT_HF_PATH
    rt = _runtime()

    resolved_model_ckpt = repo_path(model_ckpt) or ""
    resolved_hf_path = repo_path(hf_path)
    if model is not None and resolved_model_ckpt == CURRENT_MODEL_CKPT and resolved_hf_path == CURRENT_HF_PATH:
        return "Model already loaded."
    if not resolved_model_ckpt:
        raise RuntimeError("model_ckpt is empty. Please select a checkpoint.")
    if not os.path.exists(resolved_model_ckpt):
        raise RuntimeError(f"Model checkpoint not found: {resolved_model_ckpt}")
    if resolved_hf_path is not None and not os.path.exists(resolved_hf_path):
        raise RuntimeError(f"Hugging Face model path not found: {resolved_hf_path}")

    device = get_torch_device()
    model = rt["get_model"](resolved_model_ckpt, hf_path=resolved_hf_path, device=device)
    assert model.tokenizer_config is not None
    tokenizer = rt["get_tokenizer"](**model.tokenizer_config)
    transform = rt["Transform"].parse(**model.transform_config["predict_transform"])

    CURRENT_MODEL_CKPT = resolved_model_ckpt
    CURRENT_HF_PATH = resolved_hf_path
    return "Model loaded."


def export_asset(asset: Any, filepath: str, group_per_vertex: int = 4) -> str:
    return post_bpy_payload(
        "export",
        {"asset": asset, "filepath": str(filepath), "group_per_vertex": group_per_vertex},
    )


def transfer_asset(source_asset: Any, target_path: str, export_path: str, group_per_vertex: int = 4) -> str:
    return post_bpy_payload(
        "transfer",
        {
            "source_asset": source_asset,
            "target_path": target_path,
            "export_path": str(export_path),
            "group_per_vertex": group_per_vertex,
        },
    )


def _prepare_dataloader(filepaths: List[Path]) -> Any:
    if model is None or tokenizer is None or transform is None:
        raise RuntimeError("SkinTokens model is not loaded.")
    rt = _runtime()

    datapath = {
        "data_name": None,
        "loader": "bpy_server",
        "filepaths": {"articulation": [str(p) for p in filepaths]},
    }
    dataset_config = rt["DatasetConfig"].parse(
        shuffle=False,
        batch_size=1,
        num_workers=1,
        pin_memory=True,
        persistent_workers=False,
        datapath=datapath,
    ).split_by_cls()

    module = rt["RigDatasetModule"](
        predict_dataset_config=dataset_config,
        predict_transform=transform,
        tokenizer=tokenizer,
        process_fn=model._process_fn,
    )
    return module.predict_dataloader()["articulation"]


def run_tokenrig_on_mesh(
    filepath: str,
    output_path: str,
    model_ckpt: str,
    hf_path: Optional[str] = None,
    top_k: int = 5,
    top_p: float = 0.95,
    temperature: float = 1.0,
    repetition_penalty: float = 2.0,
    num_beams: int = 10,
    use_skeleton: bool = False,
    use_transfer: bool = False,
    use_postprocess: bool = False,
) -> str:
    import torch

    rt = _runtime()
    ensure_bpy_server()
    load_tokenrig_model(model_ckpt, hf_path)

    dataloader = _prepare_dataloader([Path(filepath)])
    batch = next(iter(dataloader))
    device = get_torch_device()
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    if not use_skeleton:
        batch.pop("skeleton_tokens", None)
        batch.pop("skeleton_mask", None)

    batch["generate_kwargs"] = dict(
        max_length=2048,
        top_k=int(top_k),
        top_p=float(top_p),
        temperature=float(temperature),
        repetition_penalty=float(repetition_penalty),
        num_return_sequences=1,
        num_beams=int(num_beams),
        do_sample=True,
    )

    if "skeleton_tokens" in batch and "skeleton_mask" in batch:
        mask = batch["skeleton_mask"][0] == 1
        skeleton_tokens = batch["skeleton_tokens"][0][mask].cpu().numpy()
    else:
        skeleton_tokens = None

    preds: List[Any] = model.predict_step(
        batch,
        skeleton_tokens=[skeleton_tokens] if skeleton_tokens is not None else None,
        make_asset=True,
    )["results"]

    asset = preds[0].asset
    assert asset is not None

    if use_postprocess:
        voxel = asset.voxel(resolution=196)
        asset.skin *= rt["voxel_skin"](
            grid=0,
            grid_coords=voxel.coords,
            joints=asset.joints,
            vertices=asset.vertices,
            faces=asset.faces,
            mode="square",
            voxel_size=voxel.voxel_size,
        )
        asset.normalize_skin()

    if use_transfer:
        res = transfer_asset(asset, asset.path, output_path, group_per_vertex=4)
    else:
        res = export_asset(asset, output_path, group_per_vertex=4)

    if res != "ok":
        raise RuntimeError(f"Export failed: {res}")
    return output_path
