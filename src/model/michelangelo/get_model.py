import torch
from pathlib import Path

from .models.tsal.sal_perceiver import AlignedShapeLatentPerceiver, ShapeAsLatentPerceiverEncoder

SKINTOKENS_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str) -> str:
    path_obj = Path(path)
    if path_obj.is_absolute():
        return str(path_obj)
    return str(SKINTOKENS_ROOT / path_obj)

def get_encoder(
    pretrained_path: str=None,
    freeze_decoder: bool=False,
    **kwargs
) -> AlignedShapeLatentPerceiver:
    model = AlignedShapeLatentPerceiver(**kwargs)
    if pretrained_path is not None:
        pretrained_path = _resolve_repo_path(pretrained_path)
        state_dict = torch.load(pretrained_path, weights_only=True)
        model.load_state_dict(state_dict)
    if freeze_decoder:
        model.geo_decoder.requires_grad_(False)
        model.encoder.query.requires_grad_(False)
        model.pre_kl.requires_grad_(False)
        model.post_kl.requires_grad_(False)
        model.transformer.requires_grad_(False)
    return model

def get_encoder_simplified(
    pretrained_path: str=None,
    **kwargs
) -> ShapeAsLatentPerceiverEncoder:
    model = ShapeAsLatentPerceiverEncoder(**kwargs)
    if pretrained_path is not None:
        pretrained_path = _resolve_repo_path(pretrained_path)
        state_dict = torch.load(pretrained_path, weights_only=True)
        model.load_state_dict(state_dict)
    return model
