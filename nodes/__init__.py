from .auto_rig import SkinTokensAutoRig
from .load_model import SkinTokensLoadModel
from .mesh_io import SkinTokensLoadMesh
from .preview import SkinTokensPreviewAsset

NODE_CLASS_MAPPINGS = {
    "SkinTokensLoadMesh": SkinTokensLoadMesh,
    "SkinTokensLoadModel": SkinTokensLoadModel,
    "SkinTokensAutoRig": SkinTokensAutoRig,
    "SkinTokensPreviewAsset": SkinTokensPreviewAsset,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SkinTokensLoadMesh": "SkinTokens: Load Mesh",
    "SkinTokensLoadModel": "SkinTokens: Load TokenRig Model",
    "SkinTokensAutoRig": "SkinTokens: Auto Rig",
    "SkinTokensPreviewAsset": "SkinTokens: Preview Asset",
}
