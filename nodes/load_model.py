from comfy_api.latest import io

from .base import HF_PATHS, MODEL_CKPTS, ensure_bpy_server
from .pipeline import load_tokenrig_model


class SkinTokensLoadModel(io.ComfyNode):
    """Load and cache the SkinTokens TokenRig model."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SkinTokensLoadModel",
            display_name="SkinTokens: Load TokenRig Model",
            category="SkinTokens",
            description="Load the TokenRig checkpoint and start the Blender proxy server.",
            inputs=[
                io.Combo.Input("model_ckpt", options=MODEL_CKPTS, default=MODEL_CKPTS[0]),
                io.Combo.Input("hf_path", options=HF_PATHS, default=HF_PATHS[0], optional=True),
            ],
            outputs=[
                io.Custom("SKINTOKENS_MODEL").Output(display_name="model"),
            ],
        )

    @classmethod
    def execute(cls, model_ckpt, hf_path="None"):
        ensure_bpy_server()
        load_tokenrig_model(model_ckpt, hf_path)
        return io.NodeOutput({"model_ckpt": model_ckpt, "hf_path": hf_path})
