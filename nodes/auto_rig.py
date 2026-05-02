import os

from comfy_api.latest import io

from .base import resolve_output_path
from .pipeline import run_tokenrig_on_mesh


class SkinTokensAutoRig(io.ComfyNode):
    """Single-node SkinTokens rigging pipeline."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SkinTokensAutoRig",
            display_name="SkinTokens: Auto Rig",
            category="SkinTokens",
            description="Generate skeleton and skin weights with TokenRig, then export a rigged GLB/GLTF/FBX asset.",
            inputs=[
                io.String.Input("mesh_path"),
                io.Custom("SKINTOKENS_MODEL").Input("model"),
                io.String.Input("output_name", default="skintokens_tokenrig.glb", optional=True),
                io.Int.Input("top_k", default=5, min=1, max=100, step=1, optional=True),
                io.Float.Input("top_p", default=0.95, min=0.0, max=1.0, step=0.01, optional=True),
                io.Float.Input("temperature", default=1.0, min=0.01, max=3.0, step=0.01, optional=True),
                io.Float.Input("repetition_penalty", default=2.0, min=0.1, max=10.0, step=0.1, optional=True),
                io.Int.Input("num_beams", default=10, min=1, max=32, step=1, optional=True),
                io.Boolean.Input("use_skeleton", default=False, optional=True),
                io.Boolean.Input("use_transfer", default=True, optional=True),
                io.Boolean.Input("use_postprocess", default=False, optional=True),
            ],
            outputs=[
                io.String.Output(display_name="asset_output_path"),
            ],
        )

    @classmethod
    def execute(
        cls,
        mesh_path,
        model,
        output_name="skintokens_tokenrig.glb",
        top_k=5,
        top_p=0.95,
        temperature=1.0,
        repetition_penalty=2.0,
        num_beams=10,
        use_skeleton=False,
        use_transfer=True,
        use_postprocess=False,
    ):
        if not os.path.exists(mesh_path):
            raise ValueError(f"Mesh file not found: {mesh_path}")

        output_path = resolve_output_path(output_name)
        result_path = run_tokenrig_on_mesh(
            filepath=mesh_path,
            output_path=output_path,
            model_ckpt=model["model_ckpt"],
            hf_path=model.get("hf_path"),
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            num_beams=num_beams,
            use_skeleton=use_skeleton,
            use_transfer=use_transfer,
            use_postprocess=use_postprocess,
        )
        return io.NodeOutput(result_path)
