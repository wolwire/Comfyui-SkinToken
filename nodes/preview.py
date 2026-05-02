import os

from comfy_api.latest import io

from .base import COMFYUI_OUTPUT_FOLDER


class SkinTokensPreviewAsset(io.ComfyNode):
    """ComfyUI output node for generated SkinTokens assets."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SkinTokensPreviewAsset",
            display_name="SkinTokens: Preview Asset",
            category="SkinTokens",
            description="Return the generated rigged asset path to the ComfyUI UI.",
            is_output_node=True,
            inputs=[
                io.String.Input("asset_output_path"),
            ],
            outputs=[],
        )

    @classmethod
    def execute(cls, asset_output_path):
        if not os.path.exists(asset_output_path):
            raise RuntimeError(f"Generated asset not found: {asset_output_path}")

        asset_file = asset_output_path
        if COMFYUI_OUTPUT_FOLDER is not None:
            try:
                asset_file = os.path.relpath(asset_output_path, COMFYUI_OUTPUT_FOLDER)
            except ValueError:
                pass

        return io.NodeOutput(ui={"asset_file": [asset_file], "asset_output_path": [asset_output_path]})
