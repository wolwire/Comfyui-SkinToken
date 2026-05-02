import os

from comfy_api.latest import io

from .base import get_mesh_files, resolve_mesh_path


class SkinTokensLoadMesh(io.ComfyNode):
    """Load a mesh path from the ComfyUI input/output folders or bundled assets."""

    @classmethod
    def define_schema(cls):
        mesh_files = get_mesh_files("input") or ["No mesh files found"]
        return io.Schema(
            node_id="SkinTokensLoadMesh",
            display_name="SkinTokens: Load Mesh",
            category="SkinTokens/IO",
            description="Load a mesh path for SkinTokens TokenRig inference.",
            inputs=[
                io.Combo.Input("source_folder", options=["input", "output"], default="input"),
                io.Combo.Input("file_path", options=mesh_files),
            ],
            outputs=[
                io.String.Output(display_name="mesh_path"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, source_folder="input", file_path=""):
        full_path = resolve_mesh_path(source_folder, file_path)
        if os.path.exists(full_path):
            return os.path.getmtime(full_path)
        return f"{source_folder}:{file_path}"

    @classmethod
    def execute(cls, source_folder, file_path):
        if not file_path or file_path == "No mesh files found":
            raise ValueError("Select a mesh file from the ComfyUI input folder or bundled assets.")
        full_path = resolve_mesh_path(source_folder, file_path)
        if not os.path.exists(full_path):
            raise ValueError(f"Mesh file not found: {full_path}")
        return io.NodeOutput(full_path)
