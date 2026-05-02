# ComfyUI-SkinTokens

SkinTokens TokenRig nodes for ComfyUI.

This custom node wraps the SkinTokens pipeline in a UniRig-style ComfyUI workflow:

- `SkinTokens: Load Mesh`
- `SkinTokens: Load TokenRig Model`
- `SkinTokens: Auto Rig`
- `SkinTokens: Preview Asset`

## Installation

Clone or copy this folder into `ComfyUI/custom_nodes/ComfyUI-SkinTokens`, install requirements, and restart ComfyUI.

```sh
cd ComfyUI/custom_nodes/ComfyUI-SkinTokens
python install.py
python download.py --model
```

The model download places checkpoints under `experiments/` and the Qwen config under `models/`.

## Workflow

Import `workflows/skintokens_humanoid.json` in ComfyUI.

The bundled `assets/giraffe.glb` is copied to `input/3d/giraffe.glb` during ComfyUI startup, so the sample workflow has a ready mesh path. Replace it with your own mesh from ComfyUI's `input` or `output` folder.

## Outputs

The default output is `skintokens_tokenrig.glb` in the ComfyUI output folder. The auto-rig node also supports `.gltf` and `.fbx`, depending on the output filename extension.

## Notes

- `use_transfer` preserves original texture and scale when possible.
- `use_skeleton` skins a mesh that already has a skeleton.
- `use_postprocess` applies voxel-based skin postprocessing.
