---
name: gs-to-pbr-decompose
description: Decompose 3D Gaussian Splatting scenes (.ply, .splat, .npz, .json) directly into editable PBR foreground objects (.glb, .obj/.mtl, collision proxy, PBR JSON) plus a clean background (excised background 3DGS and/or baked PBR mesh), exported to OpenUSD, MuJoCo MJCF, and ras/scene-package/1.
---

# 3DGS to Editable PBR Objects + Background

Use this skill whenever the user supplies a 3DGS reconstruction and wants interactive PBR objects separated from the background for robotics simulation.

## Supported 3DGS Formats & Gravity Conventions

- **Formats**: Standard binary/ASCII `.ply` (`x,y,z, f_dc_0..2, opacity, scale_0..2, rot_0..3`), **PlayCanvas / SuperSplat / InteriorGS quantized `3dgs_compressed.ply`** (`element chunk` + `packed_*`), Antimatter15 `.splat`, `.npz`, and `.json`.
- **Gravity axes (`--input-up-axis`)**: `auto` (detects COLMAP `y_down` vs Isaac/Blender `z_up`), `colmap` / `y_down`, `y_up`, `z_up`.
- **Flat-base grounding (default on)**: Projects unobserved undersides of resting objects to a flat horizontal support footprint pinned during smoothing, preventing partial-view tipping under MuJoCo gravity settle (disable via `--no-flat-base`).
- **High-fidelity surface, UV PBR textures & concave collision**: By default (`--mesh-backend auto`), reconstructs smooth watertight meshes via Gaussian-density Marching Cubes (`--mesh-resolution 36`), unwraps non-overlapping UV charts via `xatlas` (with 6-tile atlas fallback), bakes `512x512` spatially-varying `albedo.png` & `roughness.png` from local 3DGS SH0 Gaussians into `.glb`/`.mtl`/OpenUSD/MuJoCo, and splits concave objects into multi-hull CoACD collision proxies (`group="1"` visual vs `group="3"` collision in MuJoCo; near-convex objects use a fast single convex hull). Disable CoACD via `--no-coacd` or force pure-NumPy voxelizer via `--mesh-backend voxel`.
- **External high-res asset swap (`scene2sim upgrade-asset`)**: Swap any extracted object with an external `.glb`/`.obj` (e.g. Hunyuan3D / TRELLIS / SAM3D / Blender) auto-aligned to its 3DGS world AABB and support surface with recomputed CoACD hulls.

## Decomposition Modes

1. **Automatic support-plane + 3D voxel clustering** (zero annotation):
   RANSAC fits the dominant tabletop/floor support plane, aligns `+Z` up at `z = 0`, separates above-plane foreground clusters into individual PBR objects, and excises them from the background cloud.
2. **Explicit 3D object boxes / InteriorGS `labels.json` (`--objects-spec`)**:
   Accepts Scene2Sim `{id, category, bounds_min, bounds_max, material_hint, graspable, mass_kg}`, `{center, size}`, or **InteriorGS `labels.json`** (`instances[].bounding_box`, automatically skipping structural `wall/floor/ceiling`).
3. **Per-Gaussian semantic/instance labels**:
   If the input `.ply`/`.npz` includes a `label` / `semantic_id` / `instance_id` property (e.g. LangSplat / Feature-3DGS / SAM3D), positive IDs automatically become separate foreground PBR objects while `0` remains background.

## Background Modes (`--background-mode`)

- `hybrid_gs` (default): Exports **excised background-only 3DGS (`background/background.ply`)** (foreground splats removed so moving objects never leave ghost artifacts) **plus** a static PBR support-surface mesh (`background_support.obj/.glb`) for physics contact.
- `pbr_mesh`: Bakes the entire background (support plane + coarse room shell) into watertight PBR `.glb`/`.obj` meshes with estimated environment lighting (`lighting_estimate.json`).
- `both`: Exports both excised `background.ply` and baked PBR background shell meshes.

## Command

```sh
scene2sim from-3dgs \
  --input capture.ply \
  --out runs/gs_demo/twin \
  --background-mode hybrid_gs \
  [--objects-spec objects.json] \
  [--scale 1.0 --scale-evidence camera_extrinsics]
```

## Post-Decomposition Checklist

1. Run `scene2sim sim-verify <out>` to verify zero inter-object penetrations, valid support contact, PBR ranges, and manifest SHA-256 integrity.
2. Inspect `scene.json` — all auto-inferred `mass_kg` and PBR roughness/metallic estimates are marked `assumed`; refine with `scene2sim refine` if real measurements or visual diffs are available.
3. Expand into training variants via `scene2sim cousins --base <out> --out <out>_cousins --count 10`.
