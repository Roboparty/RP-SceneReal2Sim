---
name: gs-to-pbr-decompose
description: Decompose 3D Gaussian Splatting scenes (.ply, .splat, .npz, .json) directly into editable PBR foreground objects (.glb, .obj/.mtl, collision proxy, PBR JSON) plus a clean background (excised background 3DGS and/or baked PBR mesh), exported to OpenUSD, MuJoCo MJCF, and ras/scene-package/1.
---

# 3DGS to Editable PBR Objects + Background

Use this skill whenever the user supplies a 3DGS reconstruction and wants interactive PBR objects separated from the background for robotics simulation.

## Decomposition Modes

1. **Automatic support-plane + 3D voxel clustering** (zero annotation):
   RANSAC fits the dominant tabletop/floor support plane, aligns `+Z` up at `z = 0`, separates above-plane foreground clusters into individual PBR objects, and excises them from the background cloud.
2. **Explicit 3D object boxes (`--objects-spec`)**:
   Pass a JSON array/dict of `{id, category, bounds_min, bounds_max, material_hint, graspable, mass_kg}` (e.g. predicted by a VLM + 3D detector or provided by an agent) for exact semantic object separation and category-aware PBR priors (`metal`, `ceramic`, `glass`, `wood`, `plastic`, `fabric`, `rubber`).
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
