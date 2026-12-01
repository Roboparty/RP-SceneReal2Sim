# Scene2Sim — Agent Operating Guide (`AGENTS.md`)

This repository (`Scene2Sim`) is an **Agent-Native, Multi-Input Real-to-Sim** toolkit. General coding agents (Claude Code, Codex, Antigravity) operate it by composing **stateless atomic CLI tools** (`scene2sim <command>`) and **modular skills** (`.agents/skills/*/SKILL.md`), rather than running monolithic black-box scripts.

## Core Principles

1. **Evidence over assertion**: Static geometry/PBR/manifest checks do not establish dynamic physics stability; MuJoCo `skipped_engine_unavailable` is never a physics pass. Preserve failed candidates, rejected diffs, and exact denominators.
2. **Freeze inputs before reconstruction**: Always run `scene2sim ingest` first to lock source SHA-256 hashes, modality, and explicit `scale_evidence`. Never silently overwrite a frozen manifest or base Digital Twin.
3. **One-domain isolated refinements**: Every `scene2sim refine` call must target a fresh output directory, verify `base_scene_sha256`, and modify **only one domain** (`geometry`, `materials`, or `physics`) per step so regressions remain attributable.
4. **3DGS-to-PBR + Background hygiene**: When ingesting 3D Gaussian Splatting (`.ply` / `.splat` / `.npz`), excise foreground object Gaussians from `background/background.ply` so movable PBR objects never leave ghost splats in the background. Tag inferred PBR/mass/friction priors as `assumed` until measured or dynamically verified.
5. **Simulator interop**: Every deliverable outputs metric meters (`units.length = "m"`), Z-up (`up_axis = "Z"`), `scene.usda`, `scene.xml` (MJCF), editable per-object `.glb`/`.obj`, and a `ras/scene-package/1` `manifest.json` consumable by `RoboRAS`, `RoboHome`, MuJoCo, Isaac Sim, and Blender.

## Atomic CLI Loop

```bash
# 1. Freeze multi-modal inputs (single_image | multi_view | rgbd | video | measured | floorplan | 3dgs)
scene2sim ingest --inputs <files...> --out runs/<case>/input_manifest.json

# 2A. 3DGS -> Editable PBR foreground objects + clean background (hybrid_gs | pbr_mesh | both)
scene2sim from-3dgs --input scene.ply --out runs/<case>/twin --background-mode hybrid_gs

# 2B. Or deterministic measured workcell / Blender RoomKit / quality_v2 workflow
scene2sim workcell ...
scene2sim workflow run <case_dir>

# 3. Verify geometry, support contact, PBR, manifest, and optional MuJoCo gravity-settle
scene2sim sim-verify runs/<case>/twin --out runs/<case>/verify.json

# 4. Close the loop: fix flagged issues one domain at a time in a new directory
scene2sim refine --base runs/<case>/twin --out runs/<case>/twin_r1 --object obj_01 \
  --patch-json '{"snap_to_support": true}' --reason "Eliminate support gap"

# 4b. Optionally hot-swap a foreground object with an external high-res .glb/.obj (recomputes CoACD)
scene2sim upgrade-asset --base runs/<case>/twin_r1 --out runs/<case>/twin_r2 --object obj_01 \
  --mesh highres.glb --reason "Upgrade hero asset"

# 5. Expand frozen Digital Twin into N collision-free Digital Cousins for policy training
scene2sim cousins --base runs/<case>/twin_r1 --out runs/<case>/cousins --count 10 --seed 20261201
```

## Installed Agent Skills (`.agents/skills/`)

- [scene2sim-agent](.agents/skills/scene2sim-agent/SKILL.md): End-to-end multi-input orchestration (ingest → build/decompose → verify → refine → cousins → export).
- [gs-to-pbr-decompose](.agents/skills/gs-to-pbr-decompose/SKILL.md): 3DGS (`.ply`/`.splat`/`.npz`) to editable PBR objects + excised 3DGS/PBR background decomposition.
- [blender-roomkit](.agents/skills/blender-roomkit/SKILL.md): Editable component modeling in Blender with explicit dimension priors and collision proxies.
- [pi3x-scene-reference](.agents/skills/pi3x-scene-reference/SKILL.md): Freezing ordered frames and consuming Pi3X camera/point-map/confidence references.
- [real2sim-local-refine](.agents/skills/real2sim-local-refine/SKILL.md): Source-image ROI error diagnosis mapped to single-part edits and cross-view regression.

## Verification Before Pushing

```bash
pytest tests/
```
Keep large 3DGS scans, datasets, renders, and model weights out of Git.
