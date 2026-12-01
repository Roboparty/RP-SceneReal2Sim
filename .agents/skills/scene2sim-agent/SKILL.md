---
name: scene2sim-agent
description: End-to-end Agent-Native Real-to-Sim scene orchestrator for Scene2Sim. Handles 7 input modalities (single_image, multi_view, rgbd, video, measured, floorplan, 3dgs), 3DGS-to-PBR+background decomposition, Sim-in-the-Loop verification, isolated refinement, and Digital Cousins expansion.
---

# Scene2Sim Agent Orchestrator

Use this skill when turning real-world visual/spatial inputs into simulation-ready, editable 3D scenes (`scene.usda` + `scene.xml` + PBR `.glb`/`.obj` + `manifest.json`).

## Workflow

1. **Freeze inputs first**:
   ```sh
   scene2sim ingest --inputs <paths...> --out <run>/input_manifest.json [--kind 3dgs|single_image|multi_view|rgbd|video|measured|floorplan] [--cameras cameras.json]
   ```
   Verify explicit `scale_evidence` (never claim metric accuracy from uncalibrated monocular input).

2. **Route by input modality**:
   - **3DGS (`.ply` / `.splat` / `.npz` / `.json`)**: Use [gs-to-pbr-decompose](../gs-to-pbr-decompose/SKILL.md) and run `scene2sim from-3dgs --input <file> --out <run>/twin --background-mode hybrid_gs`.
   - **Single image / Multi-view / Video**: Compose [pi3x-scene-reference](../pi3x-scene-reference/SKILL.md) (for pose/point reference), [blender-roomkit](../blender-roomkit/SKILL.md) (for editable room/furniture parts), or `scene2sim workflow run <case>`.
   - **Measured workcell**: Run `scene2sim workcell` with measured geometry and calibration targets.
   - **Floorplan**: Ingest floorplan JSON/image or consume `RoboHome` scene outputs into the same `scene_package` contract.

3. **Sim-in-the-Loop verification**:
   ```sh
   scene2sim sim-verify <run>/twin --out <run>/verify_0.json
   ```
   Inspect `static_passed`, `dynamic_verified`, and every item in `issues[]`. Remember: `skipped_engine_unavailable` means MuJoCo was not installed, **not** that physics passed.

4. **Closed-loop isolated refinement**:
   For each actionable issue (floating object, penetration, PBR mismatch, mass outlier), run a **single-domain** edit into a **new directory**:
   ```sh
   scene2sim refine --base <run>/twin --out <run>/twin_r1 --object <id> --patch-json '<json>' --reason "<why>"
   ```
   For visual ROI diagnosis against frozen source photos, compose [real2sim-local-refine](../real2sim-local-refine/SKILL.md). Re-run `scene2sim sim-verify` after every refinement.

5. **Digital Twin → Digital Cousins expansion** (for policy training / domain randomization):
   ```sh
   scene2sim cousins --base <run>/twin_r1 --out <run>/cousins --count 10 --seed 20261201
   ```
   Each cousin carries upstream SHA-256 provenance to the frozen base Digital Twin and is directly consumable by `RoboRAS` / Isaac Sim / MuJoCo.
