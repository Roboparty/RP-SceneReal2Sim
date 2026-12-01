# Scene2Sim

### Agent-Native Multi-Input Real-to-Sim: 3DGS to PBR Objects + Background · Multi-Modal Inputs · Digital Cousins · Sim-in-the-Loop Verification

[简体中文](README.md) | **English**

[![Python](https://img.shields.io/badge/Python-3.10--3.12-blue)](workflow/pyproject.toml) [![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE) [![Skills](https://img.shields.io/badge/Agent_Skills-5_skills-176a8a)](AGENTS.md)

**Scene2Sim** is an **Agent-Native Real-to-Sim scene reconstruction and verification toolkit** for embodied AI and robotic simulation. General coding agents (Claude Code, Codex, Antigravity) drive it through `AGENTS.md`, `.agents/skills/`, and stateless atomic `scene2sim` CLI commands, backed by deterministic headless batch execution and SHA-256 evidence gates.

> Ecosystem interoperability: Scene2Sim exports metric, Z-up `ras/scene-package/1` bundles (OpenUSD `scene.usda` + MuJoCo `scene.xml` + PBR `.glb`/`.obj`) directly consumable by [RoboRAS](https://github.com/Roboparty/RoboRAS) robot calibration packages and [RoboHome](https://github.com/Roboparty/RoboHome) whole-home workflows.

---

## Key Capabilities

### 1. Seven Input Modalities (`scene2sim ingest`)

Every input is frozen first into an immutable `input_manifest.json` with per-file SHA-256 hashes and explicit `scale_evidence`:

| Modality (`--kind`) | Typical Inputs | Scale Evidence & Route |
|---|---|---|
| **`3dgs`** | 3D Gaussian Splatting (standard `.ply`, **PlayCanvas/SuperSplat/InteriorGS quantized `3dgs_compressed.ply`**, `.splat`, `.npz`, `.json`) + optional `cameras.json` / 3D boxes / **InteriorGS `labels.json`** / semantic labels | Direct `scene2sim from-3dgs` (COLMAP `y_down` / `z_up` auto-alignment + flat-base grounding) into **editable PBR foreground objects + clean background** |
| **`single_image`** | Single RGB photo + optional dimension / web priors | Blender RoomKit component modeling + traceable web priors + local visual refinement |
| **`multi_view`** | Multi-view RGB + optional COLMAP / Pi3X / calibrated poses | Per-frame K/pose propagation through modeling, rendering, and cross-view regression |
| **`rgbd`** | Paired RGB + metric depth (`.npy` / 16-bit `.png`) + camera calibration | `rgbd_metric` scale lock |
| **`video`** | Monocular / multi-cam interaction video | Keyframe freeze + Pi3X / SfM pose reference + trajectory replay checks |
| **`measured`** | Calibration boards + physical workcell measurements JSON | Deterministic LLM-free workcell reconstruction & projection check (`scene2sim workcell`) |
| **`floorplan`** | Floorplan image / layout JSON / RoboHome scene schema | Whole-home shell & furniture interop with RoboHome |

### 2. Direct 3DGS → Editable PBR Objects + Clean Background (`scene2sim from-3dgs`)

- **Editable PBR Foreground Objects**: Automatically cleans transparent floaters/outliers, fits and aligns the dominant support plane to `+Z` (`z = 0`) via RANSAC, and decomposes foreground objects via **automatic 3D voxel clustering**, **explicit 3D bounding boxes (`--objects-spec`)**, or **per-Gaussian semantic/instance labels**. Each object is exported as a watertight glTF 2.0 `.glb` (embedded `pbrMetallicRoughness`), `.obj`/`.mtl`, convex/box collision proxy, `*_pbr.json` (with optional baked PNG albedo/roughness maps), and inertial priors (explicitly tagged `assumed`).
- **Clean Background (`--background-mode`)**:
  - `hybrid_gs` (default): Exports an **excised background-only 3DGS (`background/background.ply`)** with foreground Gaussians removed (no ghost splats when objects move) **plus** a static PBR support-surface collision mesh (`background_support.obj/.glb`).
  - `pbr_mesh`: Bakes support surface and backdrop shell into watertight PBR `.glb`/`.obj` meshes with upper-hemisphere SH0 environment lighting estimate (`lighting_estimate.json`).
  - `both`: Exports both excised `background.ply` and baked PBR background meshes.

### 3. Agent-Native Architecture (`AGENTS.md` + 5 Bundled Skills)

Aligned with modern 2026 agentic Real2Sim workflows (Real2Worlds2Real, WorldMirror, Agentic Real2Sim, Agentic RSR):
- **[AGENTS.md](AGENTS.md)**: Operating contract for coding agents (freeze inputs first, single-domain isolated edits, never fake physics acceptance).
- **`.agents/skills/`**:
  1. [scene2sim-agent](.agents/skills/scene2sim-agent/SKILL.md) — End-to-end multi-input orchestrator.
  2. [gs-to-pbr-decompose](.agents/skills/gs-to-pbr-decompose/SKILL.md) — 3DGS to PBR objects + background decomposition.
  3. [blender-roomkit](.agents/skills/blender-roomkit/SKILL.md) — Editable Blender component modeling & collision proxies.
  4. [pi3x-scene-reference](.agents/skills/pi3x-scene-reference/SKILL.md) — Frozen frame & Pi3X reference contract.
  5. [real2sim-local-refine](.agents/skills/real2sim-local-refine/SKILL.md) — Frozen ROI visual error diagnosis & cross-view regression.

### 4. Sim-in-the-Loop Verification, Isolated Refinement & Digital Cousins

- **`scene2sim sim-verify`**: Always runs CPU inter-object penetration, support contact/bounds, PBR range, asset existence, and `manifest.json` SHA-256 checks; runs MuJoCo gravity-settle physics when `mujoco` is installed (explicitly reports `skipped_engine_unavailable` otherwise). Emits actionable `issues[]` mapped to `object_id` and `stage`.
- **`scene2sim refine`**: Base-hash-locked, single-domain (`geometry` | `materials` | `physics`) edits into a fresh output directory with automatic USD/MJCF/manifest re-export.
- **`scene2sim cousins`**: Deterministically expands any frozen Digital Twin into $N$ collision-free, support-bounded **Digital Cousins** with controlled pose, PBR, mass/friction, and lighting variations linked back via upstream SHA-256 provenance.

---

## Quickstart

```bash
pip install -e ./workflow                 # Core CPU dependencies (NumPy + Pillow)
pip install -e './workflow[full,dev]'     # Full stack (MuJoCo, OpenUSD, OpenCV, SciPy, Pytest)
```

```bash
# 1. Freeze input provenance
scene2sim ingest --inputs capture.ply --out runs/demo/input_manifest.json

# 2. Decompose 3DGS -> editable PBR objects + excised 3DGS/PBR background
scene2sim from-3dgs --input capture.ply --out runs/demo/twin --background-mode hybrid_gs

# 3. Verify static geometry, support contact, PBR, manifest, and optional MuJoCo settle
scene2sim sim-verify runs/demo/twin --out runs/demo/verify.json

# 4. Isolated single-domain refinement
scene2sim refine --base runs/demo/twin --out runs/demo/twin_r1 --object obj_01 \
  --patch-json '{"snap_to_support": true}' --reason "Eliminate support gap"

# 5. Expand Digital Twin into 10 collision-free Digital Cousins
scene2sim cousins --base runs/demo/twin_r1 --out runs/demo/cousins --count 10 --seed 20261201
```

---

## Historical Benchmarks & Evidence (Preserved)

<details>
<summary>Expand historical evidence: Desk1 single-image comparison · ETH3D camera & repair · Deterministic workcell</summary>

- **Desk1 Single-Image Comparison (2026-09-30)**: Single-image + web soft dimension priors achieved 14.48 foreground / 15.37 full-image RGB MAE vs 15.68 / 16.28 (Pi3X static adaptation) and 17.75 / 22.51 (MoGe-3 static adaptation). Source-view fit only; see [full comparison](docs/research/DESK1_GPT6_PROJECT_COMPARISON_20260930.md).
- **ETH3D Camera & Repair (2026-10-03)**: [Camera interface](docs/CAMERA_OBSERVATIONS.md) · [Independent comparison](docs/research/ETH3D_WORKFLOW_COMPARISON_20261003.md) · [Repair report](docs/research/ETH3D_REPAIR_20261003.md).
- **Deterministic Workcell (2026-10-25 ~ 10-26)**: [Workcell tool](tools/workcell/README.md) · [Real-image reprojection check (0.399 / 0.394 px RMS)](examples/piper_rgb_workcell_20261026/README.md).

</details>

## License & Scope

Licensed under [Apache 2.0](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md). Auto-inferred PBR, mass, and friction priors are explicitly marked `assumed`; static verification never substitutes for real-robot validation.
