# Scene2Sim

### Agent-Native 多输入 Real-to-Sim：3DGS 转 PBR 物体＋背景 · 多种输入模态 · Digital Cousins · 仿真闭环验收

**简体中文** | [English](README_EN.md)

[![Python](https://img.shields.io/badge/Python-3.10--3.12-blue)](workflow/pyproject.toml) [![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE) [![Skills](https://img.shields.io/badge/Agent_Skills-5_skills-176a8a)](AGENTS.md)

**Scene2Sim** 是一套面向具身智能与机器人仿真的 **Agent-Native 场景 Real-to-Sim 工具箱**。它既支持 Claude Code / Codex / Antigravity 等通用 Coding Agent 通过 `AGENTS.md`、`.agents/skills/` 和原子化 `scene2sim` CLI 自主编排闭环，也保留完整的无头批处理与 SHA-256 证据门禁。

> 与生态仓库协作：Scene2Sim 导出标准 `ras/scene-package/1` 场景包（米制、Z-up、OpenUSD + MuJoCo MJCF + PBR `.glb`/`.obj`），可直接对接 [RoboRAS](https://github.com/Roboparty/RoboRAS) 的真机机器人标定包与数据生成链路，以及 [RoboHome](https://github.com/Roboparty/RoboHome) 的全屋场景格式。

---

## 核心能力

### 1. 七种输入模态统一接入（`scene2sim ingest`）

所有输入先冻结为不可篡改的 `input_manifest.json`（含逐文件 SHA-256 与显式尺度证据 `scale_evidence`），不把未标定单图伪装成米制真值：

| 输入模态 (`--kind`) | 典型数据 | 尺度证据与处理路径 |
|---|---|---|
| **`3dgs`** | 3D Gaussian Splatting（标准 `.ply`、**PlayCanvas/SuperSplat/InteriorGS 量化压缩 `3dgs_compressed.ply`**、`.splat`、`.npz`、`.json`）+ 可选 `cameras.json` / 3D 框或 **InteriorGS `labels.json`** / 语义标签 | 直接走 `scene2sim from-3dgs`（自动识别 COLMAP `y_down` / `z_up`、平底支撑补全防倾倒）拆分为 **可编辑 PBR 前景物体 + 干净背景** |
| **`single_image`** | 单张 RGB 照片 + 可选尺寸/联网先验 | Blender RoomKit 部件化建模 + 联网先验检索 + 局部视觉精修 |
| **`multi_view`** | 多视角 RGB + 可选 COLMAP / Pi3X / 标定外参 | 逐帧 K/位姿约束穿透建模、渲染与跨视角回归 |
| **`rgbd`** | 配对 RGB + 米制深度图（`.npy` / 16-bit `.png`）+ 内外参 | `rgbd_metric` 尺度冻结 |
| **`video`** | 单目/多目交互视频 | 关键帧冻结 + Pi3X / SfM 位姿参考 + 轨迹复现闭环 |
| **`measured`** | 标定板 + 实测工位尺寸 JSON | 无需 LLM 的确定性工位重建与重投影验收（`scene2sim workcell`） |
| **`floorplan`** | 户型图 / 布局 JSON / RoboHome 场景描述 | 与 RoboHome 全屋壳体及家具资产对齐导出 |

### 2. 3DGS 一键拆分为 PBR 可编辑物体 + 干净背景（`scene2sim from-3dgs`）

面向“已有 3DGS 重建，想直接进物理仿真做抓取/操作”的典型需求：

```mermaid
flowchart LR
  GS["3DGS 输入 (.ply / .splat / .npz)"] --> CL["离群/透明点清理 + RANSAC 支撑面 Z-up 对齐"]
  CL --> DEC["前景/背景拆分\n(自动支撑面聚类 | 3D 框 | 语义标签)"]
  DEC --> OBJ["可编辑 PBR 前景物体\n(.glb + .obj/.mtl + 碰撞代理 + PBR JSON/贴图)"]
  DEC --> BG["干净背景 (剔除前景无重影)\nhybrid_gs: 背景 .ply + 静态支撑面\npbr_mesh: 烘焙 PBR 支撑面与壳体\nboth: 两者同时输出"]
  OBJ --> EXP["多引擎导出\nscene.usda · scene.xml (MJCF) · manifest.json"]
  BG --> EXP
  EXP --> VER["scene2sim sim-verify\n静态穿模/贴地 + MuJoCo 重力沉降"]
  VER -->|发现问题| REF["scene2sim refine\n单域隔离修订 (geometry/materials/physics)"]
  REF --> VER
  VER -->|验证通过| COU["scene2sim cousins\nDigital Twin → N 个无穿模 Digital Cousins"]
```

- **前景 PBR 物体（高保真平滑网格 + 空间变化 PBR 贴图 + CoACD 凹体碰撞）**：
  - **平滑表面重建**：高斯密度场 Marching Cubes 重建水密平滑网格（带平底支撑补全防止局部视角扫描倾倒；无高阶依赖时自动回退纯 NumPy 体素网格）。
  - **空间变化 UV PBR 贴图烘焙**：基于 `xatlas` 无自交 UV 展开（自动回退六面盒图集）与 `cKDTree` 不透明度加权色度迁移，从 3DGS SH0 烘焙 `512×512` `albedo.png` 与 `roughness.png`，同步写入内嵌贴图的 glTF 2.0 `.glb`、`.obj`/`.mtl`、OpenUSD `UsdUVTexture` 与 MuJoCo `<texture type="2d">`。
  - **CoACD 凹体多凸包碰撞（视觉/碰撞分离）**：近凸物体自动走单凸包快速通道，凹体（空心碗、杯柄、复杂玩具/盆栽）自动走 CoACD 分解为多凸包碰撞代理（MuJoCo 中 `group="1"` 为带贴图平滑视觉网格，`group="3"` 为多凸包碰撞体）。
  - **外部高精度资产热替换（`scene2sim upgrade-asset`）**：支持将任意前景物体一键替换为 Hunyuan3D / TRELLIS / SAM3D / Blender 导出的高精度 `.glb`/`.obj`，自动按原 3DGS 世界 AABB 与支撑面缩放对齐，并重算 CoACD 碰撞与重导出 USD/MJCF/manifest。
- **干净背景（3 种模式）**：
  - `hybrid_gs`（默认）：剔除前景高斯点后的**纯背景 3DGS**（`background/background.ply`，移动物体无背景重影）+ 静态 PBR 支撑面碰撞网格（`background_support.obj/.glb`）；
  - `pbr_mesh`：全量烘焙为水密 PBR 支撑面与背景壳体网格 + 上半球 SH0 环境光照估算（`lighting_estimate.json`）；
  - `both`：同时导出纯背景 `.ply` 与烘焙 PBR 背景网格。

### 3. Agent-Native 架构：原子 CLI + 5 个标准 Agent Skills

参考 2026 年主流 Agentic Real2Sim 范式（Real2Worlds2Real / WorldMirror / Agentic Real2Sim / Agentic RSR），仓库同时提供：
- **[AGENTS.md](AGENTS.md)**：Coding Agent 统一操作契约（先冻结输入、不伪造物理通过、单域隔离修订、保留全部失败分母）；
- **`.agents/skills/` 内置 5 个即插即用技能**：
  1. [scene2sim-agent](.agents/skills/scene2sim-agent/SKILL.md)：多模态输入路由 → 重建 → 仿真验收 → 精修 → Digital Cousins 扩增总控；
  2. [gs-to-pbr-decompose](.agents/skills/gs-to-pbr-decompose/SKILL.md)：3DGS → PBR 物体 + 干净背景拆解规范；
  3. [blender-roomkit](.agents/skills/blender-roomkit/SKILL.md)：Blender 可编辑组件化房间/家具建模与碰撞代理；
  4. [pi3x-scene-reference](.agents/skills/pi3x-scene-reference/SKILL.md)：Pi3X 相机/点图/置信度参考冻结与消费；
  5. [real2sim-local-refine](.agents/skills/real2sim-local-refine/SKILL.md)：冻结源图 ROI 误差诊断 → 单部件修订 → 跨视角回归。

### 4. Digital Cousins 扩增 & Sim-in-the-Loop 验收

- **`scene2sim sim-verify`**：在纯 CPU 下必跑物体间穿模、支撑面贴地/悬空、PBR 数值合法性、资产存在性与 `manifest.json` SHA-256 校验；当环境装有 `mujoco` 时自动运行重力沉降物理检验（未安装时显式报告 `skipped_engine_unavailable`，绝不伪造物理通过），并输出按 `object_id` 与 `stage` 定位的修复建议。
- **`scene2sim refine`**：基于 `base_scene_sha256` 校验，强制单次只修改一个域（`geometry` / `materials` / `physics`）并写入新目录，自动重导出 USD / MJCF / manifest。
- **`scene2sim cousins`**：在冻结的 Digital Twin 上按固定 `seed` 生成 $N$ 个无碰撞、在支撑面内、材质/物理/光照受控扰动的 Digital Cousins，用于下游策略训练与域随机化。

---

## 快速开始

### 安装

```bash
pip install -e ./workflow                     # 核心 CPU 依赖（NumPy + Pillow），纯 NumPy 体素回退路径
pip install -e './workflow[highres]'          # 高保真路径（Marching Cubes + xatlas UV + CoACD 凹体碰撞）
pip install -e './workflow[full,dev]'         # 完整依赖（高保真 + MuJoCo / OpenUSD / OpenCV / Pytest）
```

### 1）3DGS 直接输出 PBR 物体 + 背景，并完成验收、资产替换与 Cousins 扩增

```bash
# 1. 冻结输入（记录 SHA-256、点数与尺度证据）
scene2sim ingest --inputs capture.ply --out runs/demo/input_manifest.json

# 2. 拆分为高保真 PBR 物体（平滑网格 + 512x512 UV PBR 贴图 + CoACD 凹体碰撞）+ 纯背景 3DGS
scene2sim from-3dgs \
  --input capture.ply \
  --out runs/demo/twin \
  --background-mode hybrid_gs

# 3. 静态几何/贴地/PBR/哈希 + MuJoCo 重力沉降验收
scene2sim sim-verify runs/demo/twin --out runs/demo/verify.json

# 4. 单域隔离修订（示例：将 obj_01 精确贴合支撑面）
scene2sim refine \
  --base runs/demo/twin \
  --out runs/demo/twin_r1 \
  --object obj_01 \
  --patch-json '{"snap_to_support": true}' \
  --reason "Eliminate support gap"

# 4b. 可选：将单个物体替换为 Hunyuan3D / TRELLIS / Blender 精模（自动对齐世界位姿与重算 CoACD）
scene2sim upgrade-asset \
  --base runs/demo/twin_r1 \
  --out runs/demo/twin_r2 \
  --object obj_01 \
  --mesh highres_asset.glb \
  --reason "Swap hero object with external high-res mesh"

# 5. 生成 10 个无碰撞 Digital Cousins 用于策略数据生成
scene2sim cousins --base runs/demo/twin_r1 --out runs/demo/cousins --count 10 --seed 20261201
```

### 真实公开 3DGS 基准实测（Mip-NeRF 360，MuJoCo 4.0.1 实跑）

在 5 个公开百万级真实 3DGS 扫描（4 个 `.splat` + 1 个 243 MB 原生 `.ply`，开启平滑 Marching Cubes + `xatlas` 512×512 PBR 贴图烘焙 + CoACD 凹体多凸包 + 平底补全）上实测：

| 场景 | 转换耗时 | 前景物体 | 视觉三角面 | 碰撞凸包 | 静态验收 | MuJoCo 重力沉降位移 | Digital Cousins |
|---|---:|---:|---:|---:|:---:|---:|:---:|
| `bonsai-7k-mini.splat` | 4.54 s | 1 | 11,726 | 12 | PASS | 0.00 mm | 3/3 |
| `counter-7k.splat` | 5.76 s | 4 | 17,903 | 21 | PASS | 0.07 mm | 3/3 |
| `kitchen-7k.splat` | 10.04 s | 7 | 38,682 | 37 | PASS | 2.70 mm | 3/3 |
| `room-7k.splat` | 10.18 s | 8 | 49,244 | 24 | PASS | 0.92 mm | 3/3 |
| `counter.ply` (243 MB) | 12.27 s | 8 | 39,292 | 70 | PASS | 0.04 mm | 3/3 |

> 注：以上公开扫描为无标定 COLMAP 尺度（基准中显式标注 `colmap_approx_tabletop` 并传入 `--scale 0.35 --input-up-axis colmap`）；无标注模式依赖几何连通聚类而非开放词汇语义分割，如需精确按语义拆解请传入 `--objects-spec`（兼容 InteriorGS `labels.json`）或带逐高斯 `semantic_id` 的点云。

### 2）其他输入模态

```bash
# 确定性工位重建（头部 RGB + 标定板 + 实测尺寸，无需 LLM）
scene2sim workcell --help

# 单图 / 多视角可恢复多阶段工作流（quality_v2 + Blender + 联网先验 + 铰链/柔体可选）
scene2sim workflow run <case_dir>
```

---

## 历史验证与基准对照（完整保留）

<details>
<summary>展开查看历史实验记录：Desk1 单图联网先验对照 · ETH3D 相机标定与修复 · Piper 确定性工作台</summary>

### 1. Desk1 单图对照（2026-09-30）

![Desk1 原图、原生重建与 Pi3X / MoGe-3 静态适配的实际渲染](examples/desk1_gpt6_peers_20260930/comparison_rgb_revised.jpg)

同一张图、同四个前景区域，RGB MAE 范围 0–255，越低越好：

| 实际运行条件 | 前景 RGB MAE ↓ | 全图 RGB MAE ↓ |
|---|---:|---:|
| **本项目 C：单图＋联网软尺寸先验** | **14.48** | **15.37** |
| AHa-inspired：Pi3X 单图静态适配＋RGB 背景修正 | 15.68 | 16.28 |
| Real2Gym-inspired：MoGe-3 静态适配＋RGB 背景修正 | 17.75 | 22.51 |

数字仅衡量源图贴合，不代表三维真值精度或“单图 SOTA”。完整对照见 [Desk1 对照报告](docs/research/DESK1_GPT6_PROJECT_COMPARISON_20260930.md) 与 [联网先验实验](docs/research/DESK1_WEB_COMPARISON_20260930.md)。

### 2. ETH3D 相机标定与修复（2026-10-03）
- [相机接口说明](docs/CAMERA_OBSERVATIONS.md)
- [ETH3D 独立对照](docs/research/ETH3D_WORKFLOW_COMPARISON_20261003.md)
- [几何与纹理修复报告](docs/research/ETH3D_REPAIR_20261003.md)

### 3. 确定性工作台与场景包（2026-10-25 ~ 10-26）
- [确定性工作台工具说明](tools/workcell/README.md)
- [真实图投影验收（板 A 拟合 RMS 0.399 / 0.394 px）](examples/piper_rgb_workcell_20261026/README.md)
- [Piper click_bell 工作台场景包](examples/piper_clickbell_workcell_20261025/README.md)

</details>

---

## 仓库结构

```text
AGENTS.md                       Coding Agent 操作契约
.agents/skills/                 5 个标准 Agent Skills（总控 / 3DGS->PBR / RoomKit / Pi3X / 局部精修）
workflow/
  pyproject.toml                scene2sim 包配置（提供 scene2sim / r2s CLI）
  scene2sim/                    公共 Python 入口与 CLI 门面
  r2s/
    inputs_adapter.py           7 种输入模态冻结与 SHA-256 校验
    gs_to_pbr.py                3DGS 解析、支撑面对齐、前景/背景拆分、PBR .glb/.obj、USD/MJCF 导出
    mesh_pbr.py                 Marching Cubes 平滑重建、xatlas UV 展开、512×512 PBR 烘焙、CoACD 凹体分解
    cousins.py                  Digital Twin → Digital Cousins 确定性扩增
    sim_verify.py               静态几何/支撑/PBR/哈希 + MuJoCo 重力沉降验收
    scene_refine.py             单域隔离修订与外部精模热替换（upgrade-asset）
    cli.py                      统一 scene2sim CLI
    core.py / workcell.py ...   quality_v2 多阶段 DAG、Blender 建模/渲染/动力学与工位工具
tests/                          CPU 单元测试与契约回归
docs/                           方法文档、相机接口与历史研究证据
examples/                       Desk1 / ETH3D / Workcell 示例
```

## 许可与边界

- 采用 [Apache 2.0](LICENSE) 开源许可；第三方组件与数据条款见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 已知限制与不宣称范围见 [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)。自动估算的 PBR 参数、质量与摩擦系默认标记为 `assumed`，静态检查通过不等同于真机操作成功。
