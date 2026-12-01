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

- **前景 PBR 物体**：对每个分离出的前景物体自动生成水密表面网格（规范 glTF 2.0 `.glb` + `.obj`/`.mtl`）、碰撞代理（`*_collision.obj`）、基于 SH0 去高光中位数与材质先验估算的 PBR 参数（`baseColorFactor` / `roughnessFactor` / `metallicFactor` / `ior` / 可选烘焙贴图）以及质量/摩擦先验（显式标注 `assumed`）。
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
pip install -e ./workflow                  # 核心 CPU 依赖（NumPy + Pillow），支持 3DGS->PBR / Cousins / 静态验证
pip install -e './workflow[full,dev]'      # 完整依赖（含 MuJoCo / OpenUSD / OpenCV / SciPy / Pytest）
```

### 1）3DGS 直接输出 PBR 物体 + 背景，并完成验收与 Cousins 扩增

```bash
# 1. 冻结输入（记录 SHA-256、点数与尺度证据）
scene2sim ingest --inputs capture.ply --out runs/demo/input_manifest.json

# 2. 拆分为可编辑 PBR 物体 + 纯背景 3DGS + 支撑面碰撞（输出 .glb / .obj / .usda / scene.xml / manifest.json）
scene2sim from-3dgs \
  --input capture.ply \
  --out runs/demo/twin \
  --background-mode hybrid_gs

# 3. 静态几何/贴地/PBR/哈希 + 可选 MuJoCo 重力沉降验收
scene2sim sim-verify runs/demo/twin --out runs/demo/verify.json

# 4. 单域隔离修订（示例：将 obj_01 精确贴合支撑面）
scene2sim refine \
  --base runs/demo/twin \
  --out runs/demo/twin_r1 \
  --object obj_01 \
  --patch-json '{"snap_to_support": true}' \
  --reason "Eliminate support gap"

# 5. 生成 10 个无碰撞 Digital Cousins 用于策略数据生成
scene2sim cousins --base runs/demo/twin_r1 --out runs/demo/cousins --count 10 --seed 20261201
```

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
    cousins.py                  Digital Twin → Digital Cousins 确定性扩增
    sim_verify.py               静态几何/支撑/PBR/哈希 + MuJoCo 重力沉降验收
    scene_refine.py             单域隔离修订与重导出
    cli.py                      统一 scene2sim CLI
    core.py / workcell.py ...   quality_v2 多阶段 DAG、Blender 建模/渲染/动力学与工位工具
tests/                          CPU 单元测试与契约回归
docs/                           方法文档、相机接口与历史研究证据
examples/                       Desk1 / ETH3D / Workcell 示例
```

## 许可与边界

- 采用 [Apache 2.0](LICENSE) 开源许可；第三方组件与数据条款见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 已知限制与不宣称范围见 [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)。自动估算的 PBR 参数、质量与摩擦系默认标记为 `assumed`，静态检查通过不等同于真机操作成功。
