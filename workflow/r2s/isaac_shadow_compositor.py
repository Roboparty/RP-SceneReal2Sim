"""Auto-Lit, CAD-Excluded & Temporally Filtered Pass-2 Differential Shadow Compositor (v2)
for Isaac Sim Route 1+ Hybrid NuRec/3DGS + CAD/PBR scenes.

Key reliability guarantees proven across Peng Yun Living Room (RP1) and RoboParty Office (Luna):
  1. Auto-estimates room horizontal light bias and Kelvin temperature via `estimate_room_lighting`.
  2. Launches pure-Mesh PathTracing (without nurec_utils) and pumps Hydra with live `sim.step(render=True)`
     while teleporting the robot 50m below the floor to capture a 100% clean, non-black `flr_clean`.
  3. Mounts CAD dynamic furniture as opaque occluders (NOT shadow receivers) so CAD objects—which
     already receive native PathTracing shadows in Pass 1—never double-darken or flicker at edges.
  4. Applies `filter_shadow_transmission` (bilateral + soft noise gate + motion-adaptive temporal EMA).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .isaac_hybrid_upgrade import estimate_room_lighting, filter_shadow_transmission


def to_lin_lum(im_u8: np.ndarray) -> np.ndarray:
    lin = np.power(np.clip(im_u8.astype(np.float32) / 255.0, 0.0, 1.0), 2.2)
    return 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]


def composite_shadow_frame(
    beauty_rgb: np.ndarray,
    e_clean: np.ndarray,
    flr_with_rgb: np.ndarray,
    catcher_mask: np.ndarray,
    T_prev_ema: np.ndarray | None = None,
    *,
    min_transmission: float = 0.22,
    use_ema: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute filtered shadow transmission map and composite linearly onto an sRGB beauty frame."""
    e_with = to_lin_lum(flr_with_rgb)
    valid = np.asarray(catcher_mask, dtype=bool) & (e_clean > 0.012)
    T = np.ones_like(e_clean, dtype=np.float32)
    T[valid] = np.clip(e_with[valid] / np.maximum(e_clean[valid], 1e-4), min_transmission, 1.0)

    T_clean = filter_shadow_transmission(
        T,
        catcher_mask,
        T_prev_ema if use_ema else None,
    )

    H_b, W_b = beauty_rgb.shape[:2]
    if T_clean.shape != (H_b, W_b):
        try:
            import cv2
            T_up = cv2.resize(T_clean, (W_b, H_b), interpolation=cv2.INTER_LINEAR)
        except Exception:
            T_up = np.asarray(
                Image.fromarray((np.clip(T_clean, 0.0, 1.0) * 255.0).astype(np.uint8)).resize((W_b, H_b), Image.BILINEAR),
                dtype=np.float32,
            ) / 255.0
    else:
        T_up = T_clean

    beauty_lin = np.power(np.clip(beauty_rgb.astype(np.float32) / 255.0, 0.0, 1.0), 2.2)
    comp_lin = beauty_lin * T_up[:, :, None]
    comp_u8 = np.clip(np.power(np.clip(comp_lin, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
    return comp_u8, T_clean


def run_pass2_compositor(
    *,
    scene_usd: str | Path,
    robot_usd: str | Path,
    out_dir: str | Path,
    camera_eye: Sequence[float],
    camera_tgt: Sequence[float],
    camera_focal_mm: float = 12.2,
    catcher_prim_paths: Sequence[str] = ("/World/Static/GroundCollision",),
    cad_occluder_usds: Sequence[str | Path] = (),
    stride: int = 6,
    shadow_width: int = 1280,
    shadow_height: int = 720,
    spp: int = 20,
    fresh_stage_catchers: bool = False,
) -> dict[str, object]:
    """Execute full Isaac Sim Pass-2 v2 shadow compositing over `<out_dir>/beauty_frames/f_*.png`."""
    out_path = Path(out_dir)
    traj_path = out_path / "expert_trajectory.npz"
    if not traj_path.exists():
        raise FileNotFoundError(f"Missing trajectory: {traj_path}")

    traj = np.load(traj_path, allow_pickle=True)
    ts = traj["timestamps_s"]
    dof_names_traj = [str(x) for x in traj["dof_names"]]
    root_tf = (traj["root_tf_xyz_xyzw"] if "root_tf_xyz_xyzw" in traj.files else traj["root_tf"]).astype(np.float32)
    joint_pos = traj["joint_pos"].astype(np.float32)
    t0_tick = int(round(float(ts[0]) / 0.02))

    beauty_dir = out_path / "beauty_frames"
    comp_dir = out_path / "frames"
    comp_dir.mkdir(exist_ok=True)
    beauty_files = sorted(beauty_dir.glob("f_*.png"))
    if not beauty_files:
        raise FileNotFoundError(f"No beauty frames found in {beauty_dir}")

    light_est = estimate_room_lighting(np.asarray(Image.open(beauty_files[0]).convert("RGB")))

    from isaacsim import SimulationApp  # runtime-only Isaac Sim dependency

    app = SimulationApp({
        "headless": True,
        "width": int(shadow_width),
        "height": int(shadow_height),
        "multi_gpu": False,
        "extra_args": [
            "--/renderer/multiGpu/enabled=false",
            "--/rtx/materialDb/syncLoads=true",
            "--/rtx/hydra/materialSyncLoads=true",
        ],
    })
    try:
        import carb
        import omni.physics.tensors as tensors
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.core.api import SimulationContext
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils

        settings = carb.settings.get_settings()
        ctx = omni.usd.get_context()
        catcher_keywords = [Path(p).name for p in catcher_prim_paths]

        if fresh_stage_catchers:
            assert ctx.new_stage(), "Failed to create fresh stage"
            stage = ctx.get_stage()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            stage.DefinePrim("/World", "Xform")
            UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr(0.0)
            src_st = Usd.Stage.Open(str(scene_usd))
            mat_c = UsdShade.Material.Define(stage, "/World/Looks/P2V2_Catcher")
            sh_c = UsdShade.Shader.Define(stage, "/World/Looks/P2V2_Catcher/Shader")
            sh_c.CreateIdAttr("UsdPreviewSurface")
            sh_c.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.46, 0.45, 0.43))
            sh_c.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.92)
            mat_c.CreateSurfaceOutput().ConnectToSource(sh_c.ConnectableAPI(), "surface")
            for cpath in catcher_prim_paths:
                sp = src_st.GetPrimAtPath(cpath)
                if sp.IsValid():
                    sm = UsdGeom.Mesh(sp)
                    dm = UsdGeom.Mesh.Define(stage, f"/World/{Path(cpath).name}")
                    dm.CreatePointsAttr(sm.GetPointsAttr().Get())
                    dm.CreateFaceVertexCountsAttr(sm.GetFaceVertexCountsAttr().Get())
                    dm.CreateFaceVertexIndicesAttr(sm.GetFaceVertexIndicesAttr().Get())
                    UsdShade.MaterialBindingAPI.Apply(dm.GetPrim()).Bind(mat_c, UsdShade.Tokens.strongerThanDescendants)
        else:
            assert ctx.open_stage(str(scene_usd)), f"Failed to open {scene_usd}"
            stage = ctx.get_stage()
            stage.SetEditTarget(stage.GetSessionLayer())
            for p in stage.Traverse():
                if p.GetTypeName() in ("OmniNuRecFieldAsset", "ParticleField3DGaussianSplat"):
                    UsdGeom.Imageable(p).MakeInvisible()
            mat_c = UsdShade.Material.Define(stage, "/World/Looks/P2V2_Catcher")
            sh_c = UsdShade.Shader.Define(stage, "/World/Looks/P2V2_Catcher/Shader")
            sh_c.CreateIdAttr("UsdPreviewSurface")
            sh_c.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.45, 0.44, 0.42))
            sh_c.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.92)
            mat_c.CreateSurfaceOutput().ConnectToSource(sh_c.ConnectableAPI(), "surface")
            for cpath in catcher_prim_paths:
                pr = stage.GetPrimAtPath(cpath)
                if pr.IsValid():
                    UsdShade.MaterialBindingAPI.Apply(pr).Bind(mat_c, UsdShade.Tokens.strongerThanDescendants)
                    UsdGeom.Imageable(pr).MakeVisible()

        for idx_o, occ_usd in enumerate(cad_occluder_usds):
            occ = stage.DefinePrim(f"/World/P2V2_CADOccluder_{idx_o}", "Xform")
            occ.GetReferences().AddReference(str(Path(occ_usd).resolve()))

        # Auto-aimed key lighting driven by `light_est`
        dome = UsdLux.DomeLight.Define(stage, "/World/P2V2_Dome")
        dome.CreateIntensityAttr(105.0)
        key = UsdLux.RectLight.Define(stage, "/World/P2V2_AutoKey")
        key.CreateWidthAttr(1.4)
        key.CreateHeightAttr(1.0)
        key.CreateIntensityAttr(1500.0)
        key.CreateColorTemperatureAttr(float(light_est["kelvin"]))
        key.CreateEnableColorTemperatureAttr(True)
        cx = float(camera_tgt[0]) + 0.4 * float(light_est["horiz_bias"])
        cy = float(camera_tgt[1])
        cz = max(float(camera_eye[2]) + 0.85, 1.85)
        UsdGeom.Xformable(key).AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))

        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/rtpt/gaussian/skipTonemapping/enabled", False)
        for k, v in {
            "/rtx/pathtracing/spp": int(spp),
            "/rtx/pathtracing/totalSpp": int(spp),
            "/rtx/pathtracing/optixDenoiser/enabled": True,
            "/rtx/pathtracing/optixDenoiser/blendFactor": 0.0,
            "/rtx/pathtracing/maxBounces": 4,
            "/rtx/post/histogram/enabled": False,
            "/rtx/post/tonemap/op": 6,
            "/rtx/post/tonemap/filmIso": 400.0,
            "/rtx/post/tonemap/fNumber": 2.8,
            "/rtx/post/tonemap/exposureTime": 1.0 / 95.0,
            "/rtx/post/aa/op": 0,
            "/rtx/post/dlss/execMode": 2,
        }.items():
            settings.set(k, v)

        cam = UsdGeom.Camera.Define(stage, "/TaskCamera")
        cam.CreateFocalLengthAttr(float(camera_focal_mm))
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * float(shadow_height) / float(shadow_width))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
        UsdGeom.Xformable(cam).AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*camera_eye), Gf.Vec3d(*camera_tgt), Gf.Vec3d(0, 0, 1)).GetInverse()
        )

        phys_scene = stage.GetPrimAtPath("/World/PhysicsScene")
        if phys_scene and phys_scene.IsValid():
            UsdPhysics.Scene(phys_scene).CreateGravityMagnitudeAttr(0.0)
        robot_prim = stage.DefinePrim("/World/Robot", "Xform")
        robot_prim.GetReferences().AddReference(str(Path(robot_usd).resolve()))
        for _ in range(10):
            app.update()

        sim = SimulationContext(
            physics_dt=1e-5, rendering_dt=1e-5,
            physics_prim_path="/World/PhysicsScene", set_defaults=False, device="cpu",
        )
        sim.get_physics_context().enable_fabric(False)
        settings.set_bool("/physics/updateToUsd", True)
        sim.initialize_physics()
        sim.play()

        sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        sv = tensors.create_simulation_view("numpy", sid)
        roots = [str(p.GetPath()) for p in Usd.PrimRange(robot_prim) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        art = sv.create_articulation_view(roots[0])
        dof_names_sim = [str(p).split("/")[-1] for p in art.dof_paths[0]]
        idx_all = np.arange(art.count, dtype=np.int32)
        traj_map = {n: i for i, n in enumerate(dof_names_traj)}
        map_idx = [traj_map[n] for n in dof_names_sim]
        zero_vel = np.zeros((1, 6), dtype=np.float32)
        zero_jvel = np.zeros((1, len(dof_names_sim)), dtype=np.float32)

        prod = rep.create.render_product("/TaskCamera", (int(shadow_width), int(shadow_height)))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        seg = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation", init_params={"colorize": False})
        rgb.attach(prod)
        seg.attach(prod)

        # Teleport robot 50m below floor to guarantee clean non-black shadow catcher with live Hydra pump
        tf_hidden = root_tf[0:1].copy()
        tf_hidden[0, 2] = -50.0
        flr_clean = None
        for _ in range(8):
            art.set_root_transforms(tf_hidden, idx_all)
            art.set_root_velocities(zero_vel, idx_all)
            if not sim.is_playing():
                sim.play()
            sim.step(render=True)
            rep.orchestrator.step(rt_subframes=6, delta_time=0.0, pause_timeline=True)
            arr = np.asarray(rgb.get_data())[:, :, :3].copy()
            if arr.mean() > 25.0:
                flr_clean = arr
                break
        if flr_clean is None:
            raise RuntimeError("Pass-2 v2 clean catcher stayed dark (mean <= 25.0)")
        e_clean = to_lin_lum(flr_clean)

        T_prev_ema = None
        for bp in beauty_files:
            fi = int(bp.stem.split("_")[1])
            tick = (fi + 1) * stride if t0_tick == 1 else fi * stride
            idx = max(0, min(len(ts) - 1, tick - t0_tick))
            art.set_root_transforms(root_tf[idx : idx + 1], idx_all)
            art.set_root_velocities(zero_vel, idx_all)
            q_sim = joint_pos[idx, map_idx].reshape(1, -1)
            art.set_dof_positions(q_sim, idx_all)
            art.set_dof_velocities(zero_jvel, idx_all)
            art.set_dof_position_targets(q_sim, idx_all)
            if not sim.is_playing():
                sim.play()
            sim.step(render=True)
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=True)

            flr_with = np.asarray(rgb.get_data())[:, :, :3].copy()
            sd = seg.get_data()
            id_map = sd["info"]["idToLabels"]
            cids = [int(k) for k, v in id_map.items() if any(kw in str(v) for kw in catcher_keywords)]
            cmask = np.isin(sd["data"], cids)

            beauty = np.asarray(Image.open(bp).convert("RGB"))
            comp_u8, T_prev_ema = composite_shadow_frame(beauty, e_clean, flr_with, cmask, T_prev_ema, use_ema=True)
            Image.fromarray(comp_u8).save(comp_dir / bp.name)

        receipt = {
            "frames_composited": len(beauty_files),
            "light_estimate": light_est,
            "clean_catcher_mean": round(float(flr_clean.mean()), 2),
        }
        (out_path / "pass2_v2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt
    finally:
        app.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Route 1+ Pass-2 v2 Auto-Lit Filtered Shadow Compositor")
    ap.add_argument("--scene-usd", required=True)
    ap.add_argument("--robot-usd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera-eye", nargs=3, type=float, required=True)
    ap.add_argument("--camera-tgt", nargs=3, type=float, required=True)
    ap.add_argument("--focal-mm", type=float, default=12.2)
    ap.add_argument("--catcher", action="append", default=[])
    ap.add_argument("--cad-occluder", action="append", default=[])
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--spp", type=int, default=20)
    ap.add_argument("--fresh-stage-catchers", action="store_true")
    ns = ap.parse_args(argv)
    res = run_pass2_compositor(
        scene_usd=ns.scene_usd,
        robot_usd=ns.robot_usd,
        out_dir=ns.out,
        camera_eye=ns.camera_eye,
        camera_tgt=ns.camera_tgt,
        camera_focal_mm=ns.focal_mm,
        catcher_prim_paths=ns.catcher or ("/World/Static/GroundCollision",),
        cad_occluder_usds=ns.cad_occluder,
        stride=ns.stride,
        spp=ns.spp,
        fresh_stage_catchers=ns.fresh_stage_catchers,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
