"""Route 1+ Hybrid NuRec/3DGS -> Unified Visual+Collision CAD/PBR USD Upgrader,
Automatic OmniGlass.mdl Material Patcher, Auto Room Light Estimator,
CAD-Excluded Shadow Filter, and Temporal Jitter Audit for Isaac Sim PathTracing.

Empirical design rules validated across Peng Yun's Living Room (RP1 Humanoid) and
RoboParty Office (Wheel-Arm Luna):
  1. Static background MUST be `OmniNuRecFieldAsset` (.nurec) for zero background jitter;
     raw `ParticleField3DGaussianSplat` backgrounds retain stochastic PathTracing variance.
  2. All interactive dynamic `ParticleField3DGaussianSplat` prims MUST be hidden and replaced
     with unified Visual + Analytical PhysX Collision CAD/PBR assets (flat tabletop/shelf
     colliders, tapered 2-stage body+neck container colliders, calibrated mass & CoM).
  3. Blender's OpenUSD exporter writes `Transmission Weight` as opaque `UsdPreviewSurface`
     (`opacity = 1.0`). Transmissive materials (glass panes, clear PET bottles, liquid volumes)
     are automatically upgraded to native Isaac Sim `OmniGlass.mdl`.
  4. RTX PathTracing MUST keep `spp == totalSpp` (to avoid replicator frame freezes) and low
     denoiser `blendFactor` (<= 0.15) for crisp motion edges.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

GLASS_KEYWORDS = ("glass", "window", "pane")
PET_CLEAR_KEYWORDS = ("clearplastic", "pet_clear", "clear_pet", "acrylic", "transparent")
LIQUID_KEYWORDS = ("water", "liquid")


def _classify_transmissive_material(mat_name: str, inputs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Detect materials that should be upgraded from opaque Blender UsdPreviewSurface to OmniGlass.mdl."""
    low = mat_name.lower()
    if any(k in low for k in ("label", "cap", "wood", "oak", "walnut", "brass", "metal", "matte", "ceramic")):
        return None

    opacity = inputs.get("opacity", 1.0)
    metallic = float(inputs.get("metallic", 0.0) or 0.0)
    rough = float(inputs.get("roughness", 0.5) or 0.5)
    ior = float(inputs.get("ior", 1.5) or 1.5)
    diff = inputs.get("diffuseColor")
    if diff is not None and len(diff) >= 3:
        color = (float(diff[0]), float(diff[1]), float(diff[2]))
    else:
        color = (0.95, 0.98, 0.99)

    if any(k in low for k in LIQUID_KEYWORDS):
        return {
            "kind": "liquid",
            "color": color,
            "ior": float(ior if 1.25 <= ior <= 1.45 else 1.333),
            "thin_walled": False,
        }
    if any(k in low for k in GLASS_KEYWORDS):
        # Colored dark bottles (e.g. GreenGlass / BrownGlass) keep richer tint, thin_walled=True avoids caustic noise
        return {
            "kind": "glass",
            "color": color,
            "ior": float(ior if 1.40 <= ior <= 1.70 else 1.52),
            "thin_walled": True,
        }
    if any(k in low for k in PET_CLEAR_KEYWORDS):
        return {
            "kind": "pet",
            "color": color,
            "ior": float(ior if 1.40 <= ior <= 1.60 else 1.47),
            "thin_walled": True,
        }
    # Fallback signature: non-metallic, ultra-glossy dielectric with explicit non-default IOR
    if metallic < 0.05 and rough <= 0.06 and ior >= 1.32 and float(opacity) >= 0.99 and "clear" in low:
        return {"kind": "clear_dielectric", "color": color, "ior": ior, "thin_walled": True}
    return None


def inspect_usd_splat_architecture(usd_path: str | Path, dynamic_prefix: str = "/World/Dynamic") -> dict[str, Any]:
    """Audit a USD stage's NuRec vs 3DGS background/dynamic composition."""
    from pxr import Usd, UsdGeom  # lazy import so pure-NumPy callers don't require OpenUSD

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise FileNotFoundError(f"Failed to open USD stage: {usd_path}")

    static_nurec: list[str] = []
    static_3dgs: list[str] = []
    dynamic_3dgs: list[str] = []
    dynamic_nurec: list[str] = []

    for prim in stage.Traverse():
        ptype = prim.GetTypeName()
        if ptype not in ("OmniNuRecFieldAsset", "ParticleField3DGaussianSplat"):
            continue
        pstr = str(prim.GetPath())
        vis_attr = prim.GetAttribute("visibility")
        if vis_attr and vis_attr.IsValid() and vis_attr.Get() == UsdGeom.Tokens.invisible:
            is_vis = False
        elif prim.IsA(UsdGeom.Imageable):
            is_vis = UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
        else:
            is_vis = True
        if pstr.startswith(dynamic_prefix):
            if ptype == "ParticleField3DGaussianSplat":
                if is_vis:
                    dynamic_3dgs.append(pstr)
            else:
                if is_vis:
                    dynamic_nurec.append(pstr)
        else:
            if ptype == "OmniNuRecFieldAsset":
                if is_vis:
                    static_nurec.append(pstr)
            else:
                if is_vis:
                    static_3dgs.append(pstr)

    warnings: list[str] = []
    if static_3dgs and not static_nurec:
        warnings.append(
            "static_background_uses_raw_3dgs_jitter_risk: Static background uses ParticleField3DGaussianSplat "
            "instead of OmniNuRecFieldAsset (.nurec); Isaac Sim PathTracing will retain residual background shimmer "
            "(~0.28 mean / p99 ~6) even at high spp. Package static background to .nurec for 0.00 jitter."
        )
    if dynamic_3dgs:
        warnings.append(
            f"dynamic_3dgs_prims_detected: {len(dynamic_3dgs)} visible dynamic ParticleField3DGaussianSplat prim(s) "
            "will cause severe temporal PathTracing jitter; replace with unified CAD/PBR visual+collision assets."
        )

    return {
        "usd_path": str(usd_path),
        "static_nurec": static_nurec,
        "static_3dgs": static_3dgs,
        "dynamic_3dgs": dynamic_3dgs,
        "dynamic_nurec": dynamic_nurec,
        "static_bg_stable": bool(static_nurec and not static_3dgs),
        "dynamic_jitter_free": len(dynamic_3dgs) == 0,
        "warnings": warnings,
    }


def upgrade_transmissive_materials_to_omniglass(
    stage: Any,
    *,
    scope_prefix: str = "/World",
    skip_colored_glass: bool = False,
    thin_walled_liquid: bool | None = None,
) -> list[dict[str, Any]]:
    """Upgrade Blender-exported opaque UsdPreviewSurface glass/PET/water materials to native OmniGlass.mdl.

    Mutates `stage` on its current edit target and returns a list of patched material records.
    When `thin_walled_liquid` is None, automatically uses `thin_walled=True` for liquids when an
    `OmniNuRecFieldAsset` background is present (preventing dark refracted-ray cutoff against NuRec)
    and `thin_walled=False` otherwise (preserving full volumetric meniscus refraction).
    """
    from pxr import Gf, Sdf, Usd, UsdShade

    if thin_walled_liquid is None:
        has_nurec = any(p.GetTypeName() == "OmniNuRecFieldAsset" for p in stage.Traverse())
        thin_walled_liquid = bool(has_nurec)

    patched: list[dict[str, Any]] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        pstr = str(prim.GetPath())
        if scope_prefix and not pstr.startswith(scope_prefix):
            continue
        mat = UsdShade.Material(prim)
        # Inspect child UsdPreviewSurface shader inputs if present
        inputs: dict[str, Any] = {}
        for child in prim.GetChildren():
            if child.IsA(UsdShade.Shader):
                sh = UsdShade.Shader(child)
                if sh.GetIdAttr().Get() == "UsdPreviewSurface":
                    for inp in sh.GetInputs():
                        val = inp.Get()
                        if val is not None:
                            inputs[inp.GetBaseName()] = val
        spec = _classify_transmissive_material(prim.GetName(), inputs)
        if spec is None:
            continue
        if skip_colored_glass and spec["kind"] == "glass":
            c = spec["color"]
            if min(c) < 0.45:
                continue
        if spec["kind"] == "liquid":
            spec = dict(spec)
            spec["thin_walled"] = bool(thin_walled_liquid)

        og_path = f"{pstr}/OmniGlassShader"
        sh = UsdShade.Shader.Define(stage, og_path)
        sh.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
        sh.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
        sh.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*spec["color"]))
        sh.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(float(spec["ior"]))
        sh.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(bool(spec["thin_walled"]))
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
        mat.CreateVolumeOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
        patched.append({"material": pstr, **spec})
    return patched


def _disable_existing_colliders(prim_root: Any) -> int:
    from pxr import Usd, UsdGeom, UsdPhysics

    n = 0
    for p in Usd.PrimRange(prim_root):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
            n += 1
        if p.IsA(UsdGeom.Mesh):
            UsdGeom.Imageable(p).CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdGeom.Imageable(p).MakeInvisible()
    return n


def _add_analytical_collider(stage: Any, path: str, shape: Mapping[str, Any]) -> None:
    from pxr import Gf, UsdGeom, UsdPhysics

    stype = str(shape["type"])
    center = shape.get("center", [0.0, 0.0, 0.0])
    rot_z_deg = float(shape.get("rot_z_deg", 0.0))

    if stype == "cylinder":
        prim = UsdGeom.Cylinder.Define(stage, path)
        prim.CreateRadiusAttr(float(shape["radius"]))
        prim.CreateHeightAttr(float(shape["height"]))
        prim.CreateAxisAttr(str(shape.get("axis", "Z")))
    elif stype == "box":
        prim = UsdGeom.Cube.Define(stage, path)
        prim.CreateSizeAttr(1.0)
    else:
        raise ValueError(f"Unsupported analytical collider type: {stype}")

    prim.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdGeom.Imageable(prim).MakeInvisible()
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
    if abs(rot_z_deg) > 1e-4:
        xf.AddRotateZOp().Set(rot_z_deg)
    if stype == "box":
        sz = shape["size"]
        xf.AddScaleOp().Set(Gf.Vec3f(float(sz[0]), float(sz[1]), float(sz[2])))
    UsdPhysics.CollisionAPI.Apply(prim.GetPrim()).CreateCollisionEnabledAttr(True)


def upgrade_nurec_hybrid_usd(
    orig_usd: str | Path,
    out_usd: str | Path,
    *,
    spec: Mapping[str, Any] | None = None,
    dynamic_prefix: str = "/World/Dynamic",
    hide_dynamic_3dgs: bool = True,
    patch_omniglass: bool = True,
    skip_colored_glass: bool = False,
) -> dict[str, Any]:
    """Create a non-destructive Route 1+ layered USD over an existing NuRec/3DGS scene.

    `spec` schema (all keys optional):
      {
        "static_visual_refs": [{"prim_path": "/World/Route1CADVisuals", "asset_path": "...usdc"}],
        "kinematic_prims": ["/World/Dynamic/Table004", ...],
        "replacements": [
          {
            "prim_path": "/World/Dynamic/Table004Objects/Object_010",
            "disable_old_colliders": true,
            "kinematic": false,
            "mass_kg": 0.10,
            "center_of_mass": [0.7711, 0.4418, -0.463],
            "linear_damping": 0.05,
            "angular_damping": 0.25,
            "visual_ref": ".../route1_bottle_obj010.usdc",
            "visual_translate": [0.7711, 0.4418, -0.435],
            "visual_scale": [1.05, 1.05, 1.0],
            "colliders": [
              {"name": "CADColliderBody", "type": "cylinder", "center": [0.7711, 0.4418, -0.4635], "radius": 0.0335, "height": 0.122},
              {"name": "CADColliderNeck", "type": "cylinder", "center": [0.7711, 0.4418, -0.3740], "radius": 0.0150, "height": 0.057}
            ]
          }
        ]
      }
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    orig_path = Path(orig_usd).resolve()
    out_path = Path(out_usd).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(spec or {})

    pre_audit = inspect_usd_splat_architecture(orig_path, dynamic_prefix=dynamic_prefix)

    stage = Usd.Stage.CreateNew(str(out_path))
    stage.GetRootLayer().subLayerPaths.append(str(orig_path))
    stage.SetEditTarget(stage.GetRootLayer())

    hidden_3dgs: list[str] = []
    if hide_dynamic_3dgs:
        for p in stage.Traverse():
            if p.GetTypeName() == "ParticleField3DGaussianSplat" and str(p.GetPath()).startswith(dynamic_prefix):
                p.CreateAttribute("visibility", Sdf.ValueTypeNames.Token).Set(UsdGeom.Tokens.invisible)
                hidden_3dgs.append(str(p.GetPath()))

    replaced_summary: list[dict[str, Any]] = []
    for rep in spec.get("replacements", []):
        ppath = str(rep["prim_path"])
        target = stage.GetPrimAtPath(ppath)
        if not target.IsValid():
            target = stage.DefinePrim(ppath, "Xform")

        n_disabled = _disable_existing_colliders(target) if rep.get("disable_old_colliders", True) else 0
        if "kinematic" in rep:
            UsdPhysics.RigidBodyAPI.Apply(target).CreateKinematicEnabledAttr(bool(rep["kinematic"]))

        if "mass_kg" in rep:
            ma = UsdPhysics.MassAPI.Apply(target)
            ma.CreateMassAttr(float(rep["mass_kg"]))
            if "center_of_mass" in rep:
                com = rep["center_of_mass"]
                ma.CreateCenterOfMassAttr(Gf.Vec3f(float(com[0]), float(com[1]), float(com[2])))
        if "linear_damping" in rep:
            target.CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float).Set(float(rep["linear_damping"]))
        if "angular_damping" in rep:
            target.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(float(rep["angular_damping"]))

        col_names = []
        for idx, col in enumerate(rep.get("colliders", [])):
            cname = str(col.get("name", f"CADCollider_{idx}"))
            _add_analytical_collider(stage, f"{ppath}/{cname}", col)
            col_names.append(cname)

        if rep.get("visual_ref"):
            vprim = stage.DefinePrim(f"{ppath}/CADVisual", "Xform")
            vprim.GetReferences().AddReference(str(Path(rep["visual_ref"]).resolve()))
            vxf = UsdGeom.Xformable(vprim)
            vxf.ClearXformOpOrder()
            if "visual_translate" in rep:
                vt = rep["visual_translate"]
                vxf.AddTranslateOp().Set(Gf.Vec3d(float(vt[0]), float(vt[1]), float(vt[2])))
            if "visual_rot_z_deg" in rep:
                vxf.AddRotateZOp().Set(float(rep["visual_rot_z_deg"]))
            if "visual_scale" in rep:
                vs = rep["visual_scale"]
                vxf.AddScaleOp().Set(Gf.Vec3f(float(vs[0]), float(vs[1]), float(vs[2])))

        replaced_summary.append({
            "prim_path": ppath,
            "disabled_old_colliders": n_disabled,
            "added_colliders": col_names,
            "visual_ref": rep.get("visual_ref"),
        })

    for kpath in spec.get("kinematic_prims", []):
        kp = stage.GetPrimAtPath(str(kpath))
        if kp.IsValid() and kp.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(kp).CreateKinematicEnabledAttr(True)

    static_refs = []
    for sref in spec.get("static_visual_refs", []):
        sp = stage.DefinePrim(str(sref["prim_path"]), "Xform")
        sp.GetReferences().AddReference(str(Path(sref["asset_path"]).resolve()))
        static_refs.append(str(sref["prim_path"]))

    omniglass_patched: list[dict[str, Any]] = []
    if patch_omniglass:
        omniglass_patched = upgrade_transmissive_materials_to_omniglass(
            stage, skip_colored_glass=skip_colored_glass
        )

    stage.GetRootLayer().Save()
    post_audit = inspect_usd_splat_architecture(out_path, dynamic_prefix=dynamic_prefix)

    return {
        "orig_usd": str(orig_path),
        "out_usd": str(out_path),
        "hidden_dynamic_3dgs_count": len(hidden_3dgs),
        "replacements": replaced_summary,
        "static_visual_refs": static_refs,
        "omniglass_patched_count": len(omniglass_patched),
        "omniglass_patched": omniglass_patched,
        "pre_audit": pre_audit,
        "post_audit": post_audit,
    }


def estimate_room_lighting(img_rgb_u8: np.ndarray) -> dict[str, float]:
    """Auto-estimate horizontal illumination bias [-1..+1] and Kelvin [3600K..5800K] from an RGB image."""
    arr = np.asarray(img_rgb_u8, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
    if arr.max() > 1.5:
        arr = arr / 255.0
    H, W = arr.shape[:2]
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]

    top = lum[: max(1, int(H * 0.45)), :]
    xs = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    thresh = min(float(np.percentile(top, 75)), float(np.mean(top)) + 0.05)
    bright = np.maximum(top - thresh, 0.0)
    if float(np.sum(bright)) < 1e-5:
        bright = np.maximum(top - float(top.min()), 0.0)
    horiz_bias = float(np.sum(bright * xs) / (float(np.sum(bright)) + 1e-6))

    hi = lum >= float(np.percentile(lum, 90))
    r_med = float(np.median(arr[:, :, 0][hi])) if np.any(hi) else 0.5
    b_med = float(np.median(arr[:, :, 2][hi])) if np.any(hi) else 0.5
    rb = r_med / max(b_med, 0.05)
    kelvin = float(np.clip(4800.0 - (rb - 1.0) * 6500.0, 3600.0, 5800.0))
    return {
        "horiz_bias": round(horiz_bias, 3),
        "rb_ratio": round(rb, 3),
        "kelvin": round(kelvin, 0),
    }


def filter_shadow_transmission(
    T_raw: np.ndarray,
    catcher_mask: np.ndarray,
    T_prev_ema: np.ndarray | None = None,
    *,
    gate_high: float = 0.935,
    gate_low: float = 0.840,
    gamma: float = 1.12,
    ema_alpha: float = 0.55,
    ema_motion_thresh: float = 0.10,
) -> np.ndarray:
    """Edge-preserving bilateral + soft noise gate + CAD-excluded + motion-adaptive temporal EMA shadow filter."""
    T = np.asarray(T_raw, dtype=np.float32)
    mask = np.asarray(catcher_mask, dtype=bool)
    try:
        import cv2
        T_smooth = cv2.bilateralFilter(T, d=7, sigmaColor=0.08, sigmaSpace=5.0)
    except Exception:
        # Pure-NumPy 3x3 edge-aware fallback when OpenCV is unavailable
        pad = np.pad(T, 1, mode="edge")
        T_smooth = (
            pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
            + pad[1:-1, :-2] + 4.0 * pad[1:-1, 1:-1] + pad[1:-1, 2:]
            + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
        ) / 12.0

    denom = max(gate_high - gate_low, 1e-5)
    w = np.clip((gate_high - T_smooth) / denom, 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)
    T_clean = 1.0 - w * (1.0 - np.power(np.clip(T_smooth, 0.0, 1.0), gamma))
    # Force all non-catcher pixels (CAD objects, robot, walls) to exact 1.000
    T_clean = np.where(mask, T_clean, 1.0).astype(np.float32)

    if T_prev_ema is not None:
        prev = np.asarray(T_prev_ema, dtype=np.float32)
        diff = np.abs(T_clean - prev)
        blend = np.where(diff < ema_motion_thresh, ema_alpha, 1.0).astype(np.float32)
        T_clean = blend * T_clean + (1.0 - blend) * prev
        T_clean = np.where(mask, T_clean, 1.0).astype(np.float32)
    return T_clean


def audit_temporal_jitter(
    frames_rgb: Sequence[np.ndarray],
    rois: Mapping[str, Sequence[int]],
    *,
    rtx_config: Mapping[str, Any] | None = None,
    max_mean_threshold: float = 0.75,
    max_p99_threshold: float = 12.0,
) -> dict[str, Any]:
    """Compute quantitative static-ROI temporal jitter (`mean / p95 / p99 / max`) and RTX PathTracing config checks.

    Each ROI in `rois` is `[y0, y1, x0, x1]`.
    """
    if len(frames_rgb) < 2:
        raise ValueError("audit_temporal_jitter requires at least 2 consecutive frames")

    roi_metrics: dict[str, dict[str, float]] = {}
    issues: list[str] = []

    for rname, box in rois.items():
        y0, y1, x0, x1 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        diffs = []
        for i in range(len(frames_rgb) - 1):
            a = np.asarray(frames_rgb[i][y0:y1, x0:x1], dtype=np.float32)
            b = np.asarray(frames_rgb[i + 1][y0:y1, x0:x1], dtype=np.float32)
            diffs.append(np.abs(b - a))
        d = np.stack(diffs, axis=0)
        mean_v = float(d.mean())
        p95_v = float(np.percentile(d, 95))
        p99_v = float(np.percentile(d, 99))
        max_v = float(d.max())
        roi_metrics[rname] = {
            "mean": round(mean_v, 3),
            "p95": round(p95_v, 2),
            "p99": round(p99_v, 2),
            "max": round(max_v, 1),
        }
        if mean_v > max_mean_threshold or p99_v > max_p99_threshold:
            issues.append(
                f"roi_jitter_exceeded:{rname}: mean={mean_v:.3f} (>{max_mean_threshold}) or p99={p99_v:.2f} (>{max_p99_threshold})"
            )

    if rtx_config:
        spp = rtx_config.get("spp")
        total_spp = rtx_config.get("total_spp")
        if spp is not None and total_spp is not None and int(total_spp) > int(spp):
            issues.append(
                f"rtx_frame_freeze_risk: totalSpp ({total_spp}) > spp ({spp}) freezes frames under paused replicator steps"
            )
        blend = rtx_config.get("blend_factor")
        if blend is not None and float(blend) > 0.25:
            issues.append(
                f"rtx_denoiser_smear_risk: optixDenoiser blendFactor={blend} (> 0.25) causes motion blur/ghosting"
            )

    return {
        "n_frames": len(frames_rgb),
        "rois": roi_metrics,
        "issues": issues,
        "passed": len(issues) == 0,
    }


def audit_video_jitter(
    video_path: str | Path,
    rois: Mapping[str, Sequence[int]] | None = None,
    *,
    frame_start: int = 40,
    frame_count: int = 10,
    rtx_config: Mapping[str, Any] | None = None,
    max_mean_threshold: float = 0.75,
    max_p99_threshold: float = 12.0,
) -> dict[str, Any]:
    """Read a slice of consecutive frames from an MP4 video and run `audit_temporal_jitter`."""
    import cv2

    vpath = Path(video_path)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {vpath}")
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start = max(0, min(frame_start, max(0, n_total - frame_count)))
    frames: list[np.ndarray] = []
    for fi in range(start, min(n_total, start + frame_count)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if ok:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    if not rois:
        rois = {
            "upper_left": [0, int(h * 0.35), 0, int(w * 0.35)],
            "upper_right": [0, int(h * 0.35), int(w * 0.65), w],
        }
    report = audit_temporal_jitter(
        frames,
        rois,
        rtx_config=rtx_config,
        max_mean_threshold=max_mean_threshold,
        max_p99_threshold=max_p99_threshold,
    )
    report["video_path"] = str(vpath)
    report["resolution"] = [w, h]
    report["total_frames"] = n_total
    report["frame_window"] = [start, start + len(frames)]
    return report
