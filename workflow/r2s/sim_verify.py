"""Static geometry/support + MuJoCo Sim-in-the-Loop verification for Scene2Sim.

Never conflates static CPU checks with dynamic simulator execution:
  - Always runs deterministic static geometric, support-contact, PBR, mass,
    and manifest SHA-256 checks.
  - When `run_mujoco=True` and `mujoco` is installed, loads `scene.xml` and
    steps gravity-settle physics to measure real drift, rotation, and contact
    stability.
  - When `mujoco` is not installed, explicitly marks `mujoco_settle` as
    `skipped_engine_unavailable` rather than claiming a physics pass.
  - Emits actionable `issues` mapped to `object_id` and `stage` so Coding
    Agents can close the loop with `refine`.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _box_intersection_depth(a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray) -> float:
    overlaps = np.minimum(a_max, b_max) - np.maximum(a_min, b_min)
    if np.any(overlaps <= 0.0):
        return 0.0
    return float(overlaps.min())


def _run_mujoco_settle(
    xml_path: Path,
    *,
    settle_seconds: float,
    max_settle_disp_m: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        import mujoco  # type: ignore
    except Exception:
        return (
            {
                "status": "skipped_engine_unavailable",
                "reason": "mujoco Python package not installed in current environment",
            },
            [],
        )

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    init_xpos = data.xpos.copy()
    steps = max(1, int(round(settle_seconds / float(model.opt.timestep))))
    diverged = False
    for _ in range(steps):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            diverged = True
            break

    issues: list[dict[str, Any]] = []
    body_reports: list[dict[str, Any]] = []
    max_disp = 0.0

    for bid in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        disp = float(np.linalg.norm(data.xpos[bid] - init_xpos[bid]))
        max_disp = max(max_disp, disp)
        body_reports.append({"body": bname, "displacement_m": round(disp, 5)})
        if disp > max_settle_disp_m:
            issues.append({
                "object_id": bname,
                "stage": "physics",
                "severity": "error",
                "check": "mujoco_settle",
                "metric": {"displacement_m": round(disp, 5), "limit_m": max_settle_disp_m},
                "suggested_fix": f"Adjust pose z or collision bounds for {bname}; body drifted {disp:.4f} m during gravity settle.",
            })

    if diverged:
        issues.append({
            "object_id": "__scene__",
            "stage": "physics",
            "severity": "error",
            "check": "mujoco_settle",
            "metric": {"diverged": True},
            "suggested_fix": "Check severe interpenetration or invalid inertial parameters in scene.xml.",
        })

    passed = (not diverged) and all(b["displacement_m"] <= max_settle_disp_m for b in body_reports)
    return (
        {
            "status": "passed" if passed else "failed",
            "steps": steps,
            "settle_seconds": settle_seconds,
            "diverged": diverged,
            "max_displacement_m": round(max_disp, 5),
            "bodies": body_reports,
        },
        issues,
    )


def verify_scene(
    scene_dir: str | Path,
    *,
    run_mujoco: bool = True,
    settle_seconds: float = 0.5,
    max_penetration_m: float = 0.005,
    max_float_m: float = 0.015,
    max_settle_disp_m: float = 0.03,
    out_report: str | Path | None = None,
) -> dict[str, Any]:
    """Run static geometric/PBR/manifest verification and optional MuJoCo gravity-settle."""
    root = Path(scene_dir).resolve()
    scene_path = root / "scene.json"
    if not scene_path.is_file():
        raise FileNotFoundError(f"scene.json not found in {root}")
    scene = json.loads(scene_path.read_text(encoding="utf-8"))

    issues: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}

    objects = scene.get("objects", [])
    support_map = {s["name"]: s for s in scene.get("support_surfaces", [])}

    # 1. Inter-object collision check
    max_inter_pen = 0.0
    collision_pairs: list[dict[str, Any]] = []
    for i in range(len(objects)):
        a = objects[i]
        a_min = np.asarray(a["bounds_world_min"], dtype=np.float64)
        a_max = np.asarray(a["bounds_world_max"], dtype=np.float64)
        for j in range(i + 1, len(objects)):
            b = objects[j]
            b_min = np.asarray(b["bounds_world_min"], dtype=np.float64)
            b_max = np.asarray(b["bounds_world_max"], dtype=np.float64)
            depth = _box_intersection_depth(a_min, a_max, b_min, b_max)
            if depth > max_penetration_m:
                max_inter_pen = max(max_inter_pen, depth)
                collision_pairs.append({"a": a["id"], "b": b["id"], "penetration_m": round(depth, 5)})
                issues.append({
                    "object_id": a["id"],
                    "stage": "layout",
                    "severity": "error",
                    "check": "inter_object_collision",
                    "metric": {"other": b["id"], "penetration_m": round(depth, 5), "limit_m": max_penetration_m},
                    "suggested_fix": f"Separate {a['id']} and {b['id']} by at least {depth + 0.005:.4f} m.",
                })
    checks["inter_object_collision"] = {
        "passed": len(collision_pairs) == 0,
        "max_penetration_m": round(max_inter_pen, 5),
        "pairs": collision_pairs,
    }

    # 2. Support contact & footprint bounds check
    support_errors = 0
    for obj in objects:
        sup_name = obj.get("support_surface")
        sup = support_map.get(sup_name) if sup_name else None
        if sup is None:
            continue
        z_min = float(obj["bounds_world_min"][2])
        sup_z = float(sup["height_m"])
        gap = z_min - sup_z
        if gap < -max_penetration_m:
            support_errors += 1
            issues.append({
                "object_id": obj["id"],
                "stage": "geometry",
                "severity": "error",
                "check": "support_contact",
                "metric": {"gap_m": round(gap, 5), "limit_penetration_m": -max_penetration_m},
                "suggested_fix": f"Raise {obj['id']} along +Z by {-gap:.4f} m to rest on {sup_name}.",
            })
        elif gap > max_float_m:
            support_errors += 1
            issues.append({
                "object_id": obj["id"],
                "stage": "geometry",
                "severity": "error",
                "check": "support_contact",
                "metric": {"gap_m": round(gap, 5), "limit_float_m": max_float_m},
                "suggested_fix": f"Lower {obj['id']} along -Z by {gap:.4f} m to eliminate floating gap.",
            })
        if "bounds_min" in sup and "bounds_max" in sup:
            ob_min = obj["bounds_world_min"]
            ob_max = obj["bounds_world_max"]
            if (
                ob_min[0] < sup["bounds_min"][0] - 0.05
                or ob_max[0] > sup["bounds_max"][0] + 0.05
                or ob_min[1] < sup["bounds_min"][1] - 0.05
                or ob_max[1] > sup["bounds_max"][1] + 0.05
            ):
                support_errors += 1
                issues.append({
                    "object_id": obj["id"],
                    "stage": "layout",
                    "severity": "warning",
                    "check": "support_bounds",
                    "metric": {"object_xy": [ob_min[:2], ob_max[:2]], "support_xy": [sup["bounds_min"][:2], sup["bounds_max"][:2]]},
                    "suggested_fix": f"Move {obj['id']} back inside support surface {sup_name} footprint.",
                })
    checks["support_contact"] = {"passed": support_errors == 0, "violations": support_errors}

    # 3. PBR & Asset file validity + mass sanity
    asset_errors = 0
    for obj in objects:
        pbr = obj.get("pbr", {})
        c = pbr.get("baseColorFactor", [0.5, 0.5, 0.5, 1.0])
        if len(c) != 4 or any((not math.isfinite(float(v)) or float(v) < 0.0 or float(v) > 1.0) for v in c):
            asset_errors += 1
            issues.append({
                "object_id": obj["id"],
                "stage": "materials",
                "severity": "error",
                "check": "pbr_material",
                "metric": {"baseColorFactor": c},
                "suggested_fix": f"Clamp baseColorFactor for {obj['id']} to [0, 1].",
            })
        for key in ("roughnessFactor", "metallicFactor"):
            val = float(pbr.get(key, 0.5))
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                asset_errors += 1
                issues.append({
                    "object_id": obj["id"],
                    "stage": "materials",
                    "severity": "error",
                    "check": "pbr_material",
                    "metric": {key: val},
                    "suggested_fix": f"Clamp {key} for {obj['id']} to [0, 1].",
                })
        mass = float(obj.get("physics", {}).get("mass_kg", 0.0))
        if not math.isfinite(mass) or mass <= 0.0:
            asset_errors += 1
            issues.append({
                "object_id": obj["id"],
                "stage": "physics",
                "severity": "error",
                "check": "mass_sanity",
                "metric": {"mass_kg": mass},
                "suggested_fix": f"Assign a positive finite mass_kg to {obj['id']}.",
            })
        for asset_key, rel in obj.get("assets", {}).items():
            if asset_key in ("collision_backend", "mesh_backend"):
                continue
            paths_to_check = rel if isinstance(rel, list) else ([rel] if rel else [])
            for rpath in paths_to_check:
                if not (root / rpath).is_file():
                    asset_errors += 1
                    issues.append({
                        "object_id": obj["id"],
                        "stage": "geometry",
                        "severity": "error",
                        "check": "asset_exists",
                        "metric": {"asset": asset_key, "path": rpath},
                        "suggested_fix": f"Regenerate missing asset {rpath} for {obj['id']}.",
                    })
    checks["pbr_and_assets"] = {"passed": asset_errors == 0, "violations": asset_errors}

    # 4. Manifest SHA-256 integrity check
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        drift = []
        for fentry in manifest.get("files", []):
            fp = root / fentry["path"]
            if not fp.is_file() or _sha256_file(fp) != fentry["sha256"]:
                drift.append(fentry["path"])
        checks["manifest_integrity"] = {"passed": len(drift) == 0, "drifted_files": drift}
        if drift:
            issues.append({
                "object_id": "__scene__",
                "stage": "geometry",
                "severity": "error",
                "check": "manifest_integrity",
                "metric": {"drifted_files": drift},
                "suggested_fix": "Re-export manifest.json after scene asset edits.",
            })
    else:
        checks["manifest_integrity"] = {"passed": True, "skipped": "no manifest.json"}

    # 5. Optional MuJoCo gravity-settle check
    xml_path = root / "scene.xml"
    if run_mujoco and xml_path.is_file():
        mj_check, mj_issues = _run_mujoco_settle(
            xml_path,
            settle_seconds=settle_seconds,
            max_settle_disp_m=max_settle_disp_m,
        )
        checks["mujoco_settle"] = mj_check
        issues.extend(mj_issues)
    else:
        checks["mujoco_settle"] = {
            "status": "skipped_disabled" if not run_mujoco else "skipped_no_mjcf",
        }

    static_passed = (
        checks["inter_object_collision"]["passed"]
        and checks["support_contact"]["passed"]
        and checks["pbr_and_assets"]["passed"]
        and checks["manifest_integrity"]["passed"]
    )
    mj_status = checks["mujoco_settle"].get("status")
    dynamic_verified = mj_status == "passed"
    overall_passed = static_passed and (mj_status != "failed")

    report = {
        "schema": "scene2sim/sim-verify/1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scene_dir": str(root),
        "scene_id": scene.get("id"),
        "static_passed": static_passed,
        "dynamic_verified": dynamic_verified,
        "passed": overall_passed,
        "checks": checks,
        "issues": issues,
    }
    if out_report is not None:
        rp = Path(out_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
