"""Digital Twin -> Digital Cousins deterministic expansion for Scene2Sim.

Inspired by Real2Worlds2Real (arXiv:2611.31098) and ARSTAG: expands a frozen
Digital Twin (`scene.json` + `manifest.json`) into N physically-valid variant
scenes ("Digital Cousins") without ever modifying the base Digital Twin:
  - collision-free pose randomization on each object's support surface
  - bounded PBR material randomization (albedo, roughness, metallic)
  - bounded physical-prior randomization (mass, friction)
  - lighting intensity randomization
  - self-contained `scene.json`, `scene.usda`, `scene.xml`, and `manifest.json`
    per cousin with upstream SHA-256 provenance back to the frozen base twin.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .gs_to_pbr import write_scene_mjcf, write_scene_usda


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _aabb_overlap_2d(
    pos_a: tuple[float, float],
    dims_a: tuple[float, float],
    pos_b: tuple[float, float],
    dims_b: tuple[float, float],
    clearance: float,
) -> bool:
    dx = abs(pos_a[0] - pos_b[0])
    dy = abs(pos_a[1] - pos_b[1])
    return dx < (0.5 * (dims_a[0] + dims_b[0]) + clearance) and dy < (
        0.5 * (dims_a[1] + dims_b[1]) + clearance
    )


def _euler_z_to_wxyz(yaw_rad: float) -> list[float]:
    return [round(math.cos(0.5 * yaw_rad), 6), 0.0, 0.0, round(math.sin(0.5 * yaw_rad), 6)]


def generate_digital_cousins(
    base_dir: str | Path,
    out_dir: str | Path,
    *,
    count: int = 5,
    seed: int = 20261201,
    pos_jitter_m: float = 0.06,
    yaw_jitter_deg: float = 25.0,
    min_clearance_m: float = 0.015,
    color_jitter: float = 0.12,
    roughness_jitter: float = 0.15,
    mass_scale_range: tuple[float, float] = (0.8, 1.25),
    friction_scale_range: tuple[float, float] = (0.75, 1.3),
    light_intensity_range: tuple[float, float] = (0.75, 1.3),
    max_placement_tries: int = 80,
) -> dict[str, Any]:
    """Generate `count` collision-free Digital Cousin scene packages from a base twin."""
    if count <= 0:
        raise ValueError("count must be positive")
    base = Path(base_dir).resolve()
    out = Path(out_dir).resolve()
    base_scene_path = base / "scene.json"
    base_manifest_path = base / "manifest.json"
    if not base_scene_path.is_file():
        raise FileNotFoundError(f"Base scene.json not found: {base_scene_path}")

    base_scene = json.loads(base_scene_path.read_text(encoding="utf-8"))
    base_manifest = (
        json.loads(base_manifest_path.read_text(encoding="utf-8"))
        if base_manifest_path.is_file()
        else None
    )
    base_scene_sha = _sha256_file(base_scene_path)
    base_manifest_sha = _sha256_file(base_manifest_path) if base_manifest_path.is_file() else None

    if (out / "cousins_manifest.json").exists():
        raise FileExistsError(f"Output directory already contains cousins_manifest.json: {out}")
    out.mkdir(parents=True, exist_ok=True)

    support_map = {
        s["name"]: s for s in base_scene.get("support_surfaces", [])
    }
    bg_support = base_scene.get("background", {})
    default_smin = bg_support.get("support_bounds_min", [-0.6, -0.6, 0.0])
    default_smax = bg_support.get("support_bounds_max", [0.6, 0.6, 0.0])

    rng = np.random.default_rng(seed)
    cousins_summary: list[dict[str, Any]] = []

    for idx in range(count):
        cid = f"{base_scene.get('id', 'scene')}_cousin_{idx:03d}"
        cdir = out / f"cousin_{idx:03d}"
        cdir.mkdir(parents=True, exist_ok=True)

        # Copy static geometry/background assets so each cousin is self-contained
        for sub in ("objects", "background"):
            src_sub = base / sub
            if src_sub.is_dir():
                shutil.copytree(src_sub, cdir / sub, dirs_exist_ok=True)

        cousin_scene = copy.deepcopy(base_scene)
        cousin_scene["id"] = cid
        cousin_scene["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cousin_scene["digital_cousin"] = {
            "index": idx,
            "seed": int(seed + idx),
            "base_scene_id": base_scene.get("id"),
            "base_scene_sha256": base_scene_sha,
            "base_manifest_sha256": base_manifest_sha,
        }

        # Randomize lighting
        lighting = cousin_scene.get("background", {}).get("lighting")
        light_scale = float(rng.uniform(light_intensity_range[0], light_intensity_range[1]))
        if isinstance(lighting, dict) and "key_intensity" in lighting:
            lighting["key_intensity"] = round(float(lighting["key_intensity"]) * light_scale, 4)

        placed: list[tuple[tuple[float, float], tuple[float, float]]] = []
        object_diffs: list[dict[str, Any]] = []

        for obj in cousin_scene.get("objects", []):
            dims = obj.get("dimensions_m", [0.08, 0.08, 0.08])
            orig_pos = list(obj["pose"]["position"])
            sup = support_map.get(obj.get("support_surface", ""), {})
            smin = sup.get("bounds_min", default_smin)
            smax = sup.get("bounds_max", default_smax)
            hx, hy = 0.5 * float(dims[0]), 0.5 * float(dims[1])
            lo_x, hi_x = float(smin[0]) + hx, float(smax[0]) - hx
            lo_y, hi_y = float(smin[1]) + hy, float(smax[1]) - hy

            new_xy = (float(orig_pos[0]), float(orig_pos[1]))
            placed_ok = False
            if obj.get("graspable", True) and pos_jitter_m > 0:
                for _ in range(max_placement_tries):
                    cand_x = float(orig_pos[0]) + float(rng.uniform(-pos_jitter_m, pos_jitter_m))
                    cand_y = float(orig_pos[1]) + float(rng.uniform(-pos_jitter_m, pos_jitter_m))
                    if lo_x <= hi_x:
                        cand_x = float(np.clip(cand_x, lo_x, hi_x))
                    if lo_y <= hi_y:
                        cand_y = float(np.clip(cand_y, lo_y, hi_y))
                    if not any(
                        _aabb_overlap_2d((cand_x, cand_y), (dims[0], dims[1]), p_xy, p_d, min_clearance_m)
                        for p_xy, p_d in placed
                    ):
                        new_xy = (cand_x, cand_y)
                        placed_ok = True
                        break
            placed.append((new_xy, (float(dims[0]), float(dims[1]))))

            yaw_deg = float(rng.uniform(-yaw_jitter_deg, yaw_jitter_deg)) if obj.get("graspable", True) else 0.0
            obj["pose"]["position"] = [round(new_xy[0], 5), round(new_xy[1], 5), round(float(orig_pos[2]), 5)]
            obj["pose"]["quaternion_wxyz"] = _euler_z_to_wxyz(math.radians(yaw_deg))
            obj["bounds_world_min"] = [
                round(new_xy[0] - hx, 5),
                round(new_xy[1] - hy, 5),
                round(float(orig_pos[2]) - 0.5 * float(dims[2]), 5),
            ]
            obj["bounds_world_max"] = [
                round(new_xy[0] + hx, 5),
                round(new_xy[1] + hy, 5),
                round(float(orig_pos[2]) + 0.5 * float(dims[2]), 5),
            ]

            # Perturb PBR material
            pbr = obj.get("pbr", {})
            if "baseColorFactor" in pbr:
                rgb = np.asarray(pbr["baseColorFactor"][:3], dtype=np.float64)
                rgb = np.clip(rgb + rng.uniform(-color_jitter, color_jitter, size=3), 0.02, 0.98)
                pbr["baseColorFactor"] = [round(float(rgb[0]), 4), round(float(rgb[1]), 4), round(float(rgb[2]), 4), 1.0]
            if "roughnessFactor" in pbr:
                pbr["roughnessFactor"] = round(
                    float(np.clip(float(pbr["roughnessFactor"]) + rng.uniform(-roughness_jitter, roughness_jitter), 0.05, 0.98)),
                    4,
                )

            # Perturb physics priors
            phys = obj.get("physics", {})
            m_scale = float(rng.uniform(mass_scale_range[0], mass_scale_range[1]))
            f_scale = float(rng.uniform(friction_scale_range[0], friction_scale_range[1]))
            if "mass_kg" in phys:
                phys["mass_kg"] = round(max(0.01, float(phys["mass_kg"]) * m_scale), 5)
            if "static_friction" in phys:
                phys["static_friction"] = round(float(np.clip(float(phys["static_friction"]) * f_scale, 0.1, 1.5)), 4)
            if "dynamic_friction" in phys:
                phys["dynamic_friction"] = round(float(np.clip(float(phys["dynamic_friction"]) * f_scale, 0.08, 1.4)), 4)

            object_diffs.append({
                "id": obj["id"],
                "dx_m": round(new_xy[0] - float(orig_pos[0]), 5),
                "dy_m": round(new_xy[1] - float(orig_pos[1]), 5),
                "yaw_deg": round(yaw_deg, 2),
                "placed_collision_free": placed_ok,
                "mass_scale": round(m_scale, 4),
                "friction_scale": round(f_scale, 4),
            })

        (cdir / "scene.json").write_text(json.dumps(cousin_scene, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        usda_path = write_scene_usda(cousin_scene, cdir)
        mjcf_path = write_scene_mjcf(cousin_scene, cdir)

        files = []
        for p in sorted(cdir.rglob("*")):
            if not p.is_file() or p.name == "manifest.json":
                continue
            rel = p.relative_to(cdir).as_posix()
            role = "root_usd" if rel == "scene.usda" else ("mjcf" if rel == "scene.xml" else "artifact")
            files.append({"path": rel, "sha256": _sha256_file(p), "bytes": p.stat().st_size, "role": role})

        c_manifest = {
            "schema": "ras/scene-package/1",
            "id": cid,
            "source": {
                "kind": cousin_scene.get("source", {}).get("kind", "procedural"),
                "inputs": [{
                    "path": "base_scene.json",
                    "sha256": base_scene_sha,
                    "bytes": base_scene_path.stat().st_size,
                    "role": "digital_twin_base",
                }],
                "scale_evidence": cousin_scene.get("source", {}).get("scale_evidence", "inherited_from_digital_twin"),
            },
            "producer": {
                "repo": "Roboparty/Scene2Sim",
                "version": "scene2sim-0.3.0",
                "command": "scene2sim cousins",
            },
            "created_at": cousin_scene["created_at"],
            "units": {"length": "m"},
            "up_axis": cousin_scene.get("up_axis", "Z"),
            "entry": usda_path.name,
            "files": files,
            "upstream": [
                {"kind": "scene", "id": base_scene.get("id", "base"), "manifest_sha256": base_manifest_sha or base_scene_sha}
            ],
            "objects": [
                {
                    "name": o["id"],
                    "prim_path": f"/World/Objects/{o['id']}",
                    "category": o.get("category", "object"),
                    "graspable": bool(o.get("graspable", True)),
                    "mass_kg": o.get("physics", {}).get("mass_kg", 0.2),
                    "deformable": "none",
                }
                for o in cousin_scene.get("objects", [])
            ],
            "support_surfaces": [
                {"name": s["name"], "prim_path": s["prim_path"], "height_m": s["height_m"]}
                for s in cousin_scene.get("support_surfaces", [])
            ],
            "simulators": ["isaacsim", "mujoco"],
            "status": {"accepted": False, "deployed": False},
            "notes": f"Digital Cousin #{idx} generated from base {base_scene.get('id')} (seed={seed + idx}).",
        }
        (cdir / "manifest.json").write_text(json.dumps(c_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        cousins_summary.append({
            "id": cid,
            "dir": cdir.relative_to(out).as_posix(),
            "seed": int(seed + idx),
            "light_scale": round(light_scale, 4),
            "entry_usd": usda_path.relative_to(out).as_posix(),
            "entry_mjcf": mjcf_path.relative_to(out).as_posix(),
            "manifest": (cdir / "manifest.json").relative_to(out).as_posix(),
            "object_diffs": object_diffs,
        })

    top = {
        "schema": "scene2sim/digital-cousins/1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_dir": str(base),
        "base_scene_id": base_scene.get("id"),
        "base_scene_sha256": base_scene_sha,
        "base_manifest_sha256": base_manifest_sha,
        "seed": seed,
        "count": count,
        "cousins": cousins_summary,
    }
    (out / "cousins_manifest.json").write_text(json.dumps(top, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return top
