"""Isolated single-object refinement with base-hash locking for Scene2Sim.

Enforces evidence-bound, single-intervention edits on a Scene2Sim `scene.json`
package:
  - Verifies `base_scene_sha256` before mutating a fresh output copy (never
    mutates the base directory in place).
  - Rejects mixed geometry + material edits in the same intervention so visual
    and geometric regressions stay attributable.
  - Regenerates `scene.usda`, `scene.xml`, and `manifest.json` cleanly.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .gs_to_pbr import write_scene_mjcf, write_scene_usda

GEOMETRY_KEYS = {"position", "delta_position", "quaternion_wxyz", "dimensions_m", "snap_to_support"}
MATERIAL_KEYS = {"baseColorFactor", "roughnessFactor", "metallicFactor", "ior"}
PHYSICS_KEYS = {"mass_kg", "static_friction", "dynamic_friction", "restitution"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_object_refinement(
    base_dir: str | Path,
    out_dir: str | Path,
    *,
    object_id: str,
    patch: dict[str, Any],
    expected_base_sha256: str | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Apply one isolated geometry, material, or physics patch into a new directory."""
    base = Path(base_dir).resolve()
    out = Path(out_dir).resolve()
    if base == out:
        raise ValueError("Refinement must write to a new isolated output directory, not in place")
    base_scene_path = base / "scene.json"
    if not base_scene_path.is_file():
        raise FileNotFoundError(f"Base scene.json not found: {base_scene_path}")

    actual_sha = _sha256_file(base_scene_path)
    if expected_base_sha256 and actual_sha != expected_base_sha256:
        raise ValueError(
            f"Base scene.json hash mismatch: expected {expected_base_sha256}, got {actual_sha}"
        )

    patch_keys = set(patch.keys())
    unknown = patch_keys - (GEOMETRY_KEYS | MATERIAL_KEYS | PHYSICS_KEYS)
    if unknown:
        raise ValueError(f"Unsupported patch keys: {sorted(unknown)}")
    domains_touched = [
        name
        for name, kset in (("geometry", GEOMETRY_KEYS), ("materials", MATERIAL_KEYS), ("physics", PHYSICS_KEYS))
        if patch_keys & kset
    ]
    if len(domains_touched) != 1:
        raise ValueError(
            f"Patch must touch exactly one domain (geometry, materials, or physics); got {domains_touched}"
        )
    domain = domains_touched[0]

    scene = json.loads(base_scene_path.read_text(encoding="utf-8"))
    target = next((o for o in scene.get("objects", []) if o.get("id") == object_id), None)
    if target is None:
        raise KeyError(f"Object {object_id!r} not found in {base_scene_path}")

    if (out / "manifest.json").exists():
        raise FileExistsError(f"Output directory already contains manifest.json: {out}")
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("objects", "background"):
        src_sub = base / sub
        if src_sub.is_dir():
            shutil.copytree(src_sub, out / sub, dirs_exist_ok=True)

    updated = copy.deepcopy(scene)
    obj = next(o for o in updated["objects"] if o["id"] == object_id)
    support_map = {s["name"]: s for s in updated.get("support_surfaces", [])}

    if domain == "geometry":
        dims = list(obj["dimensions_m"])
        pos = list(obj["pose"]["position"])
        if "dimensions_m" in patch:
            dims = [float(x) for x in patch["dimensions_m"]]
            if len(dims) != 3 or any(d <= 0 for d in dims):
                raise ValueError("dimensions_m must be 3 positive numbers")
            obj["dimensions_m"] = [round(d, 5) for d in dims]
        if "position" in patch:
            pos = [float(x) for x in patch["position"]]
            if len(pos) != 3:
                raise ValueError("position must have 3 elements")
        if "delta_position" in patch:
            dp = [float(x) for x in patch["delta_position"]]
            pos = [pos[0] + dp[0], pos[1] + dp[1], pos[2] + dp[2]]
        if patch.get("snap_to_support"):
            sup = support_map.get(obj.get("support_surface", ""))
            if sup is not None:
                pos[2] = float(sup["height_m"]) + 0.5 * float(dims[2])
                obj["snapped_to_support"] = True
        if "quaternion_wxyz" in patch:
            obj["pose"]["quaternion_wxyz"] = [float(x) for x in patch["quaternion_wxyz"]]
        obj["pose"]["position"] = [round(x, 5) for x in pos]
        obj["bounds_world_min"] = [round(pos[i] - 0.5 * dims[i], 5) for i in range(3)]
        obj["bounds_world_max"] = [round(pos[i] + 0.5 * dims[i], 5) for i in range(3)]
    elif domain == "materials":
        pbr = obj.setdefault("pbr", {})
        if "baseColorFactor" in patch:
            c = [float(x) for x in patch["baseColorFactor"]]
            if len(c) == 3:
                c.append(1.0)
            if len(c) != 4 or any(v < 0.0 or v > 1.0 for v in c):
                raise ValueError("baseColorFactor values must lie in [0, 1]")
            pbr["baseColorFactor"] = [round(v, 4) for v in c]
        for k in ("roughnessFactor", "metallicFactor"):
            if k in patch:
                v = float(patch[k])
                if not (0.0 <= v <= 1.0):
                    raise ValueError(f"{k} must lie in [0, 1]")
                pbr[k] = round(v, 4)
        if "ior" in patch:
            pbr["ior"] = round(float(patch["ior"]), 3)
        pbr["provenance"] = "agent_refined"
    else:
        phys = obj.setdefault("physics", {})
        if "mass_kg" in patch:
            m = float(patch["mass_kg"])
            if m <= 0:
                raise ValueError("mass_kg must be positive")
            phys["mass_kg"] = round(m, 5)
            phys["mass_provenance"] = "agent_refined"
        for k in ("static_friction", "dynamic_friction", "restitution"):
            if k in patch:
                phys[k] = round(float(patch[k]), 4)

    updated["refinement_receipt"] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_scene_sha256": actual_sha,
        "object_id": object_id,
        "domain": domain,
        "patch": patch,
        "reason": reason,
    }
    (out / "scene.json").write_text(json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    usda_path = write_scene_usda(updated, out)
    mjcf_path = write_scene_mjcf(updated, out)

    files = []
    for p in sorted(out.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(out).as_posix()
        role = "root_usd" if rel == "scene.usda" else ("mjcf" if rel == "scene.xml" else "artifact")
        files.append({"path": rel, "sha256": _sha256_file(p), "bytes": p.stat().st_size, "role": role})

    manifest = {
        "schema": "ras/scene-package/1",
        "id": updated.get("id", "refined-scene"),
        "source": {
            "kind": updated.get("source", {}).get("kind", "procedural"),
            "inputs": [{
                "path": "base_scene.json",
                "sha256": actual_sha,
                "bytes": base_scene_path.stat().st_size,
                "role": "refinement_base",
            }],
            "scale_evidence": updated.get("source", {}).get("scale_evidence", "inherited"),
        },
        "producer": {
            "repo": "Roboparty/Scene2Sim",
            "version": "scene2sim-0.3.0",
            "command": f"scene2sim refine --object {object_id} ({domain})",
        },
        "created_at": updated["refinement_receipt"]["created_at"],
        "units": {"length": "m"},
        "up_axis": updated.get("up_axis", "Z"),
        "entry": usda_path.name,
        "files": files,
        "upstream": [{"kind": "scene", "id": updated.get("id", "base"), "manifest_sha256": actual_sha}],
        "objects": [
            {
                "name": o["id"],
                "prim_path": f"/World/Objects/{o['id']}",
                "category": o.get("category", "object"),
                "graspable": bool(o.get("graspable", True)),
                "mass_kg": o.get("physics", {}).get("mass_kg", 0.2),
                "deformable": "none",
            }
            for o in updated.get("objects", [])
        ],
        "support_surfaces": [
            {"name": s["name"], "prim_path": s["prim_path"], "height_m": s["height_m"]}
            for s in updated.get("support_surfaces", [])
        ],
        "simulators": ["isaacsim", "mujoco"],
        "status": {"accepted": False, "deployed": False},
        "notes": f"Isolated {domain} refinement on {object_id}: {reason or 'no reason supplied'}",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "out_dir": str(out),
        "object_id": object_id,
        "domain": domain,
        "base_scene_sha256": actual_sha,
        "entry_usd": str(usda_path),
        "entry_mjcf": str(mjcf_path),
        "manifest": str(out / "manifest.json"),
    }
