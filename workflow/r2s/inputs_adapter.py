"""Unified multi-modal input ingestion and freezing for Scene2Sim.

Supports 7 input modalities normalized into a single immutable manifest
(`scene2sim/input-manifest/1`) with SHA-256 provenance and explicit scale
evidence:
  - single_image
  - multi_view
  - rgbd
  - video
  - measured
  - floorplan
  - 3dgs (.ply / .splat / .npz / .json Gaussian Splatting scenes)
"""
from __future__ import annotations

import hashlib
import json
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "scene2sim/input-manifest/1"

SUPPORTED_MODALITIES = (
    "single_image",
    "multi_view",
    "rgbd",
    "video",
    "measured",
    "floorplan",
    "3dgs",
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
GS_EXTS = {".ply", ".splat"}
DEPTH_EXTS = {".npy", ".npz", ".exr", ".pfm", ".png"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _peek_ply_header(path: Path) -> dict[str, Any]:
    """Read ASCII header of a PLY file to report vertex count & 3DGS attributes."""
    vertex_count = 0
    fmt = "unknown"
    properties: list[str] = []
    in_vertex = False
    with path.open("rb") as fh:
        for _ in range(256):
            raw = fh.readline()
            if not raw:
                break
            line = raw.decode("ascii", errors="replace").strip()
            if line.startswith("format "):
                parts = line.split()
                if len(parts) >= 2:
                    fmt = parts[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = len(parts) >= 3 and parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if parts:
                    properties.append(parts[-1])
            elif line == "end_header":
                break
    prop_set = set(properties)
    is_3dgs = {"x", "y", "z"}.issubset(prop_set) and (
        {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(prop_set)
        or {"scale_0", "scale_1", "scale_2"}.issubset(prop_set)
    )
    sh_rest_count = sum(1 for p in properties if p.startswith("f_rest_"))
    has_labels = any(p in prop_set for p in ("label", "semantic_id", "instance_id", "object_id"))
    return {
        "format": fmt,
        "vertex_count": vertex_count,
        "is_3dgs": is_3dgs,
        "sh_rest_channels": sh_rest_count,
        "has_labels": has_labels,
        "properties_count": len(properties),
    }


def _peek_splat_meta(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    return {
        "format": "antimatter15_splat",
        "vertex_count": size // 32,
        "is_3dgs": size > 0 and size % 32 == 0,
        "remainder_bytes": size % 32,
    }


def detect_modality(
    inputs: list[Path],
    *,
    explicit_kind: str | None = None,
    depth_inputs: list[Path] | None = None,
) -> str:
    if explicit_kind:
        if explicit_kind not in SUPPORTED_MODALITIES:
            raise ValueError(
                f"Unsupported modality {explicit_kind!r}; expected one of {SUPPORTED_MODALITIES}"
            )
        return explicit_kind
    if not inputs:
        raise ValueError("At least one input file is required to detect modality")
    exts = [p.suffix.lower() for p in inputs]
    if any(e in GS_EXTS for e in exts):
        return "3dgs"
    if len(inputs) == 1 and exts[0] == ".npz":
        return "3dgs"
    if any(e in VIDEO_EXTS for e in exts):
        return "video"
    if depth_inputs:
        return "rgbd"
    if all(e in IMAGE_EXTS for e in exts):
        return "single_image" if len(inputs) == 1 else "multi_view"
    if len(inputs) == 1 and exts[0] == ".json":
        try:
            payload = json.loads(inputs[0].read_text(encoding="utf-8"))
        except Exception:
            return "measured"
        if isinstance(payload, dict):
            if "gaussians" in payload or ("xyz" in payload and "f_dc" in payload):
                return "3dgs"
            if "rooms" in payload or "floorplan" in payload or "walls" in payload:
                return "floorplan"
        return "measured"
    raise ValueError(f"Unable to infer modality from inputs: {[str(p) for p in inputs]}")


def _default_scale_evidence(kind: str, has_cameras: bool, scale_meters: float | None) -> str:
    if scale_meters is not None:
        return "explicit_scale_factor"
    if kind == "measured":
        return "measured"
    if kind == "rgbd":
        return "rgbd_metric"
    if kind == "floorplan":
        return "floorplan_scale"
    if kind == "3dgs":
        return "camera_extrinsics" if has_cameras else "uncalibrated_3dgs"
    if kind in ("multi_view", "video"):
        return "camera_extrinsics" if has_cameras else "uncalibrated_visual"
    return "uncalibrated_single_view"


def _file_entry(path: Path, role: str) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input file not found: {resolved}")
    entry: dict[str, Any] = {
        "path": str(resolved),
        "name": resolved.name,
        "role": role,
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }
    ext = resolved.suffix.lower()
    if ext == ".ply":
        entry["ply_meta"] = _peek_ply_header(resolved)
    elif ext == ".splat":
        entry["splat_meta"] = _peek_splat_meta(resolved)
    elif ext in IMAGE_EXTS:
        try:
            from PIL import Image

            with Image.open(resolved) as img:
                entry["image_size"] = [int(img.width), int(img.height)]
                entry["image_mode"] = img.mode
        except Exception:
            pass
    return entry


def freeze_input_manifest(
    out_path: str | Path,
    inputs: list[str | Path],
    *,
    kind: str | None = None,
    depth_inputs: list[str | Path] | None = None,
    cameras: str | Path | None = None,
    objects_spec: str | Path | None = None,
    scale_evidence: str | None = None,
    scale_meters: float | None = None,
    up_axis: str = "Z",
    notes: str = "",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Freeze multi-modal inputs into a verified `input_manifest.json`."""
    out = Path(out_path)
    if out.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite frozen input manifest: {out}")
    if up_axis not in ("Z", "Y"):
        raise ValueError(f"up_axis must be 'Z' or 'Y', got {up_axis!r}")
    if scale_meters is not None and scale_meters <= 0:
        raise ValueError("scale_meters must be positive")

    in_paths = [Path(p) for p in inputs]
    d_paths = [Path(p) for p in (depth_inputs or [])]
    modality = detect_modality(in_paths, explicit_kind=kind, depth_inputs=d_paths)

    if modality == "rgbd" and d_paths and len(d_paths) != len(in_paths):
        raise ValueError(
            f"RGBD requires equal RGB ({len(in_paths)}) and depth ({len(d_paths)}) counts"
        )

    records = [_file_entry(p, "primary_input") for p in in_paths]
    for p in d_paths:
        records.append(_file_entry(p, "depth_input"))
    if cameras is not None:
        records.append(_file_entry(Path(cameras), "cameras"))
    if objects_spec is not None:
        records.append(_file_entry(Path(objects_spec), "objects_spec"))

    resolved_scale_evidence = scale_evidence or _default_scale_evidence(
        modality, cameras is not None, scale_meters
    )

    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modality": modality,
        "units": {"length": "m"},
        "up_axis": up_axis,
        "scale_evidence": resolved_scale_evidence,
        "scale_meters": scale_meters,
        "inputs": records,
        "notes": notes,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def validate_input_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Verify schema, modality, and SHA-256 hashes of all frozen inputs."""
    path = Path(manifest_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if doc.get("schema") != SCHEMA_VERSION:
        errors.append(f"Unexpected schema: {doc.get('schema')!r}")
    if doc.get("modality") not in SUPPORTED_MODALITIES:
        errors.append(f"Unsupported modality: {doc.get('modality')!r}")
    if doc.get("up_axis") not in ("Z", "Y"):
        errors.append(f"Invalid up_axis: {doc.get('up_axis')!r}")
    verified = 0
    for item in doc.get("inputs", []):
        p = Path(item["path"])
        if not p.is_file():
            errors.append(f"Missing input file: {p}")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != item.get("sha256"):
            errors.append(
                f"Hash drift on {p.name}: expected {item.get('sha256')}, got {actual_sha}"
            )
            continue
        verified += 1
    return {
        "valid": len(errors) == 0,
        "modality": doc.get("modality"),
        "verified_files": verified,
        "total_files": len(doc.get("inputs", [])),
        "errors": errors,
    }
