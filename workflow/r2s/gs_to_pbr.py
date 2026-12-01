"""3DGS-to-PBR+Background decomposition and multi-engine export for Scene2Sim.

Ingests a 3D Gaussian Splatting scene (`.ply` binary/ASCII, `.splat`, `.npz`,
or `.json`) and decomposes it into:
  1. Editable PBR foreground objects:
       - watertight surface mesh (`.glb` glTF 2.0 PBR + `.obj`/`.mtl`)
       - convex/box collision proxy (`*_collision.obj`)
       - estimated PBR material (`pbr_material.json` + optional baked PNG maps)
       - inertial / graspable / support-contact metadata
  2. Clean background representation (`hybrid_gs` | `pbr_mesh` | `both`):
       - excised background-only 3DGS (`background/background.ply`) with
         foreground object Gaussians cleanly removed (no ghost splats!)
       - static support surface mesh (`background/background_support.obj/.glb`)
       - coarse room/backdrop PBR shell (`background/background_shell.glb`)
       - estimated environment lighting (`background/lighting_estimate.json`)
  3. Multi-simulator deliverables:
       - `scene.json` (canonical editable Scene2Sim representation)
       - `scene.usda` (Z-up metric OpenUSD with UsdPreviewSurface + Physics APIs)
       - `scene.xml` (Z-up metric MuJoCo MJCF ready for Sim-in-the-Loop checks)
       - `manifest.json` (`ras/scene-package/1` schema-compliant package manifest)
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SH_C0 = 0.28209479177387814

MATERIAL_PRIORS: dict[str, dict[str, float]] = {
    "metal": {"metallic": 0.85, "roughness": 0.28, "ior": 1.5, "density": 7800.0, "mu_s": 0.35, "mu_d": 0.28, "restitution": 0.25},
    "ceramic": {"metallic": 0.0, "roughness": 0.22, "ior": 1.52, "density": 2400.0, "mu_s": 0.45, "mu_d": 0.38, "restitution": 0.20},
    "glass": {"metallic": 0.0, "roughness": 0.08, "ior": 1.52, "density": 2500.0, "mu_s": 0.35, "mu_d": 0.28, "restitution": 0.20},
    "wood": {"metallic": 0.0, "roughness": 0.62, "ior": 1.48, "density": 650.0, "mu_s": 0.55, "mu_d": 0.45, "restitution": 0.15},
    "plastic": {"metallic": 0.0, "roughness": 0.42, "ior": 1.46, "density": 1050.0, "mu_s": 0.48, "mu_d": 0.40, "restitution": 0.20},
    "fabric": {"metallic": 0.0, "roughness": 0.88, "ior": 1.38, "density": 350.0, "mu_s": 0.72, "mu_d": 0.62, "restitution": 0.05},
    "rubber": {"metallic": 0.0, "roughness": 0.75, "ior": 1.52, "density": 1150.0, "mu_s": 0.85, "mu_d": 0.75, "restitution": 0.35},
    "default": {"metallic": 0.0, "roughness": 0.55, "ior": 1.46, "density": 220.0, "mu_s": 0.58, "mu_d": 0.48, "restitution": 0.12},
}

_PLY_DTYPE_MAP = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


@dataclass
class GaussianCloud:
    xyz: np.ndarray        # (N, 3) float64 metric coordinates
    rgb: np.ndarray        # (N, 3) float64 albedo in [0, 1]
    opacity: np.ndarray    # (N,) float64 in [0, 1]
    scales: np.ndarray     # (N, 3) float64 positive radii
    rotations: np.ndarray  # (N, 4) float64 unit quaternions (w, x, y, z)
    labels: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return int(self.xyz.shape[0])

    def subset(self, mask: np.ndarray) -> "GaussianCloud":
        return GaussianCloud(
            xyz=self.xyz[mask].copy(),
            rgb=self.rgb[mask].copy(),
            opacity=self.opacity[mask].copy(),
            scales=self.scales[mask].copy(),
            rotations=self.rotations[mask].copy(),
            labels=None if self.labels is None else self.labels[mask].copy(),
            extra=dict(self.extra),
        )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _logit(p: np.ndarray) -> np.ndarray:
    p_clipped = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p_clipped / (1.0 - p_clipped))


def _normalize_quats(q: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = q / safe
    zero_mask = (norms[:, 0] <= 1e-12)
    out[zero_mask] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return out


def _extract_cloud_from_table(cols: dict[str, np.ndarray], source_format: str) -> GaussianCloud:
    if not {"x", "y", "z"}.issubset(cols):
        raise ValueError("3DGS input must contain x, y, z coordinates")
    xyz = np.column_stack([cols["x"], cols["y"], cols["z"]]).astype(np.float64)
    n = xyz.shape[0]
    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(cols):
        f_dc = np.column_stack([cols["f_dc_0"], cols["f_dc_1"], cols["f_dc_2"]]).astype(np.float64)
        rgb = np.clip(0.5 + SH_C0 * f_dc, 0.0, 1.0)
    elif {"red", "green", "blue"}.issubset(cols):
        raw = np.column_stack([cols["red"], cols["green"], cols["blue"]]).astype(np.float64)
        rgb = np.clip(raw / 255.0 if raw.max() > 1.0 else raw, 0.0, 1.0)
    else:
        rgb = np.full((n, 3), 0.6, dtype=np.float64)

    if "opacity" in cols:
        raw_op = cols["opacity"].astype(np.float64)
        # Standard 3DGS stores opacity logits (can be negative or > 1); probabilities live in [0, 1].
        if raw_op.size > 0 and (raw_op.min() < 0.0 or raw_op.max() > 1.0):
            opacity = _sigmoid(raw_op)
        else:
            opacity = np.clip(raw_op, 0.0, 1.0)
    else:
        opacity = np.ones(n, dtype=np.float64)

    if {"scale_0", "scale_1", "scale_2"}.issubset(cols):
        raw_s = np.column_stack([cols["scale_0"], cols["scale_1"], cols["scale_2"]]).astype(np.float64)
        # Standard 3DGS PLY stores log-scales (often negative).
        if raw_s.size > 0 and raw_s.min() <= 0.0:
            scales = np.exp(np.clip(raw_s, -12.0, 4.0))
        else:
            scales = np.clip(raw_s, 1e-5, 10.0)
    else:
        scales = np.full((n, 3), 0.01, dtype=np.float64)

    if {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(cols):
        rot = np.column_stack([cols["rot_0"], cols["rot_1"], cols["rot_2"], cols["rot_3"]]).astype(np.float64)
        rotations = _normalize_quats(rot)
    else:
        rotations = np.zeros((n, 4), dtype=np.float64)
        rotations[:, 0] = 1.0

    labels = None
    for key in ("label", "semantic_id", "instance_id", "object_id"):
        if key in cols:
            labels = cols[key].astype(np.int32)
            break

    return GaussianCloud(
        xyz=xyz,
        rgb=rgb,
        opacity=opacity,
        scales=scales,
        rotations=rotations,
        labels=labels,
        extra={"source_format": source_format, "raw_count": n},
    )


def _decode_compressed_ply(
    chunk_arr: np.ndarray,
    vert_arr: np.ndarray,
    chunk_props: set[str],
) -> GaussianCloud:
    """Decode PlayCanvas / SuperSplat / InteriorGS quantized `3dgs_compressed.ply`."""
    n = int(vert_arr.shape[0])
    if n == 0:
        return GaussianCloud(
            xyz=np.zeros((0, 3)), rgb=np.zeros((0, 3)), opacity=np.zeros(0),
            scales=np.zeros((0, 3)), rotations=np.zeros((0, 4)),
            extra={"source_format": "ply_compressed_playcanvas", "raw_count": 0},
        )
    cidx = np.minimum(np.arange(n, dtype=np.int64) // 256, len(chunk_arr) - 1)
    ch = chunk_arr[cidx]

    # Packed position: 11-bit X, 10-bit Y, 11-bit Z
    pp = vert_arr["packed_position"].astype(np.uint32)
    px = ((pp >> 21) & 0x7FF).astype(np.float64) / 2047.0
    py = ((pp >> 11) & 0x3FF).astype(np.float64) / 1023.0
    pz = (pp & 0x7FF).astype(np.float64) / 2047.0
    xyz = np.column_stack([
        ch["min_x"] + px * (ch["max_x"] - ch["min_x"]),
        ch["min_y"] + py * (ch["max_y"] - ch["min_y"]),
        ch["min_z"] + pz * (ch["max_z"] - ch["min_z"]),
    ]).astype(np.float64)

    # Packed log-scale: 11-bit sx, 10-bit sy, 11-bit sz
    ps = vert_arr["packed_scale"].astype(np.uint32)
    sx = ((ps >> 21) & 0x7FF).astype(np.float64) / 2047.0
    sy = ((ps >> 11) & 0x3FF).astype(np.float64) / 1023.0
    sz = (ps & 0x7FF).astype(np.float64) / 2047.0
    log_s = np.column_stack([
        ch["min_scale_x"] + sx * (ch["max_scale_x"] - ch["min_scale_x"]),
        ch["min_scale_y"] + sy * (ch["max_scale_y"] - ch["min_scale_y"]),
        ch["min_scale_z"] + sz * (ch["max_scale_z"] - ch["min_scale_z"]),
    ]).astype(np.float64)
    scales = np.exp(np.clip(log_s, -12.0, 4.0))

    # Packed RGBA color: 8-bit R, G, B, A
    pc = vert_arr["packed_color"].astype(np.uint32)
    cr = ((pc >> 24) & 0xFF).astype(np.float64) / 255.0
    cg = ((pc >> 16) & 0xFF).astype(np.float64) / 255.0
    cb = ((pc >> 8) & 0xFF).astype(np.float64) / 255.0
    ca = (pc & 0xFF).astype(np.float64) / 255.0
    if {"min_r", "min_g", "min_b", "max_r", "max_g", "max_b"}.issubset(chunk_props):
        rgb = np.column_stack([
            ch["min_r"] + cr * (ch["max_r"] - ch["min_r"]),
            ch["min_g"] + cg * (ch["max_g"] - ch["min_g"]),
            ch["min_b"] + cb * (ch["max_b"] - ch["min_b"]),
        ]).astype(np.float64)
        rgb = np.clip(rgb, 0.0, 1.0)
    else:
        rgb = np.column_stack([cr, cg, cb])
    opacity = np.clip(ca, 0.0, 1.0)

    # Packed smallest-three unit quaternion: 2-bit largest index + 3x10-bit signed components
    pr = vert_arr["packed_rotation"].astype(np.uint32)
    largest = (pr >> 30) & 0x3
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    c0 = (((pr >> 20) & 0x3FF).astype(np.float64) / 1023.0 * 2.0 - 1.0) * inv_sqrt2
    c1 = (((pr >> 10) & 0x3FF).astype(np.float64) / 1023.0 * 2.0 - 1.0) * inv_sqrt2
    c2 = ((pr & 0x3FF).astype(np.float64) / 1023.0 * 2.0 - 1.0) * inv_sqrt2
    w_rem = np.sqrt(np.clip(1.0 - (c0 * c0 + c1 * c1 + c2 * c2), 0.0, 1.0))
    quats = np.zeros((n, 4), dtype=np.float64)
    for k in range(4):
        m = largest == k
        if not np.any(m):
            continue
        slots = [j for j in range(4) if j != k]
        quats[m, k] = w_rem[m]
        quats[m, slots[0]] = c0[m]
        quats[m, slots[1]] = c1[m]
        quats[m, slots[2]] = c2[m]
    quats = _normalize_quats(quats)

    return GaussianCloud(
        xyz=xyz, rgb=rgb, opacity=opacity, scales=scales, rotations=quats,
        extra={"source_format": "ply_compressed_playcanvas", "raw_count": n, "chunks": int(len(chunk_arr))},
    )


def load_3dgs(path: str | Path) -> GaussianCloud:
    """Load 3DGS from binary/ASCII `.ply`, PlayCanvas compressed `.ply`, `.splat`, `.npz`, or `.json`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"3DGS input not found: {p}")
    ext = p.suffix.lower()

    if ext == ".ply":
        with p.open("rb") as fh:
            fmt = None
            elements: list[tuple[str, int, list[tuple[str, str]]]] = []
            while True:
                line_bytes = fh.readline()
                if not line_bytes:
                    raise ValueError(f"Malformed PLY header (missing end_header): {p}")
                line = line_bytes.decode("ascii", errors="strict").strip()
                if line.startswith("format "):
                    fmt = line.split()[1]
                elif line.startswith("element "):
                    parts = line.split()
                    if len(parts) >= 3:
                        elements.append((parts[1], int(parts[2]), []))
                elif line.startswith("property ") and elements:
                    parts = line.split()
                    if len(parts) == 3 and parts[1] != "list":
                        elements[-1][2].append((parts[2], parts[1]))
                elif line == "end_header":
                    break

            elem_names = {e[0] for e in elements}
            # Detect PlayCanvas / SuperSplat / InteriorGS compressed 3DGS PLY
            if fmt == "binary_little_endian" and "chunk" in elem_names and "vertex" in elem_names:
                parsed: dict[str, tuple[np.ndarray, set[str]]] = {}
                for ename, ecount, eprops in elements:
                    dt = np.dtype([(name, "<" + _PLY_DTYPE_MAP[ptype]) for name, ptype in eprops])
                    arr = np.frombuffer(fh.read(ecount * dt.itemsize), dtype=dt, count=ecount)
                    parsed[ename] = (arr, {name for name, _ in eprops})
                vert_arr, vert_props = parsed["vertex"]
                if {"packed_position", "packed_rotation", "packed_scale", "packed_color"}.issubset(vert_props):
                    chunk_arr, chunk_props = parsed["chunk"]
                    return _decode_compressed_ply(chunk_arr, vert_arr, chunk_props)

            # Standard vertex PLY
            vertex_count = 0
            props: list[tuple[str, str]] = []
            for ename, ecount, eprops in elements:
                if ename == "vertex":
                    vertex_count = ecount
                    props = eprops
                    break
            if fmt == "binary_little_endian":
                # Skip any non-vertex elements preceding vertex
                for ename, ecount, eprops in elements:
                    dt = np.dtype([(name, "<" + _PLY_DTYPE_MAP[ptype]) for name, ptype in eprops])
                    raw_block = fh.read(ecount * dt.itemsize)
                    if ename == "vertex":
                        arr = np.frombuffer(raw_block, dtype=dt, count=ecount)
                        cols = {name: np.asarray(arr[name]) for name, _ in eprops}
                        break
            elif fmt == "ascii":
                rows = []
                for _ in range(vertex_count):
                    row_line = fh.readline().decode("ascii").strip()
                    if not row_line:
                        break
                    rows.append([float(v) for v in row_line.split()[: len(props)]])
                mat = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, len(props)))
                cols = {name: mat[:, idx] for idx, (name, _) in enumerate(props)}
            else:
                raise ValueError(f"Unsupported PLY format: {fmt!r}")
        return _extract_cloud_from_table(cols, f"ply_{fmt}")

    if ext == ".splat":
        raw = p.read_bytes()
        if len(raw) % 32 != 0:
            raise ValueError(f"Invalid .splat byte length ({len(raw)} not divisible by 32)")
        n = len(raw) // 32
        dt = np.dtype([
            ("pos", "<3f4"),
            ("scale", "<3f4"),
            ("rgba", "4u1"),
            ("rot", "4u1"),
        ])
        arr = np.frombuffer(raw, dtype=dt, count=n)
        xyz = arr["pos"].astype(np.float64)
        scales = np.clip(arr["scale"].astype(np.float64), 1e-5, 10.0)
        rgb = arr["rgba"][:, :3].astype(np.float64) / 255.0
        opacity = arr["rgba"][:, 3].astype(np.float64) / 255.0
        rot = (arr["rot"].astype(np.float64) - 128.0) / 128.0
        return GaussianCloud(
            xyz=xyz, rgb=rgb, opacity=opacity, scales=scales,
            rotations=_normalize_quats(rot),
            extra={"source_format": "splat", "raw_count": n},
        )

    if ext == ".npz":
        data = np.load(p, allow_pickle=False)
        xyz = np.asarray(data["xyz"], dtype=np.float64)
        n = xyz.shape[0]
        if "rgb" in data:
            rgb = np.clip(np.asarray(data["rgb"], dtype=np.float64), 0.0, 1.0)
        elif "f_dc" in data:
            rgb = np.clip(0.5 + SH_C0 * np.asarray(data["f_dc"], dtype=np.float64), 0.0, 1.0)
        else:
            rgb = np.full((n, 3), 0.6, dtype=np.float64)
        opacity = (
            np.clip(np.asarray(data["opacity"], dtype=np.float64), 0.0, 1.0)
            if "opacity" in data
            else np.ones(n, dtype=np.float64)
        )
        scales = (
            np.clip(np.asarray(data["scales"], dtype=np.float64), 1e-5, 10.0)
            if "scales" in data
            else np.full((n, 3), 0.01, dtype=np.float64)
        )
        rot = (
            _normalize_quats(np.asarray(data["rotations"], dtype=np.float64))
            if "rotations" in data
            else np.column_stack([np.ones(n), np.zeros((n, 3))])
        )
        labels = np.asarray(data["labels"], dtype=np.int32) if "labels" in data else None
        return GaussianCloud(
            xyz=xyz, rgb=rgb, opacity=opacity, scales=scales, rotations=rot, labels=labels,
            extra={"source_format": "npz", "raw_count": n},
        )

    if ext == ".json":
        doc = json.loads(p.read_text(encoding="utf-8"))
        xyz = np.asarray(doc["xyz"], dtype=np.float64)
        n = xyz.shape[0]
        rgb = np.clip(np.asarray(doc.get("rgb", np.full((n, 3), 0.6)), dtype=np.float64), 0.0, 1.0)
        opacity = np.clip(np.asarray(doc.get("opacity", np.ones(n)), dtype=np.float64), 0.0, 1.0)
        scales = np.clip(np.asarray(doc.get("scales", np.full((n, 3), 0.01)), dtype=np.float64), 1e-5, 10.0)
        rot = _normalize_quats(
            np.asarray(doc.get("rotations", np.column_stack([np.ones(n), np.zeros((n, 3))])), dtype=np.float64)
        )
        labels = np.asarray(doc["labels"], dtype=np.int32) if "labels" in doc else None
        return GaussianCloud(
            xyz=xyz, rgb=rgb, opacity=opacity, scales=scales, rotations=rot, labels=labels,
            extra={"source_format": "json", "raw_count": n},
        )

    raise ValueError(f"Unsupported 3DGS extension: {ext!r}")


def save_3dgs_ply(path: str | Path, cloud: GaussianCloud) -> Path:
    """Write a standard binary little-endian 3DGS `.ply` file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = cloud.count
    f_dc = (np.clip(cloud.rgb, 0.0, 1.0) - 0.5) / SH_C0
    op_logit = _logit(cloud.opacity)
    log_scale = np.log(np.clip(cloud.scales, 1e-6, 10.0))
    rots = _normalize_quats(cloud.rotations)

    fields = [
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
    ]
    if cloud.labels is not None:
        fields.append(("label", "<i4"))

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
    ]
    for name, code in fields:
        ptype = "int" if code.endswith("i4") else "float"
        header_lines.append(f"property {ptype} {name}")
    header_lines.append("end_header\n")

    dt = np.dtype(fields)
    buf = np.zeros(n, dtype=dt)
    if n > 0:
        buf["x"], buf["y"], buf["z"] = cloud.xyz[:, 0], cloud.xyz[:, 1], cloud.xyz[:, 2]
        buf["f_dc_0"], buf["f_dc_1"], buf["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
        buf["opacity"] = op_logit
        buf["scale_0"], buf["scale_1"], buf["scale_2"] = log_scale[:, 0], log_scale[:, 1], log_scale[:, 2]
        buf["rot_0"], buf["rot_1"], buf["rot_2"], buf["rot_3"] = rots[:, 0], rots[:, 1], rots[:, 2], rots[:, 3]
        if cloud.labels is not None:
            buf["label"] = cloud.labels.astype(np.int32)

    with out.open("wb") as fh:
        fh.write("\n".join(header_lines).encode("ascii"))
        fh.write(buf.tobytes())
    return out


def clean_gaussians(
    cloud: GaussianCloud,
    *,
    min_opacity: float = 0.1,
    max_scale: float | None = None,
    outlier_sigma: float = 4.5,
) -> tuple[GaussianCloud, dict[str, Any]]:
    """Filter low-opacity floaters, oversized splats, and extreme spatial outliers."""
    n = cloud.count
    if n == 0:
        return cloud, {"raw_count": 0, "kept_count": 0, "removed_opacity": 0, "removed_scale": 0, "removed_outlier": 0}

    mask = np.isfinite(cloud.xyz).all(axis=1)
    op_mask = cloud.opacity >= min_opacity
    removed_op = int(np.sum(mask & ~op_mask))
    mask &= op_mask

    removed_scale = 0
    if max_scale is not None:
        sc_mask = cloud.scales.max(axis=1) <= max_scale
        removed_scale = int(np.sum(mask & ~sc_mask))
        mask &= sc_mask

    removed_outlier = 0
    if outlier_sigma > 0 and np.sum(mask) >= 16:
        pts = cloud.xyz[mask]
        med = np.median(pts, axis=0)
        dist = np.linalg.norm(pts - med, axis=1)
        med_d = float(np.median(dist))
        mad = float(np.median(np.abs(dist - med_d))) + 1e-6
        thresh = med_d + outlier_sigma * 1.4826 * mad
        sub_keep = dist <= max(thresh, 0.25)
        full_idx = np.flatnonzero(mask)
        removed_outlier = int(np.sum(~sub_keep))
        mask[full_idx[~sub_keep]] = False

    cleaned = cloud.subset(mask)
    stats = {
        "raw_count": n,
        "kept_count": cleaned.count,
        "removed_opacity": removed_op,
        "removed_scale": removed_scale,
        "removed_outlier": removed_outlier,
    }
    return cleaned, stats


def fit_support_plane_ransac(
    xyz: np.ndarray,
    *,
    up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0),
    distance_threshold: float = 0.015,
    iterations: int = 300,
    seed: int = 42,
    max_sample_points: int = 25000,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit dominant horizontal support plane n·x + d = 0 via deterministic RANSAC.

    Subsamples deterministically up to `max_sample_points` during candidate search
    so million-Gaussian scans finish in <0.2s, then refines on full inliers.
    """
    n_pts = xyz.shape[0]
    up = np.asarray(up_hint, dtype=np.float64)
    up /= np.linalg.norm(up) + 1e-12
    if n_pts < 3:
        return up, 0.0, np.ones(n_pts, dtype=bool)

    rng = np.random.default_rng(seed)
    if n_pts > max_sample_points:
        sub_idx = rng.choice(n_pts, size=max_sample_points, replace=False)
        pts_s = xyz[sub_idx]
    else:
        pts_s = xyz
    ns = pts_s.shape[0]

    best_normal = up.copy()
    best_d = -float(np.percentile(pts_s @ up, 15))
    best_count = -1

    # Test axis-aligned percentile planes across the lower-to-mid height range (tables often sit at 10-50%)
    proj = pts_s @ up
    for pct in (5.0, 10.0, 20.0, 30.0, 40.0, 50.0):
        d_cand = -float(np.percentile(proj, pct))
        cnt = int(np.sum(np.abs(proj + d_cand) <= distance_threshold))
        if cnt > best_count:
            best_count = cnt
            best_normal = up.copy()
            best_d = d_cand

    for _ in range(iterations):
        idx = rng.choice(ns, size=3, replace=False)
        p0, p1, p2 = pts_s[idx[0]], pts_s[idx[1]], pts_s[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-8:
            continue
        normal /= norm_len
        if float(np.dot(normal, up)) < 0.0:
            normal = -normal
        if float(np.dot(normal, up)) < 0.82:
            continue
        d = -float(np.dot(normal, p0))
        cnt = int(np.sum(np.abs(pts_s @ normal + d) <= distance_threshold))
        if cnt > best_count:
            best_count = cnt
            best_normal = normal
            best_d = d

    # Refine normal & offset via SVD on full (or capped) inliers
    full_inliers = np.abs(xyz @ best_normal + best_d) <= distance_threshold
    if int(np.sum(full_inliers)) >= 3:
        inlier_pts = xyz[full_inliers]
        if inlier_pts.shape[0] > 50000:
            inlier_pts = inlier_pts[rng.choice(inlier_pts.shape[0], size=50000, replace=False)]
        centroid = inlier_pts.mean(axis=0)
        centered = inlier_pts - centroid
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        refined_normal = vt[-1]
        if float(np.dot(refined_normal, up)) < 0.0:
            refined_normal = -refined_normal
        refined_normal /= np.linalg.norm(refined_normal) + 1e-12
        refined_d = -float(np.dot(refined_normal, centroid))
        best_normal = refined_normal
        best_d = refined_d
        full_inliers = np.abs(xyz @ best_normal + best_d) <= distance_threshold

    return best_normal, best_d, full_inliers


def _auto_select_up_hint(
    xyz: np.ndarray,
    *,
    distance_threshold: float = 0.015,
    seed: int = 42,
) -> tuple[str, tuple[float, float, float]]:
    """Detect whether a 3DGS scan is Z-up (Blender/Isaac/MuJoCo) or Y-up/Y-down (COLMAP/glTF)."""
    rng = np.random.default_rng(seed)
    pts = xyz[rng.choice(xyz.shape[0], size=min(xyz.shape[0], 20000), replace=False)] if xyz.shape[0] > 20000 else xyz
    # Compare planar support density along Z-axis vs Y-axis
    best_axis = "z"
    best_score = -1.0
    best_vec = (0.0, 0.0, 1.0)
    for label, vec in (("z", (0.0, 0.0, 1.0)), ("-y", (0.0, -1.0, 0.0)), ("y", (0.0, 1.0, 0.0))):
        normal, d, inl = fit_support_plane_ransac(
            pts, up_hint=vec, distance_threshold=distance_threshold, iterations=120, seed=seed
        )
        inlier_ratio = float(np.mean(inl))
        signed = pts @ normal + d
        above_near = float(np.mean((signed > distance_threshold) & (signed < 1.5)))
        below_near = float(np.mean((signed < -distance_threshold) & (signed > -1.5)))
        # Support planes sit underneath foreground objects (more mass immediately above than below)
        above_bonus = 1.15 if above_near >= below_near else 0.75
        # Slight tie-breaker favoring Z-up when planar density is essentially identical
        tie_bias = 1.02 if label == "z" else 1.0
        score = inlier_ratio * above_bonus * tie_bias
        if score > best_score:
            best_score = score
            best_axis = label
            best_vec = vec
    return best_axis, best_vec


def _rotation_align_to_z(normal: np.ndarray) -> np.ndarray:
    """Compute 3x3 rotation matrix aligning unit vector `normal` to +Z."""
    n = normal / (np.linalg.norm(normal) + 1e-12)
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = float(np.dot(n, z))
    if c > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(n, z)
    s = float(np.linalg.norm(v))
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _largest_2d_component_mask(xy: np.ndarray, cell_size: float = 0.06) -> np.ndarray:
    """Return boolean mask of the largest 8-connected 2D cluster in XY (vectorized)."""
    n = xy.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    coords = np.floor(xy / cell_size).astype(np.int64)
    uniq, inv, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    cell_to_uid = {(int(c[0]), int(c[1])): i for i, c in enumerate(uniq)}
    visited = np.zeros(len(uniq), dtype=bool)
    best_uids: list[int] = []
    best_total = -1
    nbs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for uid in range(len(uniq)):
        if visited[uid]:
            continue
        q = collections.deque([uid])
        visited[uid] = True
        comp: list[int] = []
        total = 0
        while q:
            cur = q.popleft()
            comp.append(cur)
            total += int(counts[cur])
            cx, cy = int(uniq[cur, 0]), int(uniq[cur, 1])
            for dx, dy in nbs:
                nb_uid = cell_to_uid.get((cx + dx, cy + dy))
                if nb_uid is not None and not visited[nb_uid]:
                    visited[nb_uid] = True
                    q.append(nb_uid)
        if total > best_total:
            best_total = total
            best_uids = comp
    keep_uid = np.zeros(len(uniq), dtype=bool)
    if best_uids:
        keep_uid[best_uids] = True
    return keep_uid[inv]


def align_cloud_to_support_plane(
    cloud: GaussianCloud,
    *,
    distance_threshold: float = 0.015,
    align_gravity: bool = True,
    scale_factor: float = 1.0,
    input_up_axis: str = "auto",
) -> tuple[GaussianCloud, dict[str, Any]]:
    """Scale and optionally align the dominant support plane to z = 0 (+Z up)."""
    xyz = cloud.xyz * float(scale_factor)
    scales = cloud.scales * float(scale_factor)

    up_map = {
        "z": (0.0, 0.0, 1.0),
        "z_up": (0.0, 0.0, 1.0),
        "y": (0.0, 1.0, 0.0),
        "y_up": (0.0, 1.0, 0.0),
        "-y": (0.0, -1.0, 0.0),
        "y_down": (0.0, -1.0, 0.0),
        "colmap": (0.0, -1.0, 0.0),
    }
    if input_up_axis == "auto":
        detected_axis, up_hint = _auto_select_up_hint(xyz, distance_threshold=distance_threshold)
    elif input_up_axis in up_map:
        detected_axis, up_hint = input_up_axis, up_map[input_up_axis]
    else:
        raise ValueError(f"Unsupported input_up_axis: {input_up_axis!r}; expected auto|z|y|-y")

    normal, d, inliers = fit_support_plane_ransac(
        xyz, up_hint=up_hint, distance_threshold=distance_threshold
    )
    if align_gravity:
        rot = _rotation_align_to_z(normal)
        xyz_aligned = xyz @ rot.T
        plane_z = float(np.median(xyz_aligned[inliers, 2])) if np.any(inliers) else float(np.percentile(xyz_aligned[:, 2], 5))
        xyz_aligned[:, 2] -= plane_z
    else:
        rot = np.eye(3, dtype=np.float64)
        xyz_aligned = xyz
        plane_z = -d

    aligned = GaussianCloud(
        xyz=xyz_aligned,
        rgb=cloud.rgb.copy(),
        opacity=cloud.opacity.copy(),
        scales=scales,
        rotations=cloud.rotations.copy(),
        labels=None if cloud.labels is None else cloud.labels.copy(),
        extra=dict(cloud.extra),
    )
    inlier_mask = np.abs(xyz_aligned[:, 2]) <= distance_threshold
    if np.any(inlier_mask):
        inlier_indices = np.flatnonzero(inlier_mask)
        comp_mask = _largest_2d_component_mask(xyz_aligned[inlier_indices, :2], cell_size=0.06)
        primary_indices = inlier_indices[comp_mask] if np.any(comp_mask) else inlier_indices
        inlier_pts = xyz_aligned[primary_indices]
    else:
        inlier_pts = xyz_aligned
    support_info = {
        "input_up_axis_requested": input_up_axis,
        "input_up_axis_detected": detected_axis,
        "normal_original": [round(float(x), 6) for x in normal],
        "rotation_to_zup": [[round(float(v), 6) for v in row] for row in rot],
        "plane_z_after_align": 0.0 if align_gravity else round(float(plane_z), 6),
        "scale_factor": float(scale_factor),
        "inlier_count": int(inlier_pts.shape[0]),
        "support_bounds_min": [round(float(x), 5) for x in inlier_pts.min(axis=0)],
        "support_bounds_max": [round(float(x), 5) for x in inlier_pts.max(axis=0)],
    }
    return aligned, support_info


def _voxel_connected_components(
    xyz: np.ndarray,
    *,
    voxel_size: float = 0.03,
    min_points: int = 12,
) -> list[np.ndarray]:
    """Deterministic 26-connected 3D voxel clustering (vectorized for 1M+ clouds)."""
    if xyz.shape[0] == 0:
        return []
    coords = np.floor(xyz / voxel_size).astype(np.int64)
    uniq, inv, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    # Build CSR-style index from unique voxel id -> point indices
    order = np.argsort(inv, kind="mergesort")
    starts = np.zeros(len(uniq) + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])

    cell_to_uid = {(int(c[0]), int(c[1]), int(c[2])): i for i, c in enumerate(uniq)}
    visited = np.zeros(len(uniq), dtype=bool)
    neighbors = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]
    clusters: list[np.ndarray] = []
    for uid in range(len(uniq)):
        if visited[uid]:
            continue
        queue = collections.deque([uid])
        visited[uid] = True
        comp_uids: list[int] = []
        total = 0
        while queue:
            cur = queue.popleft()
            comp_uids.append(cur)
            total += int(counts[cur])
            cx, cy, cz = int(uniq[cur, 0]), int(uniq[cur, 1]), int(uniq[cur, 2])
            for dx, dy, dz in neighbors:
                nb = cell_to_uid.get((cx + dx, cy + dy, cz + dz))
                if nb is not None and not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)
        if total >= min_points:
            slices = [order[starts[u]:starts[u + 1]] for u in comp_uids]
            pts = np.sort(np.concatenate(slices))
            clusters.append(pts)

    clusters.sort(key=lambda arr: (-len(arr), float(xyz[arr, 0].mean()), float(xyz[arr, 1].mean())))
    return clusters


def decompose_3dgs(
    cloud: GaussianCloud,
    support_info: dict[str, Any],
    *,
    objects_spec: list[dict[str, Any]] | None = None,
    plane_margin_m: float = 0.015,
    max_object_height_m: float = 1.2,
    cluster_voxel_m: float = 0.035,
    min_cluster_points: int = 15,
    box_pad_m: float = 0.005,
    max_object_extent_m: float = 1.6,
    min_object_extent_m: float = 0.02,
    max_objects: int = 16,
    workspace_radius_m: float | None = None,
) -> tuple[list[dict[str, Any]], GaussianCloud, str]:
    """Split a 3DGS cloud into foreground object clouds + excised background cloud."""
    n = cloud.count
    fg_assigned = np.zeros(n, dtype=bool)
    objects: list[dict[str, Any]] = []

    if objects_spec:
        mode = "explicit_boxes"
        for i, spec in enumerate(objects_spec):
            bmin = np.asarray(spec["bounds_min"], dtype=np.float64) - box_pad_m
            bmax = np.asarray(spec["bounds_max"], dtype=np.float64) + box_pad_m
            in_box = np.all((cloud.xyz >= bmin) & (cloud.xyz <= bmax), axis=1) & ~fg_assigned
            if not np.any(in_box):
                continue
            fg_assigned |= in_box
            obj_id = str(spec.get("id") or f"obj_{i + 1:02d}")
            objects.append({
                "id": obj_id,
                "category": str(spec.get("category", "object")),
                "material_hint": spec.get("material_hint"),
                "graspable": bool(spec.get("graspable", True)),
                "mass_kg_override": spec.get("mass_kg"),
                "articulation": spec.get("articulation", []),
                "cloud": cloud.subset(in_box),
                "source_mode": mode,
            })
    elif cloud.labels is not None and np.any(cloud.labels > 0):
        mode = "semantic_labels"
        unique_ids = sorted(int(v) for v in np.unique(cloud.labels) if int(v) > 0)
        for uid in unique_ids:
            mask = cloud.labels == uid
            if int(np.sum(mask)) < min_cluster_points:
                continue
            fg_assigned |= mask
            objects.append({
                "id": f"obj_{uid:02d}",
                "category": "segmented_object",
                "material_hint": None,
                "graspable": True,
                "mass_kg_override": None,
                "articulation": [],
                "cloud": cloud.subset(mask),
                "source_mode": mode,
            })
    else:
        mode = "auto_support_clusters"
        smin = np.asarray(support_info["support_bounds_min"], dtype=np.float64)
        smax = np.asarray(support_info["support_bounds_max"], dtype=np.float64)
        plane_z = float(support_info["plane_z_after_align"])
        # Candidate foreground points sit above the support plane within its XY footprint.
        xy_margin = 0.05
        cand_mask = (
            (cloud.xyz[:, 2] > plane_z + plane_margin_m)
            & (cloud.xyz[:, 2] < plane_z + max_object_height_m)
            & (cloud.xyz[:, 0] >= smin[0] - xy_margin)
            & (cloud.xyz[:, 0] <= smax[0] + xy_margin)
            & (cloud.xyz[:, 1] >= smin[1] - xy_margin)
            & (cloud.xyz[:, 1] <= smax[1] + xy_margin)
        )
        cand_indices = np.flatnonzero(cand_mask)
        clusters = _voxel_connected_components(
            cloud.xyz[cand_indices],
            voxel_size=cluster_voxel_m,
            min_points=min_cluster_points,
        )
        obj_counter = 0
        max_support_gap_m = max(0.05, 3.0 * plane_margin_m)
        sup_center_xy = 0.5 * (smin[:2] + smax[:2])
        accepted_boxes: list[tuple[np.ndarray, np.ndarray]] = []
        for rel_indices in clusters:
            if obj_counter >= max_objects:
                break
            abs_indices = cand_indices[rel_indices]
            pts = cloud.xyz[abs_indices]
            bmin_c = pts.min(axis=0)
            bmax_c = pts.max(axis=0)
            extent_c = bmax_c - bmin_c
            # Filter out giant wall/room slabs and tiny dust specks
            if float(extent_c.max()) > max_object_extent_m or float(extent_c.max()) < min_object_extent_m:
                continue
            # Keep only clusters physically resting near the support surface inside its XY footprint
            z_min_c = float(bmin_c[2])
            c_xy = pts[:, :2].mean(axis=0)
            if z_min_c > plane_z + max_support_gap_m:
                continue
            if not (smin[0] <= c_xy[0] <= smax[0] and smin[1] <= c_xy[1] <= smax[1]):
                continue
            if workspace_radius_m is not None and float(np.linalg.norm(c_xy - sup_center_xy)) > workspace_radius_m:
                continue
            # Skip sub-fragments whose 3D AABB intersects an already-accepted larger object
            overlaps_existing = False
            for ab_min, ab_max in accepted_boxes:
                ov = np.minimum(bmax_c, ab_max) - np.maximum(bmin_c, ab_min)
                if np.all(ov > 0.003):
                    overlaps_existing = True
                    break
            if overlaps_existing:
                continue
            obj_counter += 1
            accepted_boxes.append((bmin_c, bmax_c))
            mask = np.zeros(n, dtype=bool)
            mask[abs_indices] = True
            fg_assigned |= mask
            objects.append({
                "id": f"obj_{obj_counter:02d}",
                "category": "foreground_object",
                "material_hint": None,
                "graspable": True,
                "mass_kg_override": None,
                "articulation": [],
                "cloud": cloud.subset(mask),
                "source_mode": mode,
            })

    bg_cloud = cloud.subset(~fg_assigned)
    return objects, bg_cloud, mode


def estimate_pbr_material(
    cloud: GaussianCloud,
    *,
    material_hint: str | None = None,
) -> dict[str, Any]:
    """Estimate PBR material parameters from 3DGS SH0 colors, variance, and priors."""
    hint = (material_hint or "default").lower()
    prior = MATERIAL_PRIORS.get(hint, MATERIAL_PRIORS["default"])

    if cloud.count == 0:
        albedo = [0.6, 0.6, 0.6]
        color_std = 0.05
    else:
        lum = 0.2126 * cloud.rgb[:, 0] + 0.7152 * cloud.rgb[:, 1] + 0.0722 * cloud.rgb[:, 2]
        lo, hi = np.percentile(lum, [10.0, 90.0])
        mid_mask = (lum >= lo) & (lum <= hi)
        sample_rgb = cloud.rgb[mid_mask] if np.any(mid_mask) else cloud.rgb
        albedo_vec = np.clip(np.median(sample_rgb, axis=0), 0.02, 0.98)
        albedo = [round(float(c), 4) for c in albedo_vec]
        color_std = float(np.mean(np.std(sample_rgb, axis=0)))

    # Modulate roughness slightly using empirical color dispersion unless hint fixes it strongly
    if material_hint and hint in MATERIAL_PRIORS:
        roughness = prior["roughness"]
        metallic = prior["metallic"]
        provenance = f"3dgs_sh0_albedo+category_prior({hint})"
    else:
        roughness = float(np.clip(0.35 + 1.8 * color_std, 0.15, 0.92))
        metallic = 0.0
        provenance = "3dgs_sh0_estimated"

    return {
        "baseColorFactor": [albedo[0], albedo[1], albedo[2], 1.0],
        "metallicFactor": round(float(metallic), 4),
        "roughnessFactor": round(float(roughness), 4),
        "ior": round(float(prior["ior"]), 3),
        "density_kg_m3": float(prior["density"]),
        "static_friction": float(prior["mu_s"]),
        "dynamic_friction": float(prior["mu_d"]),
        "restitution": float(prior["restitution"]),
        "material_hint": hint,
        "provenance": provenance,
        "physics_assumed": True,
    }


def _voxelize_to_surface_mesh(
    xyz: np.ndarray,
    *,
    resolution: int = 14,
    smooth_iters: int = 2,
    ground_flat_base: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight triangulated surface mesh (verts, normals, uvs, faces) from points.

    When `ground_flat_base=True`, unobserved undersides of resting objects are
    projected downward onto a flat support footprint at `z = bmin[2]` and pinned
    during Taubin smoothing so partial-view 3DGS objects rest stably under gravity.
    """
    bmin = xyz.min(axis=0)
    bmax = xyz.max(axis=0)
    extent = np.maximum(bmax - bmin, 1e-3)
    res = max(4, min(int(resolution), 32))
    step = float(extent.max()) / float(res)
    dims = np.maximum(np.ceil(extent / step).astype(int), 1)
    dims = np.minimum(dims, res)
    grid = np.zeros(tuple(dims + 2), dtype=bool)

    rel = np.floor((xyz - bmin) / np.maximum(extent, 1e-6) * dims).astype(int)
    rel = np.clip(rel, 0, dims - 1)
    grid[rel[:, 0] + 1, rel[:, 1] + 1, rel[:, 2] + 1] = True

    # 1-step 3D morphological closing (fill isolated interior holes)
    padded = grid.copy()
    occ_idx = np.argwhere(grid)
    if occ_idx.size == 0:
        grid[1, 1, 1] = True
    else:
        for axis in (0, 1, 2):
            s_prev = [slice(None)] * 3
            s_cur = [slice(None)] * 3
            s_next = [slice(None)] * 3
            s_prev[axis] = slice(0, -2)
            s_cur[axis] = slice(1, -1)
            s_next[axis] = slice(2, None)
            padded[tuple(s_cur)] |= grid[tuple(s_prev)] & grid[tuple(s_next)]
        grid = padded

    # Flat-base completion for resting tabletop/floor objects whose underside is occluded in 3DGS
    if ground_flat_base and dims[2] >= 2:
        # Project the full XY silhouette down onto the lowest layers so the body's
        # center-of-mass projects cleanly inside a flat horizontal contact base.
        footprint_xy = np.any(grid[1:-1, 1:-1, 1:-1], axis=2)
        # Fill interior holes along X and Y in the base footprint
        base = footprint_xy.copy()
        for ix in range(base.shape[0]):
            ys = np.flatnonzero(base[ix])
            if ys.size >= 2:
                base[ix, ys[0]:ys[-1] + 1] = True
        for iy in range(base.shape[1]):
            xs = np.flatnonzero(base[:, iy])
            if xs.size >= 2:
                base[xs[0]:xs[-1] + 1, iy] = True
        # Extrude bottom-most occupied voxels down to z=1 (flat base) and support the base footprint
        z_layers = max(1, min(2, int(dims[2]) // 4 + 1))
        for iz in range(1, 1 + z_layers):
            grid[1:-1, 1:-1, iz] |= base
        # Ensure every column occupied above connects cleanly downward without overhanging gaps
        lower_band = max(1, int(dims[2]) // 2)
        for ix, iy in np.argwhere(base):
            col = np.flatnonzero(grid[ix + 1, iy + 1, 1:1 + lower_band])
            if col.size > 0:
                grid[ix + 1, iy + 1, 1:1 + int(col[-1]) + 1] = True

    origin = bmin
    cell = extent / dims.astype(np.float64)

    # Extract outward-facing boundary quads of occupied voxels
    vert_map: dict[tuple[int, int, int], int] = {}
    verts_list: list[list[float]] = []
    faces_list: list[list[int]] = []

    def get_v(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        vid = vert_map.get(key)
        if vid is None:
            vid = len(verts_list)
            vert_map[key] = vid
            verts_list.append([
                float(origin[0] + (ix - 1) * cell[0]),
                float(origin[1] + (iy - 1) * cell[1]),
                float(origin[2] + (iz - 1) * cell[2]),
            ])
        return vid

    face_defs = [
        ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
        ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
        ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
        ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
    ]

    for vx, vy, vz in np.argwhere(grid):
        ix, iy, iz = int(vx), int(vy), int(vz)
        for (dx, dy, dz), corners in face_defs:
            if not grid[ix + dx, iy + dy, iz + dz]:
                vids = [get_v(ix + cx, iy + cy, iz + cz) for cx, cy, cz in corners]
                faces_list.append([vids[0], vids[1], vids[2]])
                faces_list.append([vids[0], vids[2], vids[3]])

    verts = np.asarray(verts_list, dtype=np.float64)
    faces = np.asarray(faces_list, dtype=np.int32)

    # Pin bottom-plane vertices when ground_flat_base=True so Taubin smoothing preserves a flat base
    bottom_pinned = (verts[:, 2] <= bmin[2] + 1e-4) if ground_flat_base else np.zeros(len(verts), dtype=bool)

    if smooth_iters > 0 and len(verts) > 8:
        adj: list[set[int]] = [set() for _ in range(len(verts))]
        for a, b, c in faces:
            adj[a].update((b, c))
            adj[b].update((a, c))
            adj[c].update((a, b))
        for _ in range(smooth_iters):
            for lam in (0.33, -0.34):
                updated = verts.copy()
                for i, nbs in enumerate(adj):
                    if nbs and not bottom_pinned[i]:
                        avg = verts[list(nbs)].mean(axis=0)
                        updated[i] = verts[i] + lam * (avg - verts[i])
                verts = updated
        verts = np.clip(verts, bmin, bmax)
        if ground_flat_base:
            verts[bottom_pinned, 2] = bmin[2]

    # Compute smooth vertex normals
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fnorm = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(verts)
    for k in range(3):
        np.add.at(normals, faces[:, k], fnorm)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(nlen > 1e-12, normals / np.where(nlen > 1e-12, nlen, 1.0), np.array([0.0, 0.0, 1.0]))

    # Box-projected UVs in [0, 1]
    rel_v = (verts - bmin) / np.maximum(extent, 1e-6)
    uvs = np.column_stack([rel_v[:, 0], rel_v[:, 1]]).astype(np.float64)
    return verts, normals, uvs, faces


def _box_mesh(bmin: np.ndarray, bmax: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a watertight 8-vertex, 12-triangle oriented box mesh."""
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float64)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],  # -Z
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 1, 5], [0, 5, 4],  # -Y
        [2, 3, 7], [2, 7, 6],  # +Y
        [0, 4, 7], [0, 7, 3],  # -X
        [1, 2, 6], [1, 6, 5],  # +X
    ], dtype=np.int32)
    center = 0.5 * (bmin + bmax)
    normals = verts - center
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    return verts, normals, uvs, faces


def write_obj_mtl(
    obj_path: Path,
    verts: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    *,
    material_name: str | None = None,
    pbr: dict[str, Any] | None = None,
    albedo_map: str | None = None,
    roughness_map: str | None = None,
) -> tuple[Path, Path | None]:
    """Write Wavefront `.obj` and optional `.mtl` with PBR extensions."""
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = None
    lines = ["# Scene2Sim 3DGS-to-PBR mesh"]
    if material_name and pbr:
        mtl_path = obj_path.with_suffix(".mtl")
        rgba = [1.0, 1.0, 1.0, 1.0] if albedo_map else pbr["baseColorFactor"]
        mtl_lines = [
            f"newmtl {material_name}",
            f"Kd {rgba[0]:.4f} {rgba[1]:.4f} {rgba[2]:.4f}",
            f"Pr {pbr['roughnessFactor']:.4f}",
            f"Pm {pbr['metallicFactor']:.4f}",
            f"Ni {pbr.get('ior', 1.46):.3f}",
            "d 1.0",
        ]
        if albedo_map:
            mtl_lines.append(f"map_Kd {albedo_map}")
        if roughness_map:
            mtl_lines.append(f"map_Pr {roughness_map}")
        mtl_path.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")
        lines.append(f"mtllib {mtl_path.name}")
        lines.append(f"usemtl {material_name}")
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for vt in uvs:
        lines.append(f"vt {vt[0]:.5f} {vt[1]:.5f}")
    for vn in normals:
        lines.append(f"vn {vn[0]:.5f} {vn[1]:.5f} {vn[2]:.5f}")
    for f in faces:
        a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return obj_path, mtl_path


def write_glb_pbr(
    glb_path: Path,
    verts: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    pbr: dict[str, Any],
    *,
    name: str = "object",
) -> Path:
    """Write a spec-compliant binary glTF 2.0 `.glb` with embedded PBR material."""
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    pos_f32 = np.ascontiguousarray(verts, dtype="<f4")
    norm_f32 = np.ascontiguousarray(normals, dtype="<f4")
    uv_f32 = np.ascontiguousarray(uvs, dtype="<f4")
    idx_u32 = np.ascontiguousarray(faces.reshape(-1), dtype="<u4")

    chunks = [pos_f32.tobytes(), norm_f32.tobytes(), uv_f32.tobytes(), idx_u32.tobytes()]
    offsets = []
    cursor = 0
    for c in chunks:
        offsets.append((cursor, len(c)))
        cursor += len(c)
    bin_blob = b"".join(chunks)
    bin_pad = (-len(bin_blob)) % 4
    bin_blob += b"\x00" * bin_pad

    gltf = {
        "asset": {"version": "2.0", "generator": "Scene2Sim 3DGS-to-PBR"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "materials": [{
            "name": f"{name}_pbr",
            "pbrMetallicRoughness": {
                "baseColorFactor": [float(x) for x in pbr["baseColorFactor"]],
                "metallicFactor": float(pbr["metallicFactor"]),
                "roughnessFactor": float(pbr["roughnessFactor"]),
            },
        }],
        "meshes": [{
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                "indices": 3,
                "material": 0,
            }],
        }],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0][0], "byteLength": offsets[0][1], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1][0], "byteLength": offsets[1][1], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2][0], "byteLength": offsets[2][1], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[3][0], "byteLength": offsets[3][1], "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "count": int(pos_f32.shape[0]), "type": "VEC3",
                "min": [float(x) for x in pos_f32.min(axis=0)],
                "max": [float(x) for x in pos_f32.max(axis=0)],
            },
            {"bufferView": 1, "componentType": 5126, "count": int(norm_f32.shape[0]), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": int(uv_f32.shape[0]), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": int(idx_u32.shape[0]), "type": "SCALAR"},
        ],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_bytes += b" " * json_pad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_blob), 0x004E4942)
    glb_path.write_bytes(header + json_hdr + json_bytes + bin_hdr + bin_blob)
    return glb_path


def _maybe_bake_pbr_maps(obj_dir: Path, pbr: dict[str, Any]) -> dict[str, str]:
    """Bake small 64x64 albedo & roughness PNG maps when Pillow is available."""
    maps: dict[str, str] = {}
    try:
        from PIL import Image
    except Exception:
        return maps
    rgba = pbr["baseColorFactor"]
    rgb_u8 = tuple(int(round(max(0.0, min(1.0, c)) * 255.0)) for c in rgba[:3])
    albedo_path = obj_dir / "albedo.png"
    Image.new("RGB", (64, 64), rgb_u8).save(albedo_path)
    maps["albedo"] = albedo_path.name
    r_u8 = int(round(max(0.0, min(1.0, pbr["roughnessFactor"])) * 255.0))
    rough_path = obj_dir / "roughness.png"
    Image.new("L", (64, 64), r_u8).save(rough_path)
    maps["roughness"] = rough_path.name
    return maps


def _estimate_environment_lighting(bg_cloud: GaussianCloud) -> dict[str, Any]:
    """Estimate coarse ambient & directional light from upper-hemisphere background SH0."""
    if bg_cloud.count == 0:
        return {
            "ambient_rgb": [0.45, 0.45, 0.45],
            "key_direction": [0.3, -0.4, 0.866],
            "key_color_rgb": [1.0, 0.98, 0.95],
            "key_intensity": 1.0,
            "provenance": "default_neutral_fallback",
        }
    ambient = np.clip(np.median(bg_cloud.rgb, axis=0), 0.1, 0.9)
    lum = 0.2126 * bg_cloud.rgb[:, 0] + 0.7152 * bg_cloud.rgb[:, 1] + 0.0722 * bg_cloud.rgb[:, 2]
    top_k = lum >= np.percentile(lum, 90.0)
    bright_pts = bg_cloud.xyz[top_k]
    center = bg_cloud.xyz.mean(axis=0)
    dirs = bright_pts - center
    key_dir = dirs.mean(axis=0)
    if float(np.linalg.norm(key_dir)) < 1e-6 or key_dir[2] <= 0.05:
        key_dir = np.array([0.25, -0.35, 0.9], dtype=np.float64)
    key_dir /= np.linalg.norm(key_dir)
    key_col = np.clip(bg_cloud.rgb[top_k].mean(axis=0), 0.2, 1.0)
    return {
        "ambient_rgb": [round(float(x), 4) for x in ambient],
        "key_direction": [round(float(x), 4) for x in key_dir],
        "key_color_rgb": [round(float(x), 4) for x in key_col],
        "key_intensity": round(float(np.clip(lum[top_k].mean() * 1.4, 0.4, 2.5)), 3),
        "provenance": "3dgs_upper_hemisphere_sh0",
    }


def write_scene_usda(scene_doc: dict[str, Any], out_dir: Path) -> Path:
    """Write a Z-up metric OpenUSD ASCII stage (`scene.usda`) with PBR & Physics."""
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "World" {',
        '    def Scope "Looks" {',
    ]

    def _mat_block(mat_id: str, pbr: dict[str, Any], albedo_rel: str | None = None) -> list[str]:
        c = pbr["baseColorFactor"]
        if albedo_rel:
            return [
                f'        def Material "{mat_id}" {{',
                f'            token outputs:surface.connect = </World/Looks/{mat_id}/PreviewSurface.outputs:surface>',
                '            def Shader "PreviewSurface" {',
                '                uniform token info:id = "UsdPreviewSurface"',
                f'                color3f inputs:diffuseColor.connect = </World/Looks/{mat_id}/AlbedoTex.outputs:rgb>',
                f"                float inputs:metallic = {pbr['metallicFactor']:.4f}",
                f"                float inputs:roughness = {pbr['roughnessFactor']:.4f}",
                f"                float inputs:ior = {pbr.get('ior', 1.46):.3f}",
                "                token outputs:surface",
                "            }",
                '            def Shader "AlbedoTex" {',
                '                uniform token info:id = "UsdUVTexture"',
                f'                asset inputs:file = @./{albedo_rel}@',
                '                float2 inputs:st.connect = </World/Looks/' + mat_id + '/PrimvarReader.outputs:result>',
                "                float3 outputs:rgb",
                "            }",
                '            def Shader "PrimvarReader" {',
                '                uniform token info:id = "UsdPrimvarReader_float2"',
                '                token inputs:varname = "st"',
                "                float2 outputs:result",
                "            }",
                "        }",
            ]
        return [
            f'        def Material "{mat_id}" {{',
            f'            token outputs:surface.connect = </World/Looks/{mat_id}/PreviewSurface.outputs:surface>',
            '            def Shader "PreviewSurface" {',
            '                uniform token info:id = "UsdPreviewSurface"',
            f"                color3f inputs:diffuseColor = ({c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f})",
            f"                float inputs:metallic = {pbr['metallicFactor']:.4f}",
            f"                float inputs:roughness = {pbr['roughnessFactor']:.4f}",
            f"                float inputs:ior = {pbr.get('ior', 1.46):.3f}",
            "                token outputs:surface",
            "            }",
            "        }",
        ]

    bg_pbr = scene_doc["background"]["support_pbr"]
    lines.extend(_mat_block("bg_support_mat", bg_pbr))
    for obj in scene_doc["objects"]:
        albedo_rel = obj.get("assets", {}).get("albedo_png")
        lines.extend(_mat_block(f"{obj['id']}_mat", obj["pbr"], albedo_rel=albedo_rel))
    lines.append("    }")

    # Background group
    bg = scene_doc["background"]
    smin = bg["support_bounds_min"]
    smax = bg["support_bounds_max"]
    cx = 0.5 * (smin[0] + smax[0])
    cy = 0.5 * (smin[1] + smax[1])
    sx = max(0.2, smax[0] - smin[0])
    sy = max(0.2, smax[1] - smin[1])
    sz = 0.04
    cz = float(bg["support_height_m"]) - 0.5 * sz
    gs_rel = bg.get("gaussian_ply") or ""

    lines.extend([
        '    def Xform "Background" (',
        f'        customData = {{ string mode = "{bg["mode"]}"; string gaussian_ply = "{gs_rel}" }}',
        "    ) {",
        '        def Cube "support_surface" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {',
        "            double size = 1.0",
        f"            double3 xformOp:translate = ({cx:.5f}, {cy:.5f}, {cz:.5f})",
        f"            float3 xformOp:scale = ({sx:.5f}, {sy:.5f}, {sz:.5f})",
        '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
        '            rel material:binding = </World/Looks/bg_support_mat>',
        "        }",
        "    }",
        '    def Xform "Objects" {',
    ])

    for obj in scene_doc["objects"]:
        oid = obj["id"]
        pos = obj["pose"]["position"]
        q = obj["pose"].get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
        dims = obj["dimensions_m"]
        mass = obj["physics"]["mass_kg"]
        lines.extend([
            f'        def Xform "{oid}" (',
            '            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
            f'            customData = {{ string entity_id = "{oid}"; string glb = "{obj["assets"]["glb"]}"; string obj = "{obj["assets"]["obj"]}" }}',
            "        ) {",
            f"            float physics:mass = {mass:.5f}",
            f"            double3 xformOp:translate = ({pos[0]:.5f}, {pos[1]:.5f}, {pos[2]:.5f})",
            f"            quatf xformOp:orient = ({q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f}, {q[3]:.6f})",
            '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
            f'            def Cube "proxy" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {{',
            "                double size = 1.0",
            f"                float3 xformOp:scale = ({dims[0]:.5f}, {dims[1]:.5f}, {dims[2]:.5f})",
            '                uniform token[] xformOpOrder = ["xformOp:scale"]',
            f'                rel material:binding = </World/Looks/{oid}_mat>',
            "            }",
            "        }",
        ])

    lines.extend(["    }", "}", ""])
    usda_path = out_dir / "scene.usda"
    usda_path.write_text("\n".join(lines), encoding="utf-8")
    return usda_path


def write_scene_mjcf(scene_doc: dict[str, Any], out_dir: Path) -> Path:
    """Write a Z-up metric MuJoCo MJCF (`scene.xml`) for Sim-in-the-Loop checks."""
    bg = scene_doc["background"]
    bg_c = bg["support_pbr"]["baseColorFactor"]
    bg_z = float(bg["support_height_m"])
    smin = bg["support_bounds_min"]
    smax = bg["support_bounds_max"]
    cx = 0.5 * (smin[0] + smax[0])
    cy = 0.5 * (smin[1] + smax[1])
    hx = max(0.25, 0.5 * (smax[0] - smin[0]))
    hy = max(0.25, 0.5 * (smax[1] - smin[1]))
    hz = 0.02

    asset_lines = [
        f'    <material name="bg_support_mat" rgba="{bg_c[0]:.4f} {bg_c[1]:.4f} {bg_c[2]:.4f} 1" roughness="{bg["support_pbr"]["roughnessFactor"]:.4f}"/>',
    ]
    body_lines = [
        f'    <geom name="support_surface" type="box" pos="{cx:.5f} {cy:.5f} {bg_z - hz:.5f}" size="{hx:.5f} {hy:.5f} {hz:.5f}" material="bg_support_mat" friction="0.6 0.005 0.001"/>',
    ]

    for obj in scene_doc["objects"]:
        oid = obj["id"]
        c = obj["pbr"]["baseColorFactor"]
        rough = obj["pbr"]["roughnessFactor"]
        pos = obj["pose"]["position"]
        q = obj["pose"].get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
        dims = obj["dimensions_m"]
        hx_o, hy_o, hz_o = max(0.005, 0.5 * dims[0]), max(0.005, 0.5 * dims[1]), max(0.005, 0.5 * dims[2])
        mass = max(0.01, float(obj["physics"]["mass_kg"]))
        mu = float(obj["pbr"].get("static_friction", 0.5))
        assets = obj.get("assets", {})
        mesh_rel = assets.get("obj")
        albedo_rel = assets.get("albedo_png")
        hulls_rel = [h for h in (assets.get("collision_hulls") or []) if (out_dir / h).is_file()]

        # Bind spatially-varying baked UV albedo texture when available!
        if albedo_rel and (out_dir / albedo_rel).is_file():
            asset_lines.append(f'    <texture name="{oid}_tex" type="2d" file="{albedo_rel}"/>')
            asset_lines.append(
                f'    <material name="{oid}_mat" texture="{oid}_tex" rgba="1 1 1 1" roughness="{rough:.4f}" specular="{max(0.05, 1.0 - rough):.3f}"/>'
            )
        else:
            asset_lines.append(
                f'    <material name="{oid}_mat" rgba="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f} 1" roughness="{rough:.4f}" specular="{max(0.05, 1.0 - rough):.3f}"/>'
            )

        use_mesh = bool(mesh_rel) and (out_dir / mesh_rel).is_file() and min(dims) >= 0.008
        geom_lines: list[str] = []
        if use_mesh and hulls_rel:
            # Visual/Collision split: full smooth textured visual mesh + CoACD concave multi-hull collision!
            asset_lines.append(f'    <mesh name="{oid}_mesh" file="{mesh_rel}"/>')
            geom_lines.append(
                f'      <geom name="{oid}_vis" type="mesh" mesh="{oid}_mesh" material="{oid}_mat" contype="0" conaffinity="0" group="1"/>'
            )
            mass_each = max(0.002, mass / float(len(hulls_rel)))
            for hi, h_rel in enumerate(hulls_rel):
                h_name = f"{oid}_hull_{hi:02d}"
                asset_lines.append(f'    <mesh name="{h_name}" file="{h_rel}"/>')
                geom_lines.append(
                    f'      <geom name="{oid}_col_{hi:02d}" type="mesh" mesh="{h_name}" mass="{mass_each:.5f}" friction="{mu:.3f} 0.005 0.001" group="3" rgba="0.8 0.2 0.2 0"/>'
                )
        elif use_mesh:
            asset_lines.append(f'    <mesh name="{oid}_mesh" file="{mesh_rel}"/>')
            geom_lines.append(
                f'      <geom name="{oid}_col" type="mesh" mesh="{oid}_mesh" mass="{mass:.5f}" material="{oid}_mat" friction="{mu:.3f} 0.005 0.001"/>'
            )
        else:
            geom_lines.append(
                f'      <geom name="{oid}_col" type="box" size="{hx_o:.5f} {hy_o:.5f} {hz_o:.5f}" mass="{mass:.5f}" material="{oid}_mat" friction="{mu:.3f} 0.005 0.001"/>'
            )

        body_lines.extend([
            f'    <body name="{oid}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">',
            f'      <freejoint name="{oid}_free"/>',
            *geom_lines,
            "    </body>",
        ])

    light = bg.get("lighting", {})
    ldir = light.get("key_direction", [0.3, -0.4, 0.866])
    xml = "\n".join([
        f'<mujoco model="{scene_doc["id"]}">',
        '  <compiler angle="radian" coordinate="local" autolimits="true"/>',
        '  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>',
        "  <asset>",
        *asset_lines,
        "  </asset>",
        "  <worldbody>",
        f'    <light name="key" pos="{ldir[0] * 3:.3f} {ldir[1] * 3:.3f} {max(1.5, ldir[2] * 3):.3f}" dir="{-ldir[0]:.3f} {-ldir[1]:.3f} {-ldir[2]:.3f}" diffuse="0.9 0.9 0.9"/>',
        *body_lines,
        "  </worldbody>",
        "</mujoco>",
        "",
    ])
    xml_path = out_dir / "scene.xml"
    xml_path.write_text(xml, encoding="utf-8")
    return xml_path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


_STRUCTURAL_CATEGORIES = {
    "wall", "floor", "ceiling", "roof", "window", "door", "doorframe",
    "column", "pillar", "beam", "curtain", "background", "room",
}


def load_objects_spec(path: str | Path, *, skip_structural: bool = True) -> list[dict[str, Any]]:
    """Load 3D object specifications from Scene2Sim JSON, center/size JSON, or InteriorGS labels.json."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("objects") or raw.get("instances") or raw.get("labels") or raw.get("annotations") or []
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unsupported objects_spec structure in {path}")

    specs: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        cat = str(item.get("category") or item.get("label") or item.get("name") or item.get("class") or "object")
        if skip_structural and cat.lower().strip() in _STRUCTURAL_CATEGORIES:
            continue

        bmin = bmax = None
        if "bounds_min" in item and "bounds_max" in item:
            bmin = np.asarray(item["bounds_min"], dtype=np.float64)
            bmax = np.asarray(item["bounds_max"], dtype=np.float64)
        elif "min" in item and "max" in item:
            bmin = np.asarray(item["min"], dtype=np.float64)
            bmax = np.asarray(item["max"], dtype=np.float64)
        elif "center" in item and ("size" in item or "extent" in item or "dimensions" in item):
            ctr = np.asarray(item["center"], dtype=np.float64)
            sz = np.asarray(item.get("size") or item.get("extent") or item.get("dimensions"), dtype=np.float64)
            bmin = ctr - 0.5 * sz
            bmax = ctr + 0.5 * sz
        elif "bounding_box" in item or "bbox" in item or "obb" in item:
            bb = item.get("bounding_box") or item.get("bbox") or item.get("obb")
            if isinstance(bb, dict):
                if "min" in bb and "max" in bb:
                    bmin = np.asarray(bb["min"], dtype=np.float64)
                    bmax = np.asarray(bb["max"], dtype=np.float64)
                elif "center" in bb and ("size" in bb or "extent" in bb):
                    ctr = np.asarray(bb["center"], dtype=np.float64)
                    sz = np.asarray(bb.get("size") or bb.get("extent"), dtype=np.float64)
                    bmin = ctr - 0.5 * sz
                    bmax = ctr + 0.5 * sz
                elif "corners" in bb or "vertices" in bb:
                    pts = np.asarray(bb.get("corners") or bb.get("vertices"), dtype=np.float64)
                    bmin, bmax = pts.min(axis=0), pts.max(axis=0)
            elif isinstance(bb, list) and len(bb) == 8:
                pts = np.asarray(bb, dtype=np.float64)
                bmin, bmax = pts.min(axis=0), pts.max(axis=0)
            elif isinstance(bb, list) and len(bb) == 6:
                arr = np.asarray(bb, dtype=np.float64)
                bmin, bmax = arr[:3], arr[3:]
        if bmin is None or bmax is None:
            continue

        raw_id = item.get("id") or item.get("instance_id") or f"{cat.lower().replace(' ', '_')}_{i + 1:02d}"
        safe_id = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in str(raw_id)).strip("_") or f"obj_{i + 1:02d}"
        specs.append({
            "id": safe_id,
            "category": cat,
            "bounds_min": [float(x) for x in bmin],
            "bounds_max": [float(x) for x in bmax],
            "material_hint": item.get("material_hint") or item.get("material"),
            "graspable": bool(item.get("graspable", True)),
            "mass_kg": item.get("mass_kg"),
            "articulation": item.get("articulation", []),
        })
    return specs


def convert_3dgs_to_pbr_scene(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    scene_id: str | None = None,
    background_mode: str = "hybrid_gs",
    objects_spec_path: str | Path | None = None,
    scale_factor: float = 1.0,
    scale_evidence: str = "uncalibrated_3dgs",
    align_gravity: bool = True,
    input_up_axis: str = "auto",
    min_opacity: float = 0.1,
    plane_threshold_m: float = 0.015,
    cluster_voxel_m: float = 0.035,
    min_cluster_points: int = 15,
    mesh_resolution: int = 36,
    mesh_backend: str = "auto",
    texture_size: int = 512,
    use_coacd: bool = True,
    coacd_threshold: float = 0.05,
    coacd_max_hulls: int = 12,
    max_object_extent_m: float = 1.6,
    max_objects: int = 16,
    workspace_radius_m: float | None = None,
    ground_flat_base: bool = True,
) -> dict[str, Any]:
    """Convert a 3DGS scene into editable PBR foreground objects + background + scene_package."""
    if background_mode not in ("hybrid_gs", "pbr_mesh", "both"):
        raise ValueError("background_mode must be one of ('hybrid_gs', 'pbr_mesh', 'both')")

    src = Path(input_path).resolve()
    out = Path(out_dir).resolve()
    if (out / "manifest.json").exists():
        raise FileExistsError(f"Output directory already contains a frozen manifest: {out}")
    out.mkdir(parents=True, exist_ok=True)

    objects_spec = load_objects_spec(objects_spec_path) if objects_spec_path is not None else None

    raw_cloud = load_3dgs(src)
    cleaned_cloud, clean_stats = clean_gaussians(raw_cloud, min_opacity=min_opacity)
    aligned_cloud, support_info = align_cloud_to_support_plane(
        cleaned_cloud,
        distance_threshold=plane_threshold_m,
        align_gravity=align_gravity,
        scale_factor=scale_factor,
        input_up_axis=input_up_axis,
    )
    fg_items, bg_cloud, decomp_mode = decompose_3dgs(
        aligned_cloud,
        support_info,
        objects_spec=objects_spec,
        plane_margin_m=plane_threshold_m,
        cluster_voxel_m=cluster_voxel_m,
        min_cluster_points=min_cluster_points,
        max_object_extent_m=max_object_extent_m,
        max_objects=max_objects,
        workspace_radius_m=workspace_radius_m,
    )

    # Build editable PBR foreground objects
    objects_doc: list[dict[str, Any]] = []
    manifest_objects: list[dict[str, Any]] = []
    support_z = float(support_info["plane_z_after_align"])

    for item in fg_items:
        oid = item["id"]
        ocloud: GaussianCloud = item["cloud"]
        obj_dir = out / "objects" / oid
        obj_dir.mkdir(parents=True, exist_ok=True)

        pbr = estimate_pbr_material(ocloud, material_hint=item.get("material_hint"))
        bmin = ocloud.xyz.min(axis=0)
        bmax = ocloud.xyz.max(axis=0)
        center = 0.5 * (bmin + bmax)
        dims = np.maximum(bmax - bmin, 0.01)

        # Snap resting pose to support surface using the same support-gap bound as clustering
        pos_z = float(center[2])
        snapped_to_support = False
        snap_margin = max(0.05, 3.0 * plane_threshold_m)
        if abs((float(bmin[2]) - support_z)) <= snap_margin:
            pos_z = support_z + 0.5 * float(dims[2])
            snapped_to_support = True

        # Center mesh in object local frame; complete unobserved flat base for resting objects
        local_xyz = ocloud.xyz - center
        mesh_used = "voxel_fallback"
        baked_maps: dict[str, str] = {}
        collision_hulls_rel: list[str] = []
        collision_backend = "single_hull"

        use_smooth = mesh_backend in ("auto", "marching_cubes")
        if use_smooth:
            try:
                from .mesh_pbr import (
                    bake_pbr_uv_textures,
                    decompose_collision_coacd,
                    reconstruct_smooth_surface,
                    transfer_3dgs_pbr_to_vertices,
                    unwrap_uv_atlas,
                    write_glb_pbr_textured,
                )

                raw_v, raw_n, raw_f, mesh_used = reconstruct_smooth_surface(
                    local_xyz,
                    ocloud.opacity,
                    resolution=mesh_resolution,
                    ground_flat_base=bool(ground_flat_base and snapped_to_support),
                )
                v_rgb, v_rough = transfer_3dgs_pbr_to_vertices(
                    raw_v, local_xyz, ocloud.rgb, ocloud.opacity,
                    base_roughness=float(pbr["roughnessFactor"]),
                )
                verts, normals, uvs, faces, u_rgb, u_rough = unwrap_uv_atlas(
                    raw_v, raw_n, raw_f, v_rgb, v_rough
                )
                baked_maps = bake_pbr_uv_textures(
                    obj_dir, uvs, faces, u_rgb, u_rough,
                    tex_size=texture_size,
                    fallback_rgb=tuple(pbr["baseColorFactor"][:3]),
                    fallback_rough=float(pbr["roughnessFactor"]),
                )
                if use_coacd:
                    col_v, col_f = raw_v, raw_f
                    if len(raw_f) > 3500:
                        col_v, _, col_f, _ = reconstruct_smooth_surface(
                            local_xyz,
                            ocloud.opacity,
                            resolution=min(mesh_resolution, 18),
                            ground_flat_base=bool(ground_flat_base and snapped_to_support),
                        )
                    hulls, collision_backend = decompose_collision_coacd(
                        col_v, col_f,
                        threshold=coacd_threshold,
                        max_convex_hull=coacd_max_hulls,
                    )
                    if hulls:
                        col_dir = obj_dir / "collision"
                        col_dir.mkdir(parents=True, exist_ok=True)
                        for hi, (hv, hf) in enumerate(hulls):
                            hn = np.zeros_like(hv)
                            huv = np.zeros((len(hv), 2), dtype=np.float64)
                            hp, _ = write_obj_mtl(col_dir / f"hull_{hi:02d}.obj", hv, hn, huv, hf)
                            collision_hulls_rel.append(hp.relative_to(out).as_posix())
                albedo_png = obj_dir / baked_maps["albedo"] if "albedo" in baked_maps else None
                obj_path, mtl_path = write_obj_mtl(
                    obj_dir / f"{oid}.obj", verts, normals, uvs, faces,
                    material_name=f"{oid}_mat", pbr=pbr,
                    albedo_map=baked_maps.get("albedo"),
                    roughness_map=baked_maps.get("roughness"),
                )
                glb_path = write_glb_pbr_textured(
                    obj_dir / f"{oid}.glb", verts, normals, uvs, faces, pbr,
                    albedo_png_path=albedo_png, name=oid,
                )
            except Exception:
                use_smooth = False

        if not use_smooth:
            verts, normals, uvs, faces = _voxelize_to_surface_mesh(
                local_xyz,
                resolution=min(mesh_resolution, 24),
                ground_flat_base=bool(ground_flat_base and snapped_to_support),
            )
            obj_path, mtl_path = write_obj_mtl(
                obj_dir / f"{oid}.obj", verts, normals, uvs, faces, material_name=f"{oid}_mat", pbr=pbr
            )
            glb_path = write_glb_pbr(obj_dir / f"{oid}.glb", verts, normals, uvs, faces, pbr, name=oid)
            baked_maps = _maybe_bake_pbr_maps(obj_dir, pbr)

        # Coarse box proxy kept for fast AABB inspection
        c_verts, c_norms, c_uvs, c_faces = _box_mesh(-0.5 * dims, 0.5 * dims)
        col_path, _ = write_obj_mtl(obj_dir / f"{oid}_collision.obj", c_verts, c_norms, c_uvs, c_faces)

        pbr_record = dict(pbr, maps=baked_maps, spatially_varying=bool(use_smooth and "albedo" in baked_maps))
        pbr_json = obj_dir / f"{oid}_pbr.json"
        pbr_json.write_text(json.dumps(pbr_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # Estimate mass from bounding volume * fill_ratio * density (flagged assumed unless overridden)
        volume = float(dims[0] * dims[1] * dims[2])
        if item.get("mass_kg_override") is not None:
            mass_kg = float(item["mass_kg_override"])
            mass_prov = "explicit_override"
        else:
            mass_kg = float(np.clip(volume * 0.35 * pbr["density_kg_m3"], 0.02, 25.0))
            mass_prov = "volume_density_prior_assumed"

        obj_entry = {
            "id": oid,
            "category": item["category"],
            "graspable": bool(item["graspable"]),
            "gaussian_count": ocloud.count,
            "pose": {
                "position": [round(float(center[0]), 5), round(float(center[1]), 5), round(pos_z, 5)],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "dimensions_m": [round(float(d), 5) for d in dims],
            "bounds_world_min": [round(float(center[0] - 0.5 * dims[0]), 5), round(float(center[1] - 0.5 * dims[1]), 5), round(pos_z - 0.5 * float(dims[2]), 5)],
            "bounds_world_max": [round(float(center[0] + 0.5 * dims[0]), 5), round(float(center[1] + 0.5 * dims[1]), 5), round(pos_z + 0.5 * float(dims[2]), 5)],
            "snapped_to_support": snapped_to_support,
            "support_surface": "support_surface",
            "pbr": pbr_record,
            "physics": {
                "mass_kg": round(mass_kg, 5),
                "mass_provenance": mass_prov,
                "static_friction": pbr["static_friction"],
                "dynamic_friction": pbr["dynamic_friction"],
                "restitution": pbr["restitution"],
                "articulation": item.get("articulation", []),
            },
            "assets": {
                "glb": glb_path.relative_to(out).as_posix(),
                "obj": obj_path.relative_to(out).as_posix(),
                "mtl": mtl_path.relative_to(out).as_posix() if mtl_path else None,
                "collision_obj": col_path.relative_to(out).as_posix(),
                "collision_hulls": collision_hulls_rel,
                "collision_backend": collision_backend,
                "mesh_backend": mesh_used,
                "albedo_png": (obj_dir / baked_maps["albedo"]).relative_to(out).as_posix() if "albedo" in baked_maps else None,
                "roughness_png": (obj_dir / baked_maps["roughness"]).relative_to(out).as_posix() if "roughness" in baked_maps else None,
                "pbr_json": pbr_json.relative_to(out).as_posix(),
            },
        }
        objects_doc.append(obj_entry)
        manifest_objects.append({
            "name": oid,
            "prim_path": f"/World/Objects/{oid}",
            "category": item["category"],
            "graspable": bool(item["graspable"]),
            "mass_kg": round(mass_kg, 5),
            "deformable": "none",
        })

    # Build clean background (excised 3DGS + baked PBR support + coarse shell)
    bg_dir = out / "background"
    bg_dir.mkdir(parents=True, exist_ok=True)
    bg_ply_rel = None
    if background_mode in ("hybrid_gs", "both"):
        bg_ply = save_3dgs_ply(bg_dir / "background.ply", bg_cloud)
        bg_ply_rel = bg_ply.relative_to(out).as_posix()

    # Estimate support surface PBR from plane inliers
    inlier_mask = np.abs(bg_cloud.xyz[:, 2] - support_z) <= max(plane_threshold_m, 0.02) if bg_cloud.count > 0 else np.zeros(0, dtype=bool)
    support_cloud = bg_cloud.subset(inlier_mask) if np.any(inlier_mask) else bg_cloud
    support_pbr = estimate_pbr_material(support_cloud)

    smin = np.asarray(support_info["support_bounds_min"], dtype=np.float64)
    smax = np.asarray(support_info["support_bounds_max"], dtype=np.float64)
    if np.allclose(smax[:2] - smin[:2], 0.0):
        smin = np.array([-0.6, -0.6, support_z], dtype=np.float64)
        smax = np.array([0.6, 0.6, support_z], dtype=np.float64)

    sup_bmin = np.array([smin[0], smin[1], support_z - 0.04], dtype=np.float64)
    sup_bmax = np.array([smax[0], smax[1], support_z], dtype=np.float64)
    sv, sn, suv, sf = _box_mesh(sup_bmin, sup_bmax)
    sup_obj, _ = write_obj_mtl(bg_dir / "background_support.obj", sv, sn, suv, sf, material_name="bg_support_mat", pbr=support_pbr)
    sup_glb = write_glb_pbr(bg_dir / "background_support.glb", sv, sn, suv, sf, support_pbr, name="background_support")

    shell_glb_rel = None
    if background_mode in ("pbr_mesh", "both") and bg_cloud.count >= 8:
        bg_shell_pbr = estimate_pbr_material(bg_cloud)
        bv, bn, buv, bf = _voxelize_to_surface_mesh(bg_cloud.xyz, resolution=max(8, mesh_resolution - 2), smooth_iters=1)
        shell_glb = write_glb_pbr(bg_dir / "background_shell.glb", bv, bn, buv, bf, bg_shell_pbr, name="background_shell")
        shell_glb_rel = shell_glb.relative_to(out).as_posix()

    lighting = _estimate_environment_lighting(bg_cloud)
    lighting_path = bg_dir / "lighting_estimate.json"
    lighting_path.write_text(json.dumps(lighting, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pkg_id = (scene_id or src.stem).lower().replace(" ", "-")
    pkg_id = "".join(ch if (ch.isalnum() or ch in "_.-") else "-" for ch in pkg_id).strip("-._") or "scene-3dgs"

    scene_doc: dict[str, Any] = {
        "schema": "scene2sim/scene/2",
        "id": pkg_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "kind": "3dgs",
            "path": str(src),
            "sha256": _sha256_file(src),
            "scale_evidence": scale_evidence,
            "decomposition_mode": decomp_mode,
            "cleaning": clean_stats,
            "support_alignment": support_info,
        },
        "units": {"length": "m"},
        "up_axis": "Z",
        "background": {
            "mode": background_mode,
            "gaussian_count": bg_cloud.count,
            "gaussian_ply": bg_ply_rel,
            "support_height_m": round(support_z, 5),
            "support_bounds_min": [round(float(x), 5) for x in smin],
            "support_bounds_max": [round(float(x), 5) for x in smax],
            "support_obj": sup_obj.relative_to(out).as_posix(),
            "support_glb": sup_glb.relative_to(out).as_posix(),
            "shell_glb": shell_glb_rel,
            "support_pbr": support_pbr,
            "lighting": lighting,
        },
        "support_surfaces": [{
            "name": "support_surface",
            "prim_path": "/World/Background/support_surface",
            "height_m": round(support_z, 5),
            "bounds_min": [round(float(x), 5) for x in smin],
            "bounds_max": [round(float(x), 5) for x in smax],
        }],
        "objects": objects_doc,
    }

    scene_json_path = out / "scene.json"
    scene_json_path.write_text(json.dumps(scene_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    usda_path = write_scene_usda(scene_doc, out)
    mjcf_path = write_scene_mjcf(scene_doc, out)

    # Emit ras/scene-package/1 manifest
    files = []
    for p in sorted(out.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(out).as_posix()
        role = "root_usd" if rel == "scene.usda" else (
            "mjcf" if rel == "scene.xml" else (
                "background_3dgs" if rel == bg_ply_rel else "artifact"
            )
        )
        files.append({
            "path": rel,
            "sha256": _sha256_file(p),
            "bytes": p.stat().st_size,
            "role": role,
        })

    manifest = {
        "schema": "ras/scene-package/1",
        "id": pkg_id,
        "source": {
            "kind": "3dgs",
            "inputs": [{
                "path": src.name,
                "sha256": scene_doc["source"]["sha256"],
                "bytes": src.stat().st_size,
                "role": "3dgs_input",
            }],
            "scale_evidence": scale_evidence,
        },
        "producer": {
            "repo": "Roboparty/Scene2Sim",
            "version": "scene2sim-0.3.0",
            "command": f"scene2sim from-3dgs --background-mode {background_mode}",
        },
        "created_at": scene_doc["created_at"],
        "units": {"length": "m"},
        "up_axis": "Z",
        "entry": usda_path.name,
        "files": files,
        "objects": manifest_objects,
        "support_surfaces": [{
            "name": "support_surface",
            "prim_path": "/World/Background/support_surface",
            "height_m": round(support_z, 5),
        }],
        "simulators": ["isaacsim", "mujoco"],
        "background": {
            "mode": background_mode,
            "gaussian_ply": bg_ply_rel,
            "support_glb": sup_glb.relative_to(out).as_posix(),
            "shell_glb": shell_glb_rel,
        },
        "status": {"accepted": False, "deployed": False},
        "notes": (
            f"3DGS decomposed ({decomp_mode}) into {len(objects_doc)} editable PBR object(s) "
            f"+ {background_mode} background ({bg_cloud.count} background Gaussians). "
            "Inferred PBR/mass priors remain assumed until physics/visual verification passes."
        ),
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "scene_id": pkg_id,
        "out_dir": str(out),
        "decomposition_mode": decomp_mode,
        "background_mode": background_mode,
        "foreground_objects": len(objects_doc),
        "background_gaussians": bg_cloud.count,
        "entry_usd": str(usda_path),
        "entry_mjcf": str(mjcf_path),
        "manifest": str(manifest_path),
    }
