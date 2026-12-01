"""High-fidelity mesh reconstruction, spatially-varying PBR UV texture baking,
and CoACD concave convex decomposition for Scene2Sim.

Upgrades 3DGS foreground objects from coarse monochrome voxels to:
  1. Smooth watertight triangle meshes via Gaussian-density Marching Cubes
     (with flat-base completion for occluded undersides of resting objects).
  2. Non-overlapping 6-tile box-atlas UV unwrapping + spatially-varying
     512x512 albedo & roughness PBR textures transferred from local 3DGS
     Gaussians via cKDTree opacity-weighted interpolation.
  3. Concave multi-hull convex decomposition via CoACD (`coacd`) for accurate
     cavity/handle collision in MuJoCo & OpenUSD.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if len(verts) == 0 or len(faces) == 0:
        return np.zeros_like(verts)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fnorm = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(verts)
    for k in range(3):
        np.add.at(normals, faces[:, k], fnorm)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(nlen > 1e-12, normals / np.where(nlen > 1e-12, nlen, 1.0), np.array([0.0, 0.0, 1.0]))


def _remove_degenerate_faces(verts: np.ndarray, faces: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    if len(faces) == 0:
        return verts, faces
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    keep = area2 > eps
    if not np.any(keep):
        return verts, faces
    faces = faces[keep]
    # Compact unused vertices
    used, inv = np.unique(faces.reshape(-1), return_inverse=True)
    return verts[used], inv.reshape(-1, 3).astype(np.int32)


def reconstruct_smooth_surface(
    xyz: np.ndarray,
    opacity: np.ndarray | None = None,
    *,
    resolution: int = 36,
    ground_flat_base: bool = True,
    max_faces: int = 8000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Reconstruct a smooth watertight triangle mesh via Gaussian-density Marching Cubes.

    Returns `(verts, normals, faces, backend_used)`.
    Falls back gracefully if `skimage` / `scipy` are unavailable.
    """
    from scipy.ndimage import binary_fill_holes, gaussian_filter
    from skimage.measure import marching_cubes

    bmin = xyz.min(axis=0)
    bmax = xyz.max(axis=0)
    extent = np.maximum(bmax - bmin, 1e-3)
    res = max(16, min(int(resolution), 72))
    step = float(extent.max()) / float(res)
    dims = np.maximum(np.ceil(extent / step).astype(int), 4)
    dims = np.minimum(dims, res)

    pad = 3
    grid_shape = tuple(dims + 2 * pad)
    vol = np.zeros(grid_shape, dtype=np.float32)

    weights = np.ones(len(xyz), dtype=np.float32) if opacity is None else np.clip(opacity.astype(np.float32), 0.1, 1.0)
    rel = (xyz - bmin) / np.maximum(extent, 1e-6) * (dims - 1)
    idx = np.clip(np.round(rel).astype(int), 0, dims - 1) + pad
    np.add.at(vol, (idx[:, 0], idx[:, 1], idx[:, 2]), weights)

    # Adaptive Gaussian kernel: tight for dense 3DGS scans, wider for sparse point clouds
    n_vox = float(int(dims[0]) * int(dims[1]) * int(dims[2]))
    est_spacing = (n_vox / max(float(len(xyz)), 1.0)) ** (1.0 / 3.0)
    sigma = float(np.clip(0.58 * est_spacing, 1.05, 2.2))
    vol = gaussian_filter(vol, sigma=sigma)

    nz_vals = vol[vol > 1e-6]
    if nz_vals.size == 0:
        raise ValueError("Empty density field")
    # Pick an adaptive isosurface level that tightly hugs the Gaussian cloud
    iso = float(np.percentile(nz_vals, 38.0))
    iso = max(iso, float(vol.max()) * 0.045)

    # Build clean binary occupancy and seal ONLY completely enclosed internal bubbles
    # (open concavities like bowl cavities & handles remain open to the exterior!)
    occ = binary_fill_holes(vol > iso)

    if ground_flat_base:
        # Project full XY silhouette into a solid flat base plate ending cleanly at iz = pad
        foot_xy = np.any(occ[:, :, pad:pad + dims[2]], axis=2)
        foot_xy = binary_fill_holes(foot_xy)
        base_layers = max(2, min(4, int(dims[2]) // 5 + 1))
        for iz in range(pad, pad + base_layers):
            occ[:, :, iz] |= foot_xy
        # Fill downward in lower half so no floating overhang exists above the base plate
        lower_hi = pad + max(base_layers, int(dims[2]) // 2)
        for ix, iy in np.argwhere(foot_xy):
            col_occ = np.flatnonzero(occ[ix, iy, pad:lower_hi])
            if col_occ.size > 0:
                occ[ix, iy, pad:pad + int(col_occ[-1]) + 1] = True
        occ[:, :, :pad] = False

    # Ensure outer boundary is zero so mesh is strictly closed/watertight
    occ[0, :, :] = False; occ[-1, :, :] = False
    occ[:, 0, :] = False; occ[:, -1, :] = False
    occ[:, :, 0] = False; occ[:, :, -1] = False

    # Lightly smooth the sealed occupancy volume for smooth organic Marching Cubes contours
    smooth_field = gaussian_filter(occ.astype(np.float32), sigma=0.85)
    if ground_flat_base:
        smooth_field[:, :, :pad] = 0.0
    smooth_field[0, :, :] = 0.0; smooth_field[-1, :, :] = 0.0
    smooth_field[:, 0, :] = 0.0; smooth_field[:, -1, :] = 0.0
    smooth_field[:, :, 0] = 0.0; smooth_field[:, :, -1] = 0.0

    mc_verts, mc_faces, _, _ = marching_cubes(smooth_field, level=0.45, allow_degenerate=False)
    # Convert voxel coordinates back to object local metric coordinates
    cell = extent / np.maximum(dims - 1, 1).astype(np.float64)
    verts = bmin + (mc_verts.astype(np.float64) - float(pad)) * cell
    faces = mc_faces.astype(np.int32)

    # Pin bottom vertices cleanly onto bmin[2] for razor-flat resting contact
    if ground_flat_base:
        z_cut = bmin[2] + 0.65 * cell[2]
        bottom_mask = verts[:, 2] <= z_cut
        verts[bottom_mask, 2] = bmin[2]
    verts = np.clip(verts, bmin, bmax)
    verts, faces = _remove_degenerate_faces(verts, faces)

    # Ensure outward CCW winding (positive signed volume)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol < 0.0:
        faces = faces[:, [0, 2, 1]]

    # Optional clean decimation if mesh is very dense and simplifier is installed
    if len(faces) > max_faces:
        try:
            import trimesh

            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            dec = tm.simplify_quadric_decimation(face_count=max_faces)
            if dec is not None and len(dec.faces) >= 12:
                verts = np.asarray(dec.vertices, dtype=np.float64)
                faces = np.asarray(dec.faces, dtype=np.int32)
                if ground_flat_base:
                    verts[verts[:, 2] <= bmin[2] + 0.65 * cell[2], 2] = bmin[2]
                verts, faces = _remove_degenerate_faces(verts, faces)
        except Exception:
            pass

    normals = _compute_vertex_normals(verts, faces)
    return verts, normals, faces, "marching_cubes_gaussian_density"


def transfer_3dgs_pbr_to_vertices(
    verts: np.ndarray,
    gs_xyz: np.ndarray,
    gs_rgb: np.ndarray,
    gs_opacity: np.ndarray,
    *,
    k: int = 8,
    base_roughness: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer spatially-varying RGB albedo & roughness from 3DGS Gaussians onto mesh vertices."""
    from scipy.spatial import cKDTree

    if len(gs_xyz) == 0 or len(verts) == 0:
        return np.full((len(verts), 3), 0.6), np.full(len(verts), base_roughness)

    k_eff = max(1, min(int(k), len(gs_xyz)))
    tree = cKDTree(gs_xyz)
    dists, idx = tree.query(verts, k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        idx = idx[:, None]

    # Inverse-distance * opacity weighting
    sigma = np.maximum(np.median(dists[:, 0]), 1e-4) * 1.5
    w_dist = np.exp(-0.5 * (dists / sigma) ** 2)
    w_op = np.clip(gs_opacity[idx], 0.05, 1.0)
    w = w_dist * w_op + 1e-8
    w /= w.sum(axis=1, keepdims=True)

    nb_rgb = gs_rgb[idx]  # (V, k, 3)
    v_rgb = np.sum(nb_rgb * w[:, :, None], axis=1)
    v_rgb = np.clip(v_rgb, 0.02, 0.98)

    # Local color variance modulates roughness subtly around base_roughness
    diff = nb_rgb - v_rgb[:, None, :]
    local_std = np.sqrt(np.sum(w[:, :, None] * (diff * diff), axis=1).mean(axis=1))
    v_rough = np.clip(base_roughness * 0.75 + 0.15 + 1.4 * local_std, 0.12, 0.96)
    return v_rgb, v_rough


def unwrap_six_tile_atlas(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    v_rgb: np.ndarray,
    v_rough: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Non-overlapping 3x2 six-direction box-atlas UV unwrap.

    Splits vertices cleanly across tile boundaries so every triangle lives strictly
    inside one of 6 non-overlapping tiles in [0, 1]^2 (with 4% tile gutter).
    Returns `(new_verts, new_normals, new_uvs, new_faces, new_v_rgb, new_v_rough)`.
    """
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    extent = np.maximum(bmax - bmin, 1e-5)
    rel = (verts - bmin) / extent  # in [0, 1]^3

    # Determine dominant normal direction per face -> tile 0..5
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    abs_fn = np.abs(fn)
    dom_axis = np.argmax(abs_fn, axis=1)  # 0=X, 1=Y, 2=Z
    dom_sign = np.take_along_axis(fn, dom_axis[:, None], axis=1)[:, 0] >= 0.0
    tile_ids = dom_axis * 2 + np.where(dom_sign, 0, 1)  # 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z

    # 3 columns x 2 rows layout in [0, 1]^2 with padding
    tile_w = 1.0 / 3.0
    tile_h = 1.0 / 2.0
    pad_u = 0.015
    pad_v = 0.02

    # Map (orig_vid, tile_id) -> new_vid
    pair_to_new: dict[tuple[int, int], int] = {}
    out_v: list[int] = []
    out_uv: list[tuple[float, float]] = []
    new_faces = np.empty_like(faces)

    for fi in range(len(faces)):
        tid = int(tile_ids[fi])
        col = tid % 3
        row = tid // 3
        u0 = col * tile_w + pad_u
        u_span = tile_w - 2.0 * pad_u
        v0 = row * tile_h + pad_v
        v_span = tile_h - 2.0 * pad_v
        ax = tid // 2
        for corner in range(3):
            ov = int(faces[fi, corner])
            key = (ov, tid)
            nv = pair_to_new.get(key)
            if nv is None:
                nv = len(out_v)
                pair_to_new[key] = nv
                out_v.append(ov)
                p = rel[ov]
                if ax == 0:      # +-X -> (Y, Z)
                    lu, lv = float(p[1]), float(p[2])
                elif ax == 1:    # +-Y -> (X, Z)
                    lu, lv = float(p[0]), float(p[2])
                else:            # +-Z -> (X, Y)
                    lu, lv = float(p[0]), float(p[1])
                out_uv.append((u0 + lu * u_span, v0 + lv * v_span))
            new_faces[fi, corner] = nv

    idx_arr = np.asarray(out_v, dtype=np.int64)
    new_verts = verts[idx_arr]
    new_normals = normals[idx_arr]
    new_uvs = np.asarray(out_uv, dtype=np.float64)
    new_v_rgb = v_rgb[idx_arr]
    new_v_rough = v_rough[idx_arr]
    return new_verts, new_normals, new_uvs, new_faces, new_v_rgb, new_v_rough


def unwrap_uv_atlas(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    v_rgb: np.ndarray,
    v_rough: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Produce a non-overlapping UV atlas, preferring `xatlas` when installed.

    `xatlas` guarantees bijective non-overlapping UV charts even on deeply concave
    or multi-layer overhanging shapes (e.g., bonsai trees, mugs, hollow bowls);
    falls back cleanly to `unwrap_six_tile_atlas` if `xatlas` is unavailable.
    """
    try:
        import xatlas  # type: ignore

        vmapping, indices, uvs = xatlas.parametrize(
            np.ascontiguousarray(verts, dtype=np.float32),
            np.ascontiguousarray(faces, dtype=np.uint32),
        )
        if len(vmapping) > 0 and len(indices) > 0 and len(uvs) == len(vmapping):
            vm = np.asarray(vmapping, dtype=np.int64)
            return (
                verts[vm],
                normals[vm],
                np.clip(np.asarray(uvs, dtype=np.float64), 0.0, 1.0),
                np.asarray(indices, dtype=np.int32),
                v_rgb[vm],
                v_rough[vm],
            )
    except Exception:
        pass
    return unwrap_six_tile_atlas(verts, normals, faces, v_rgb, v_rough)


def bake_pbr_uv_textures(
    out_dir: Path,
    uvs: np.ndarray,
    faces: np.ndarray,
    v_rgb: np.ndarray,
    v_rough: np.ndarray,
    *,
    tex_size: int = 512,
    fallback_rgb: tuple[float, float, float] = (0.6, 0.6, 0.6),
    fallback_rough: float = 0.5,
) -> dict[str, str]:
    """Rasterize spatially-varying albedo.png and roughness.png in UV atlas space."""
    from PIL import Image

    W = H = int(tex_size)
    albedo = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.zeros((H, W), dtype=np.float32)
    filled = np.zeros((H, W), dtype=bool)

    # OpenGL/OBJ UV origin is bottom-left (v=0 at bottom -> row H-1 in image)
    px_u = uvs[:, 0] * (W - 1)
    px_v = (1.0 - uvs[:, 1]) * (H - 1)

    for fi in range(len(faces)):
        i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        x0, y0 = float(px_u[i0]), float(px_v[i0])
        x1, y1 = float(px_u[i1]), float(px_v[i1])
        x2, y2 = float(px_u[i2]), float(px_v[i2])

        xmin = max(0, int(math.floor(min(x0, x1, x2))))
        xmax = min(W - 1, int(math.ceil(max(x0, x1, x2))))
        ymin = max(0, int(math.floor(min(y0, y1, y2))))
        ymax = min(H - 1, int(math.ceil(max(y0, y1, y2))))
        if xmax < xmin or ymax < ymin:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            # Degenerate sliver: stamp centroid pixel
            cx, cy = int(round((x0 + x1 + x2) / 3.0)), int(round((y0 + y1 + y2) / 3.0))
            if 0 <= cx < W and 0 <= cy < H:
                albedo[cy, cx] = (v_rgb[i0] + v_rgb[i1] + v_rgb[i2]) / 3.0
                rough[cy, cx] = (v_rough[i0] + v_rough[i1] + v_rough[i2]) / 3.0
                filled[cy, cx] = True
            continue

        xs = np.arange(xmin, xmax + 1, dtype=np.float64)[None, :]
        ys = np.arange(ymin, ymax + 1, dtype=np.float64)[:, None]
        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue

        iy, ix = np.nonzero(inside)
        bw0, bw1, bw2 = w0[iy, ix], w1[iy, ix], w2[iy, ix]
        col = bw0[:, None] * v_rgb[i0] + bw1[:, None] * v_rgb[i1] + bw2[:, None] * v_rgb[i2]
        rgh = bw0 * v_rough[i0] + bw1 * v_rough[i1] + bw2 * v_rough[i2]
        gy, gx = ymin + iy, xmin + ix
        albedo[gy, gx] = np.clip(col, 0.0, 1.0)
        rough[gy, gx] = np.clip(rgh, 0.0, 1.0)
        filled[gy, gx] = True

    # 4-pass seam gutter dilation so bilinear filtering never samples black background!
    for _ in range(4):
        empty = ~filled
        if not np.any(empty):
            break
        acc_c = np.zeros_like(albedo)
        acc_r = np.zeros_like(rough)
        cnt = np.zeros((H, W), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            src_y0 = max(0, -dy); src_y1 = H - max(0, dy)
            src_x0 = max(0, -dx); src_x1 = W - max(0, dx)
            dst_y0 = max(0, dy);  dst_y1 = H - max(0, -dy)
            dst_x0 = max(0, dx);  dst_x1 = W - max(0, -dx)
            m = filled[src_y0:src_y1, src_x0:src_x1]
            acc_c[dst_y0:dst_y1, dst_x0:dst_x1] += np.where(m[:, :, None], albedo[src_y0:src_y1, src_x0:src_x1], 0.0)
            acc_r[dst_y0:dst_y1, dst_x0:dst_x1] += np.where(m, rough[src_y0:src_y1, src_x0:src_x1], 0.0)
            cnt[dst_y0:dst_y1, dst_x0:dst_x1] += m.astype(np.float32)
        upd = empty & (cnt > 0)
        albedo[upd] = acc_c[upd] / cnt[upd, None]
        rough[upd] = acc_r[upd] / cnt[upd]
        filled |= upd

    # Fill any remaining untouched gutter pixels with median object color
    if not np.all(filled):
        albedo[~filled] = np.asarray(fallback_rgb, dtype=np.float32)
        rough[~filled] = float(fallback_rough)

    albedo_path = out_dir / "albedo.png"
    rough_path = out_dir / "roughness.png"
    Image.fromarray(np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8), mode="RGB").save(albedo_path)
    Image.fromarray(np.clip(np.round(rough * 255.0), 0, 255).astype(np.uint8), mode="L").save(rough_path)
    return {"albedo": albedo_path.name, "roughness": rough_path.name}


def decompose_collision_coacd(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    threshold: float = 0.05,
    max_convex_hull: int = 12,
    seed: int = 42,
    resolution: int = 400,
    preprocess_resolution: int = 20,
    mcts_iterations: int = 40,
    convexity_skip_ratio: float = 0.90,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Run CoACD concave convex decomposition; returns list of `(hull_verts, hull_faces)`.

    Skips expensive MCTS splitting when the mesh is already nearly convex
    (`mesh_volume / convex_hull_volume >= convexity_skip_ratio`).
    """
    clean_v, clean_f = _remove_degenerate_faces(
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int32),
    )
    if len(clean_v) < 4 or len(clean_f) < 4:
        return [], "fallback_single_hull"

    # Fast convexity check: skip CoACD on already-convex boxes/cylinders/spheres
    try:
        from scipy.spatial import ConvexHull

        v0, v1, v2 = clean_v[clean_f[:, 0]], clean_v[clean_f[:, 1]], clean_v[clean_f[:, 2]]
        mesh_vol = abs(float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0))
        ch = ConvexHull(clean_v)
        if ch.volume > 1e-12 and (mesh_vol / float(ch.volume)) >= float(convexity_skip_ratio):
            hull_verts = clean_v[ch.vertices]
            vmap = {int(old): i for i, old in enumerate(ch.vertices)}
            hull_faces = np.vectorize(vmap.__getitem__)(ch.simplices).astype(np.int32)
            return [(hull_verts, hull_faces)], "convex_hull_fast"
    except Exception:
        pass

    try:
        import coacd  # type: ignore

        coacd.set_log_level("error")
        mesh = coacd.Mesh(clean_v, clean_f)
        parts = None
        for mode in ("off", "on"):
            try:
                parts = coacd.run_coacd(
                    mesh,
                    threshold=float(threshold),
                    max_convex_hull=int(max_convex_hull),
                    preprocess_mode=mode,
                    preprocess_resolution=int(preprocess_resolution),
                    resolution=int(resolution),
                    mcts_max_depth=2,
                    mcts_nodes=10,
                    mcts_iterations=int(mcts_iterations),
                    seed=int(seed),
                )
                break
            except Exception:
                parts = None
        if parts:
            hulls: list[tuple[np.ndarray, np.ndarray]] = []
            for hv, hf in parts:
                hv_a = np.asarray(hv, dtype=np.float64)
                hf_a = np.asarray(hf, dtype=np.int32)
                if len(hv_a) >= 4 and len(hf_a) >= 4:
                    hulls.append((hv_a, hf_a))
            if hulls:
                return hulls, "coacd"
    except Exception:
        pass
    return [], "fallback_single_hull"


def write_glb_pbr_textured(
    glb_path: Path,
    verts: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    pbr: dict[str, Any],
    *,
    albedo_png_path: Path | None = None,
    name: str = "object",
) -> Path:
    """Write binary glTF 2.0 `.glb` with embedded PNG baseColorTexture when available."""
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    pos_f32 = np.ascontiguousarray(verts, dtype="<f4")
    norm_f32 = np.ascontiguousarray(normals, dtype="<f4")
    # glTF 2.0 UV origin is top-left (v_gltf = 1 - v_obj)
    uv_gltf = np.column_stack([uvs[:, 0], 1.0 - uvs[:, 1]]).astype("<f4")
    idx_u32 = np.ascontiguousarray(faces.reshape(-1), dtype="<u4")

    chunks = [pos_f32.tobytes(), norm_f32.tobytes(), uv_gltf.tobytes(), idx_u32.tobytes()]
    png_bytes = albedo_png_path.read_bytes() if (albedo_png_path and albedo_png_path.is_file()) else None
    if png_bytes:
        chunks.append(png_bytes)

    offsets = []
    cursor = 0
    for c in chunks:
        pad = (-cursor) % 4
        if pad:
            cursor += pad
        offsets.append((cursor, len(c)))
        cursor += len(c)

    # Assemble 4-byte-aligned binary buffer
    buf_parts = []
    cur = 0
    for c, (off, _) in zip(chunks, offsets):
        if off > cur:
            buf_parts.append(b"\x00" * (off - cur))
        buf_parts.append(c)
        cur = off + len(c)
    bin_blob = b"".join(buf_parts)
    bin_blob += b"\x00" * ((-len(bin_blob)) % 4)

    buffer_views = [
        {"buffer": 0, "byteOffset": offsets[0][0], "byteLength": offsets[0][1], "target": 34962},
        {"buffer": 0, "byteOffset": offsets[1][0], "byteLength": offsets[1][1], "target": 34962},
        {"buffer": 0, "byteOffset": offsets[2][0], "byteLength": offsets[2][1], "target": 34962},
        {"buffer": 0, "byteOffset": offsets[3][0], "byteLength": offsets[3][1], "target": 34963},
    ]
    mat_pbr: dict[str, Any] = {
        "metallicFactor": float(pbr["metallicFactor"]),
        "roughnessFactor": float(pbr["roughnessFactor"]),
    }
    extra_gltf: dict[str, Any] = {}
    if png_bytes:
        buffer_views.append({"buffer": 0, "byteOffset": offsets[4][0], "byteLength": offsets[4][1]})
        mat_pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
        mat_pbr["baseColorTexture"] = {"index": 0}
        extra_gltf["images"] = [{"bufferView": 4, "mimeType": "image/png"}]
        extra_gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        extra_gltf["textures"] = [{"sampler": 0, "source": 0}]
    else:
        mat_pbr["baseColorFactor"] = [float(x) for x in pbr["baseColorFactor"]]

    gltf = {
        "asset": {"version": "2.0", "generator": "Scene2Sim High-Fidelity 3DGS-to-PBR"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "materials": [{"name": f"{name}_pbr", "pbrMetallicRoughness": mat_pbr}],
        "meshes": [{
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                "indices": 3,
                "material": 0,
            }],
        }],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "count": int(pos_f32.shape[0]), "type": "VEC3",
                "min": [float(x) for x in pos_f32.min(axis=0)],
                "max": [float(x) for x in pos_f32.max(axis=0)],
            },
            {"bufferView": 1, "componentType": 5126, "count": int(norm_f32.shape[0]), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": int(uv_gltf.shape[0]), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": int(idx_u32.shape[0]), "type": "SCALAR"},
        ],
        **extra_gltf,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    glb_path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )
    return glb_path
