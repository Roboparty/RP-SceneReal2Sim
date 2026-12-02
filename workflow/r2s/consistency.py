"""Compare two registered, hash-bound object crops on their original pixel grid."""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .instance_state import document_hash, is_sha256, read_json, state_issues, validate_contract


LIMITS = {
    "min_mask_iou": 0.85,
    "max_bbox_edge_drift": 0.10,
    "max_aspect_drift": 0.12,
    "max_rgb_hist_tv": 0.30,
    "max_lab_hist_tv": 0.30,
    "max_mean_delta_e76": 10.0,
    "max_registered_rgb_mae": 0.10,
    "max_luminance_mae": 0.08,
    "max_alpha_mae": 0.10,
}
HINTS = {
    "geometry": "Check camera registration, silhouette, support, pose and scale against the scan.",
    "materials": "Compare transmission, tint and exposure under the frozen lighting.",
    "state": "Reconcile the replacement component inventory with the instance observations.",
    "texture": "Reproject the observed label and surface colors from registered source views.",
}


def _raster(base, packet, field):
    name = packet.get(field)
    if not isinstance(name, str) or not name:
        raise ValueError(f"Missing {field} path")
    data = (base / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != packet.get(field + "_sha256"):
        raise ValueError(f"{field} SHA-256 mismatch")
    with Image.open(BytesIO(data)) as image:
        if field == "mask":
            values = np.asarray(image.convert("L"))
            if not np.isin(values, (0, 1, 255)).all():
                raise ValueError("Expected a binary object mask (0/1 or 0/255)")
            return values != 0
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        return np.asarray(image.convert("RGBA" if has_alpha else "RGB"))


def load_view(path, object_id, expected_hashes=None):
    """The camera digest identifies the intrinsics, extrinsics and source frame."""
    path = Path(path)
    p = read_json(path)
    if not isinstance(p, dict) or p.get("object_id") != object_id:
        raise ValueError("View object_id mismatch")
    if expected_hashes is not None and document_hash(p) not in expected_hashes:
        raise ValueError("Source view differs from frozen instance evidence")
    if not is_sha256(p.get("camera_sha256")):
        raise ValueError("Expected frozen camera_sha256")
    roi = p.get("crop_xywh")
    if (not isinstance(roi, list) or len(roi) != 4 or any(type(v) is not int for v in roi)
            or min(roi[:2]) < 0 or min(roi[2:]) <= 0):
        raise ValueError("Invalid original-frame crop_xywh")
    image, mask = (_raster(path.parent, p, field) for field in ("image", "mask"))
    if image.shape[:2] != mask.shape or mask.shape != (roi[3], roi[2]):
        raise ValueError("Image/mask pixel dimensions differ from crop_xywh")
    if not mask.any():
        raise ValueError("Empty object mask")
    return p, image, mask


def _bbox(mask):
    y, x = np.where(mask)
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1])


def _lab(rgb):
    # IEC sRGB -> linear RGB -> D65-normalized XYZ -> CIELAB.
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[.4124564, .2126729, .0193339],
                             [.3575761, .7151522, .1191920],
                             [.1804375, .0721750, .9503041]])
    xyz /= [0.95047, 1.0, 1.08883]
    delta = 6 / 29
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4 / 29)
    x, y, z = f.T
    return np.column_stack((116*y - 16, 500*(x - y), 200*(y - z)))


def _hist_tv(a, b, ranges):
    # Distribute samples across neighbouring bin centres so a one-count color
    # change at a hard boundary cannot turn identical-looking patches into a failure.
    def histogram(values, lo, hi):
        coordinate = np.clip((values - lo) * 16 / (hi - lo) - 0.5, 0, 15)
        left = coordinate.astype(int)
        fraction = coordinate - left
        counts = np.bincount(left, weights=1 - fraction, minlength=16)
        counts += np.bincount(np.minimum(left + 1, 15), weights=fraction, minlength=16)
        return counts / len(values)

    distances = []
    for channel, interval in enumerate(ranges):
        ah = histogram(a[:, channel], *interval)
        bh = histogram(b[:, channel], *interval)
        distances.append(np.abs(ah - bh).sum() / 2)
    return float(np.mean(distances))


def _metrics(source, render):
    _, src, sm = source
    _, dst, dm = render
    overlap = sm & dm
    a, b = _bbox(sm), _bbox(dm)
    size_a, size_b = a[2:] - a[:2], b[2:] - b[:2]
    sa, da = src[sm, :3] / 255., dst[dm, :3] / 255.
    sl, dl = _lab(sa), _lab(da)
    result = {
        "source_mask_pixels": int(sm.sum()), "render_mask_pixels": int(dm.sum()),
        "overlap_pixels": int(overlap.sum()),
        "source_bbox_xyxy": a.tolist(), "render_bbox_xyxy": b.tolist(),
        "mask_iou": float(overlap.sum() / (sm | dm).sum()),
        "bbox_edge_drift": float((abs(a - b) / np.tile(size_a, 2)).max()),
        "aspect_drift": float(abs((size_b[0]/size_b[1]) / (size_a[0]/size_a[1]) - 1)),
        "rgb_hist_tv": _hist_tv(sa, da, [(0, 1)] * 3),
        "lab_hist_tv": _hist_tv(sl, dl, [(0, 100.001), (-128, 128), (-128, 128)]),
        "mean_delta_e76": float(np.linalg.norm(sl.mean(axis=0) - dl.mean(axis=0))),
        "source_L_mean": float(sl[:, 0].mean()),
        "render_L_mean": float(dl[:, 0].mean()),
        "render_L_std": float(dl[:, 0].std()),
        "registered_rgb_mae": None, "luminance_mae": None, "alpha_mae": None,
    }
    if overlap.any():
        diff = (src[overlap, :3].astype(float) - dst[overlap, :3]) / 255.
        result["registered_rgb_mae"] = float(np.abs(diff).mean())
        # Rec.709 luma of the composited sRGB crops. A proxy for transparency in RGB.
        result["luminance_mae"] = float(np.abs(diff @ [.2126, .7152, .0722]).mean())
        if src.shape[2] == dst.shape[2] == 4:
            result["alpha_mae"] = float(np.abs(src[overlap, 3].astype(float) - dst[overlap, 3]).mean() / 255.)
    return result


def audit_consistency(contract, source_path, render_path):
    receipt = dict(schema="scene2sim/consistency/1", status="fail", metrics={}, limits=dict(LIMITS),
                   issues={}, remediation={})
    issues = receipt["issues"]
    try:
        validate_contract(contract)
        receipt.update(object_id=contract["object_id"], contract_sha256=document_hash(contract))
    except ValueError as exc:
        issues["state"] = [str(exc)]
    else:
        try:
            source = load_view(source_path, contract["object_id"], contract.get("source_view_sha256s"))
            render = load_view(render_path, contract["object_id"])
            for key, view in (("source", source), ("render", render)):
                receipt[key] = {k: view[0][k] for k in ("camera_sha256", "crop_xywh", "image_sha256", "mask_sha256")}
                receipt[key]["view_sha256"] = document_hash(view[0])
            state = state_issues(contract, render[0].get("inventory"))
            if state:
                issues["state"] = state
            for key in ("camera_sha256", "crop_xywh"):
                if source[0][key] != render[0][key]:
                    raise ValueError(f"Source and render {key} differ")
            m = receipt["metrics"] = _metrics(source, render)
            for domain, keys in (
                ("geometry", ("mask_iou", "bbox_edge_drift", "aspect_drift")),
                ("texture", ("rgb_hist_tv", "lab_hist_tv", "mean_delta_e76", "registered_rgb_mae")),
                ("materials", ("luminance_mae", "alpha_mae")),
            ):
                for key in keys:
                    value = m[key]
                    if value is None:
                        continue
                    fails = value < LIMITS["min_mask_iou"] if key == "mask_iou" else value > LIMITS["max_" + key]
                    if fails:
                        issues.setdefault(domain, []).append(key)
            if source[1].shape[2] == 4 and render[1].shape[2] == 3 and (source[1][source[2], 3] < 255).any():
                issues.setdefault("materials", []).append("missing_render_alpha")
            if contract.get("transparency") == "transparent":
                if m["render_L_mean"] > 84.0 and m["render_L_std"] < 8.0 and (m["render_L_mean"] - m["source_L_mean"]) > 12.0:
                    issues.setdefault("materials", []).append("suspected_opaque_white_glass_export")
                elif m["render_L_mean"] < 18.0 and m["source_L_mean"] > 35.0:
                    issues.setdefault("materials", []).append("suspected_dark_refraction_cutoff")
            if m["overlap_pixels"] == 0:
                receipt["transparency_evidence"] = "no_common_pixels"
            else:
                receipt["transparency_evidence"] = "paired_alpha_and_luma" if m["alpha_mae"] is not None else "registered_luma_only"
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            issues.setdefault("geometry", []).append(str(exc))
    receipt["remediation"] = {domain: HINTS[domain] for domain in issues}
    receipt["status"] = "fail" if issues else "pass"
    return receipt


def generate_turntable_cameras(
    center_xyz,
    size_xyz,
    *,
    azimuths_deg=(0.0, 90.0, 180.0, 270.0),
    elev_deg=22.0,
    include_top_down=True,
    top_elev_deg=65.0,
    fov_deg=35.0,
    image_size=512,
    margin=1.55,
):
    """Generate a deterministic, aspect-ratio-preserving multi-view turntable camera rig for a small object.

    Produces square (1:1) cameras orbiting `center_xyz` at azimuths + a steep top-down view
    so back-side geometry, handle orientation, aspect proportions, and cavity/fill states are
    all auditable from frozen source vs rendered views without perspective stretching.
    """
    import json
    import math

    cx, cy, cz = (float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2]))
    sx, sy, sz = (float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2]))
    radius = max(0.5 * math.sqrt(sx * sx + sy * sy + sz * sz), 0.02)
    half_fov = math.radians(max(float(fov_deg), 5.0) * 0.5)
    dist = (radius / math.tan(half_fov)) * float(margin)

    specs = [(f"az_{int(round(az)) % 360:03d}", float(az), float(elev_deg)) for az in azimuths_deg]
    if include_top_down:
        specs.append((f"top_{int(round(top_elev_deg)):02d}", float(azimuths_deg[0]) if azimuths_deg else 0.0, float(top_elev_deg)))

    cameras = []
    for view_id, az_deg, el_deg in specs:
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        ex = cx + dist * math.cos(el) * math.cos(az)
        ey = cy + dist * math.cos(el) * math.sin(az)
        ez = cz + dist * math.sin(el)
        cam = {
            "view_id": view_id,
            "eye_xyz": [round(ex, 6), round(ey, 6), round(ez, 6)],
            "target_xyz": [round(cx, 6), round(cy, 6), round(cz, 6)],
            "up_xyz": [0.0, 0.0, 1.0],
            "fov_deg": float(fov_deg),
            "width": int(image_size),
            "height": int(image_size),
            "azimuth_deg": az_deg,
            "elevation_deg": el_deg,
        }
        cam["camera_sha256"] = hashlib.sha256(
            json.dumps(cam, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        cameras.append(cam)
    return cameras


def letterbox_image(image, target_size=(512, 512), fill=(240, 240, 240)):
    """Resize an image into `target_size` while strictly preserving original visual aspect ratio."""
    tw, th = int(target_size[0]), int(target_size[1])
    w, h = image.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (tw, th), fill)
    scale = min(tw / float(w), th / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = image.convert("RGB").resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (tw, th), fill)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def audit_multiview_consistency(
    contract,
    view_pairs,
    *,
    min_views=2,
    min_pass_ratio=1.0,
    require_distinct_cameras=True,
):
    """Audit multiple registered views (e.g. 4 azimuths + top-down) of one small object.

    Catches back-side flattening, wrong 3D proportions/aspect ratios, missing handles,
    and hallucinated internal liquids/fills that single-view audits miss.
    """
    if not view_pairs:
        return {
            "schema": "scene2sim/multiview-consistency/1",
            "status": "fail",
            "views": [],
            "issues": {"geometry": ["no_views_supplied"]},
            "remediation": {"geometry": HINTS["geometry"]},
        }

    per_view = []
    seen_cams = set()
    dup_cams = []
    agg_issues: dict[str, set[str]] = {}

    for idx, pair in enumerate(view_pairs):
        if isinstance(pair, dict):
            vid = str(pair.get("view_id", f"view_{idx:02d}"))
            src_p, ren_p = pair["source_view"], pair["render_view"]
        else:
            vid = f"view_{idx:02d}"
            src_p, ren_p = pair[0], pair[1]
        rep = audit_consistency(contract, src_p, ren_p)
        rep["view_id"] = vid
        cam_hash = (rep.get("source") or {}).get("camera_sha256")
        if require_distinct_cameras and cam_hash:
            if cam_hash in seen_cams:
                dup_cams.append(vid)
                rep["issues"].setdefault("geometry", []).append("duplicate_camera_view")
                rep["status"] = "fail"
            seen_cams.add(cam_hash)
        for dom, codes in rep.get("issues", {}).items():
            agg_issues.setdefault(dom, set()).update(codes)
        per_view.append(rep)

    n_total = len(per_view)
    n_pass = sum(1 for r in per_view if r["status"] == "pass")
    pass_ratio = float(n_pass / n_total)
    if n_total < int(min_views):
        agg_issues.setdefault("geometry", set()).add("insufficient_view_count")
    if pass_ratio < float(min_pass_ratio):
        agg_issues.setdefault("geometry", set()).add("multiview_pass_ratio_below_threshold")

    ious = [r["metrics"]["mask_iou"] for r in per_view if "mask_iou" in r.get("metrics", {})]
    aspects = [r["metrics"]["aspect_drift"] for r in per_view if "aspect_drift" in r.get("metrics", {})]
    des = [r["metrics"]["mean_delta_e76"] for r in per_view if "mean_delta_e76" in r.get("metrics", {})]
    worst = min(per_view, key=lambda r: (r["status"] == "pass", r.get("metrics", {}).get("mask_iou", -1.0)))

    issues_out = {dom: sorted(codes) for dom, codes in agg_issues.items()}
    return {
        "schema": "scene2sim/multiview-consistency/1",
        "object_id": contract.get("object_id") if isinstance(contract, dict) else None,
        "status": "fail" if issues_out else "pass",
        "summary": {
            "views_total": n_total,
            "views_passed": n_pass,
            "pass_ratio": round(pass_ratio, 4),
            "distinct_cameras": len(seen_cams),
            "duplicate_camera_views": dup_cams,
            "min_mask_iou": round(min(ious), 4) if ious else None,
            "mean_mask_iou": round(float(np.mean(ious)), 4) if ious else None,
            "max_aspect_drift": round(max(aspects), 4) if aspects else None,
            "max_mean_delta_e76": round(max(des), 2) if des else None,
            "worst_view_id": worst["view_id"],
        },
        "views": per_view,
        "issues": issues_out,
        "remediation": {dom: HINTS[dom] for dom in issues_out if dom in HINTS},
    }
