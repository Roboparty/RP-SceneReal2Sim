"""Deterministic, offline SKU and descriptor retrieval against one observed instance."""
from __future__ import annotations

from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

import numpy as np

from .consistency import load_view
from .inputs_adapter import sha256_file
from .instance_state import (
    document_hash, keep_static, read_json, require_text, state_issues,
    string_list, validate_contract, vector,
)
from .web_research import validate_bundle


def _rotation(quaternion):
    x, y, z, w = quaternion
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _scan_reference(path, alignment, tolerance):
    """Measure a segmented, metric world-space scan in the instance's own axes."""
    path = Path(path)
    if path.suffix.lower() == ".obj":
        vertices = []
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                fields = line.split()
                if fields[:1] == ["v"]:
                    vertices.append([float(v) for v in fields[1:4]])
        vertices = np.asarray(vertices, dtype=float)
    else:
        try:
            import trimesh
        except ImportError as exc:
            raise ValueError("Non-OBJ scan mesh loading requires trimesh") from exc
        vertices = np.asarray(trimesh.load(str(path), force="mesh", process=False).vertices)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError("Scan mesh requires finite XYZ vertices for a 3D instance")
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    box = alignment["measured_aabb_m"]
    drift = np.maximum(abs(lo - box["min"]), abs(hi - box["max"])) / alignment["world_extents_m"]
    if drift.max() > tolerance + 1e-12:
        raise ValueError("Scan mesh world bounds disagree with measured_aabb_m")
    pose = alignment["pose_world"]
    local = (vertices - pose["translation_m"]) @ _rotation(pose["quaternion_xyzw"])
    extents = np.ptp(local, axis=0)
    if np.any(extents <= 0):
        raise ValueError("Degenerate scan mesh dimensions")
    return dict(path=str(path), sha256=sha256_file(path), local_extents_m=extents.tolist(),
                world_min_m=lo.tolist(), world_max_m=hi.tolist(), max_bbox_edge_drift=float(drift.max()))


def _fit(alignment, dimensions):
    size = vector(dimensions, 3, "dimensions_m")
    if min(size) <= 0:
        raise ValueError("dimensions_m must be positive")
    if "scan_mesh" in alignment:
        observed = np.array(alignment["scan_mesh"]["local_extents_m"])
        predicted = np.array(size)
        frame = "instance_local_scan"
    else:
        observed = np.array(alignment["world_extents_m"])
        predicted = abs(_rotation(alignment["pose_world"]["quaternion_xyzw"])) @ size
        frame = "world_box_envelope"
    relative_error = abs(predicted - observed) / observed
    log_ratio = np.log(predicted) - np.log(observed)
    # Removing the mean log ratio discards uniform scaling for the aspect signal.
    if not np.isfinite(relative_error).all():
        raise ValueError("Dimension comparison exceeds numeric range")
    return dict(comparison_frame=frame, relative_error_xyz=relative_error.tolist(), max_relative_error=float(relative_error.max()),
                aspect_similarity=math.exp(-float(np.abs(log_ratio - log_ratio.mean()).max())),
                scale_similarity=math.exp(-abs(float(log_ratio.mean()))))


def _check_research(contract, path, tolerance, alignment):
    result = dict(identity_match="unknown", dimension_status="unavailable", comparisons=[],
                  unresolved=[], sources=[], details=[])
    if path is None:
        result["unresolved"].append("No web evidence supplied")
        return result
    path = Path(path)
    bundle = read_json(path)
    report = validate_bundle(bundle, path.parent)
    obj = next((o for o in report["objects"] if o["object_id"] == contract["object_id"]), None)
    if obj is None:
        raise ValueError("Web evidence does not contain the instance object_id")
    result.update(identity_match=obj["identity_match"], unresolved=obj["unresolved"], details=obj["details"],
                  bundle_sha256=document_hash(bundle))
    used = {record["source_id"] for record in obj["priors"] + obj["details"]}
    result["sources"] = [{k: src[k] for k in ("id", "url", "snapshot_sha256")}
                         for src in report["sources"] if src["id"] in used]
    for prior in obj["priors"]:
        row = {k: prior[k] for k in ("source_id", "dimensions_m", "dimension_kind", "ineligible_reasons")}
        if prior["model_eligible"]:
            row.update(_fit(alignment, prior["dimensions_m"]))
            row["within_tolerance"] = row["max_relative_error"] <= tolerance + 1e-12
        result["comparisons"].append(row)
    if any(c["object_id"] == contract["object_id"] for c in report["conflicts"]):
        result["dimension_status"] = "conflicting_priors"
    elif any("within_tolerance" in row for row in result["comparisons"]):
        matches = all(row.get("within_tolerance", True) for row in result["comparisons"])
        result["dimension_status"] = "compatible" if matches else "possible_variant_mismatch"
    return result


TRANSPARENT_PARAMETRIC_CATEGORIES = frozenset({
    "bottle", "water", "glass", "jar", "cup", "window", "pane", "door", "cabinet",
})
DEFAULT_MAX_TRIANGLES = 250_000


def _adapt_objaverse_schema21_row(record: dict) -> dict | None:
    """Adapt real certified Objaverse Schema 2.1 `asset_descriptors` row into unified catalog entry."""
    if str(record.get("status", "ACTIVE")).upper() != "ACTIVE":
        return None
    meta = json.loads(record["descriptor_json"]) if isinstance(record.get("descriptor_json"), str) else dict(record)
    obb = meta.get("obb_m") or {}
    dims = obb.get("size_m") or meta.get("native_bbox_m")
    if not dims or len(dims) != 3 or min(float(v) for v in dims) <= 0:
        return None
    tags = []
    for k in ("display_name", "subcategory", "semantic_tags", "synonyms", "material_tags", "color_tags"):
        v = meta.get(k)
        if isinstance(v, list):
            tags.extend(str(x) for x in v if x)
        elif isinstance(v, str) and v.strip():
            tags.append(v.strip())
    aid = str(record.get("asset_id") or meta.get("asset_id") or "")
    uri = f"objaverse://{aid.split(':', 1)[-1]}" if aid.startswith("objaverse:") else (meta.get("canonical_path") or aid)
    return {
        "id": aid,
        "category": str(record.get("category") or meta.get("category") or "object"),
        "tags": tags,
        "dimensions_m": [float(v) for v in dims],
        "uri": uri,
        "canonical_path": str(record.get("canonical_path") or meta.get("canonical_path") or ""),
        "triangle_count": int(meta.get("triangle_count") or 0),
        "quality_overall": int(record.get("quality_overall") or 0),
        "inventory": {
            "representation": "dynamic_mesh",
            "components": ["body"],
            "fill_state": "unknown",
            "open_state": "unknown",
            "transparency": "transparent" if any("glass" in t.lower() or "clear" in t.lower() for t in tags) else "opaque",
        },
    }


def _catalog(path, local, *, category_hint: str | None = None, max_sql_rows: int = 400):
    path = Path(path)
    if local:
        doc = read_json(path)
        rows = doc.get("assets") if isinstance(doc, dict) else doc
        if not isinstance(rows, list):
            raise ValueError("Local SKU catalog requires an assets list")
        yield from rows
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    raw = json.loads(line)
                    if "descriptor_json" in raw or ("obb_m" in raw and "dimensions_m" not in raw):
                        adapted = _adapt_objaverse_schema21_row(raw)
                        if adapted is not None:
                            yield adapted
                    else:
                        yield raw
    elif path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "assets" in tables:
                for record in db.execute("SELECT * FROM assets"):
                    row = dict(record)
                    for field in ("tags", "dimensions_m", "inventory"):
                        if isinstance(row.get(field), str):
                            row[field] = json.loads(row[field])
                    yield row
            elif "asset_descriptors" in tables:
                # Certified Objaverse LVIS Schema 2.1 SQLite index (46K+ assets)
                q_tokens = _tokens(category_hint or "")
                cat_noun = q_tokens[-1] if q_tokens else ""
                sql = (
                    "SELECT asset_id, category, quality_overall, status, canonical_path, descriptor_json "
                    "FROM asset_descriptors WHERE upper(status) = 'ACTIVE'"
                )
                params: list = []
                if cat_noun:
                    sql += " AND lower(category) LIKE ?"
                    params.append(f"%{cat_noun}%")
                sql += " ORDER BY quality_overall DESC LIMIT ?"
                params.append(int(max_sql_rows))
                for record in db.execute(sql, params):
                    adapted = _adapt_objaverse_schema21_row(dict(record))
                    if adapted is not None:
                        yield adapted
            else:
                raise ValueError("SQLite descriptor catalog must contain table 'assets' or 'asset_descriptors'")
    else:
        raise ValueError("Descriptor catalog must be JSONL or SQLite")


def _tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


def _candidate(c, research, raw, directory, local, tolerance, alignment):
    if not isinstance(raw, dict):
        raise ValueError("Catalog entry must be an object")
    uid = require_text(raw.get("id"), "catalog id")
    reasons = []
    tier = "local_sku_asset" if local else "retrieved_3d_asset"
    row = dict(id=uid, tier=tier, reasons=reasons)
    try:
        exact = bool(c.get("sku") and raw.get("sku") and
                     c["sku"].strip().casefold() == require_text(raw["sku"], "sku").strip().casefold())
        if (local or raw.get("sku")) and not exact:
            reasons.append("sku_mismatch")
        weak_web_identity = "bundle_sha256" in research and research["identity_match"] != "exact_product"
        if exact and (c.get("sku_identity", "exact_product") != "exact_product" or weak_web_identity):
            reasons.append("exact_identity_unverified")
        if exact and research["dimension_status"] in ("possible_variant_mismatch", "conflicting_priors"):
            reasons.append("unresolved_sku_dimensions")
        reasons.extend(state_issues(c, raw.get("inventory")))
        tags = string_list(raw.get("tags", []), "tags")
        terms = set(_tokens(" ".join([require_text(raw.get("category"), "category"), *tags])))
        query = _tokens(c["category"])
        coverage = len(set(query) & terms) / max(len(set(query)), 1)
        semantic = 1.0 if exact else coverage
        fit = _fit(alignment, raw.get("dimensions_m"))
        row.update(fit, semantic_match=semantic,
                   score=0.50*semantic + 0.25*fit["aspect_similarity"] + 0.25*fit["scale_similarity"])
        # A shared modifier such as "water" in "water heater" and "water bottle"
        # cannot substitute for a matching category noun (or catalog synonym tag).
        if not exact and (semantic < 0.5 or not query or query[-1] not in terms):
            reasons.append("weak_semantic_match")
        if fit["max_relative_error"] > tolerance + 1e-12:
            reasons.append("metric_mismatch")
        tri_count = int(raw.get("triangle_count") or 0)
        if tri_count > DEFAULT_MAX_TRIANGLES:
            reasons.append("excessive_triangle_count")
        if tri_count:
            row["triangle_count"] = tri_count
        if raw.get("path"):
            asset = (directory / require_text(raw["path"], "asset path")).resolve()
            if asset.suffix.lower() not in (".obj", ".glb", ".usd", ".usdc", ".usda") or not asset.is_file():
                reasons.append("missing_or_unsupported_mesh")
            else:
                row["asset_path"] = str(asset)
                if not reasons:
                    row["asset_sha256"] = sha256_file(asset)
                    if raw.get("sha256", row["asset_sha256"]) != row["asset_sha256"]:
                        reasons.append("asset_hash_mismatch")
        elif local:
            reasons.append("missing_local_mesh")
        else:
            uri = require_text(raw.get("uri"), "retrievable asset uri")
            parsed = urlsplit(uri)
            if parsed.scheme not in ("https", "objaverse") or not parsed.netloc:
                reasons.append("invalid_asset_uri")
            row["asset_uri"] = uri
        row["inventory"] = raw.get("inventory")
    except (TypeError, ValueError, OSError) as exc:
        reasons.append(str(exc))
    return row


def ground_asset(contract, *, web_research=None, local_catalog=None, descriptor_catalog=None,
                 source_view=None, scan_mesh=None, dimension_tolerance=0.15, allow_generation=True):
    c = validate_contract(contract)
    if not math.isfinite(dimension_tolerance) or not 0 <= dimension_tolerance < 1:
        raise ValueError("dimension_tolerance must be in [0, 1)")
    box = c["measured_aabb_m"]
    alignment = {k: c[k] for k in ("measured_aabb_m", "pose_world", "z_support_m")}
    alignment.update(units="m", up_axis="Z", world_extents_m=[b-a for a, b in zip(box["min"], box["max"])])
    if scan_mesh and not keep_static(c):
        alignment["scan_mesh"] = _scan_reference(scan_mesh, alignment, dimension_tolerance)
    research = _check_research(c, web_research, dimension_tolerance, alignment)
    result = dict(schema="scene2sim/asset-grounding/1", object_id=c["object_id"],
                  contract_sha256=document_hash(c), alignment=alignment, web_research=research,
                  dimension_tolerance=dimension_tolerance, candidates=[], selected=None)
    result["state_constraints"] = {k: c[k] for k in (
        "fill_state", "open_state", "transparency", "label_observed", "observed_components",
        "is_interactive", "organic_decor", "label_texture_sha256") if k in c}
    if keep_static(c):
        return dict(result, route="keep_in_static_nurec", reason="non_interactive_organic_decor")
    if source_view:
        view, _, _ = load_view(source_view, c["object_id"], c.get("source_view_sha256s"))
        alignment["source_view"] = dict(path=str(source_view), sha256=document_hash(view))
    for path, local in ((local_catalog, True), (descriptor_catalog, False)):
        if path is None:
            continue
        seen = set()
        directory = Path(path).resolve().parent
        for raw in _catalog(path, local, category_hint=c["category"]):
            row = _candidate(c, research, raw, directory, local, dimension_tolerance, alignment)
            if row["id"] in seen:
                raise ValueError(f"Duplicate catalog ID: {row['id']}")
            seen.add(row["id"])
            result["candidates"].append(row)
    # The same ordered ledger and winner for SQL and JSONL, independent of insertion order.
    result["candidates"].sort(key=lambda r: (r["tier"] != "local_sku_asset", -r.get("score", 0), r["id"]))
    best = next((r for r in result["candidates"] if not r["reasons"]), None)
    if best is not None:
        return dict(result, route=best["tier"], selected=best, reason="state_and_metric_compatible")
    cat_tokens = set(_tokens(c["category"]))
    is_transparent_rigid = (c.get("transparency") == "transparent") and bool(cat_tokens & TRANSPARENT_PARAMETRIC_CATEGORIES)
    if source_view and allow_generation and not is_transparent_rigid:
        return dict(result, route="image_to_3d_conditioned", generators=["Hunyuan3D-2", "TRELLIS"],
                    reason="condition_on_masked_view_then_register_mesh_to_scan")
    return dict(result, route="parametric_cad_with_source_texture",
                requires_omniglass=(c.get("transparency") == "transparent"),
                texture_status="source_view_available" if source_view else "source_view_required",
                reason=(
                    "transparent_rigid_container_prefers_omniglass_cad_over_image_to_3d"
                    if is_transparent_rigid
                    else "fit_parametric_geometry_to_scan_and_project_source_texture"
                ))
