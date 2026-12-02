"""Instance observations and the component inventory shared by grounding and audit."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from .web_research import IDENTITIES


SCHEMA = "scene2sim/instance-state/1"
STATES = {
    "fill_state": ("empty", "partial", "full", "unknown"),
    "open_state": ("open", "closed", "unknown"),
    "transparency": ("transparent", "translucent", "opaque", "unknown"),
}
LIQUID = {"inner_liquid", "water_column", "water", "liquid", "contents"}
CLOSURE = {"cap", "lid", "closure", "bottle_cap"}
LABEL = {"label", "decal", "logo"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def document_hash(doc):
    """Hash parsed JSON independent of key order, indentation and line endings."""
    data = json.dumps(doc, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value


def is_sha256(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def vector(value, length, field):
    if not isinstance(value, list) or len(value) != length or not all(
        type(v) in (int, float) and math.isfinite(v) for v in value
    ):
        raise ValueError(f"{field} must contain {length} finite numbers")
    return value


def string_list(value, field):
    if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError(f"{field} must be an explicit list of names")
    if len(set(value)) != len(value):
        raise ValueError(f"{field} contains duplicate names")
    return value


def validate_contract(c):
    if not isinstance(c, dict) or c.get("schema") != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}")
    for field in ("object_id", "category"):
        require_text(c.get(field), field)
    if c.get("sku") is not None:
        require_text(c["sku"], "sku")
    if "sku_identity" in c and (not isinstance(c["sku_identity"], str) or c["sku_identity"] not in IDENTITIES):
        raise ValueError("Unrecognized sku_identity")
    if c.get("sku_identity") == "exact_product" and not c.get("sku"):
        raise ValueError("Exact SKU identity requires a SKU")
    box, pose, provenance = (c.get(k) for k in ("measured_aabb_m", "pose_world", "provenance"))
    if not all(isinstance(v, dict) for v in (box, pose, provenance)):
        raise ValueError("measured_aabb_m, pose_world and provenance must be objects")
    lo, hi = (vector(box.get(k), 3, k) for k in ("min", "max"))
    if any(a >= b or not math.isfinite(b - a) for a, b in zip(lo, hi)):
        raise ValueError("measured_aabb_m must have positive world-axis extents")
    vector([c.get("z_support_m")], 1, "z_support_m")
    vector(pose.get("translation_m"), 3, "translation_m")
    quat = vector(pose.get("quaternion_xyzw"), 4, "quaternion_xyzw")
    if abs(math.hypot(*quat) - 1) > 1e-5:
        raise ValueError("pose_world quaternion must have unit norm")
    for field, allowed in STATES.items():
        if c.get(field) not in allowed:
            raise ValueError(f"{field} must be one of {allowed}")
    if "label_observed" not in c or type(c["label_observed"]) not in (bool, type(None)):
        raise ValueError("label_observed must be true, false or null (unknown)")
    if c.get("label_texture_sha256") is not None and (
        c["label_observed"] is not True or not is_sha256(c["label_texture_sha256"])
    ):
        raise ValueError("label_texture_sha256 requires an observed label and SHA-256")
    for field in ("is_interactive", "organic_decor"):
        if type(c.get(field)) is not bool:
            raise ValueError(f"{field} must be boolean")
    observed = set(string_list(c.get("observed_components"), "observed_components"))
    if observed & LIQUID and c["fill_state"] in ("empty", "unknown"):
        raise ValueError("observed liquid contradicts fill_state")
    if observed & CLOSURE and c["open_state"] != "closed":
        raise ValueError("observed attached closure contradicts open_state")
    if observed & LABEL and c["label_observed"] is not True:
        raise ValueError("observed label contradicts label_observed")
    for field in ("geometry", "pose", "state"):
        require_text(provenance.get(field), "provenance." + field)
    if "source_view_sha256s" in c:
        digests = string_list(c["source_view_sha256s"], "source_view_sha256s")
        if not digests or not all(is_sha256(s) for s in digests):
            raise ValueError("source_view_sha256s requires one or more frozen view digests")
    return c


def keep_static(c):
    return c["organic_decor"] and not c["is_interactive"]


def state_issues(c, inventory):
    """Fail closed on undeclared state or extras, including baked-in visual features.

    Inventory names are canonical semantic roles, not arbitrary mesh node names.
    A full/partial liquid component can be represented by geometry or a baked feature.
    """
    if not isinstance(inventory, dict):
        return ["missing_component_inventory"]
    representation = inventory.get("representation")
    if representation == "static_nurec":
        if not keep_static(c) or inventory.get("components") != []:
            return ["invalid_static_inventory"]
        return []
    if representation != "dynamic_mesh":
        return ["missing_dynamic_inventory"]
    issues = ["organic_decor_must_remain_static"] if keep_static(c) else []
    for field in STATES:
        if inventory.get(field) != c[field]:
            issues.append(field + "_mismatch")
    try:
        components = set(string_list(inventory.get("components"), "components"))
    except ValueError:
        return issues + ["invalid_component_inventory"]
    if "body" not in components:
        issues.append("missing_body")
    allowed = set(c["observed_components"]) | {"body"}
    for roles, permitted, issue in (
        (LIQUID, c["fill_state"] in ("partial", "full"), "unverified_liquid"),
        (CLOSURE, c["open_state"] == "closed" and bool(allowed & CLOSURE), "unverified_closure"),
        (LABEL, c["label_observed"] is True, "unverified_label"),
    ):
        if permitted:
            allowed.update(roles)
        elif components & roles:
            issues.append(issue)
    if c["fill_state"] in ("full", "partial") and not components & LIQUID:
        issues.append("missing_observed_contents")
    if c["label_observed"] is True:
        if not components & LABEL:
            issues.append("missing_observed_label")
        elif not is_sha256(c.get("label_texture_sha256")) or inventory.get("label_texture_sha256") != c["label_texture_sha256"]:
            issues.append("unverified_label_artwork")
    issues.extend("unobserved_component:" + name for name in sorted(components - allowed))
    issues.extend("missing_observed_component:" + name for name in sorted(set(c["observed_components"]) - components))
    return issues
