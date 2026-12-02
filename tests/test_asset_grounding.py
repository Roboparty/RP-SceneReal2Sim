"""Controlled state, retrieval, and web-prior tests. The office dimensions are real;
catalog geometry, exact-identity bundles and component observations below are synthetic.
"""
import json
import math
from pathlib import Path
import sqlite3
import sys

import pytest

WORKFLOW = Path(__file__).resolve().parents[1] / "workflow"
sys.path.insert(0, str(WORKFLOW))
from r2s.asset_grounding import ground_asset
from r2s.cli import main
from r2s.inputs_adapter import sha256_file
from r2s.instance_state import read_json, state_issues, validate_contract

FIXTURE = Path(__file__).parent / "fixtures" / "nongfu550"
CONTRACT = FIXTURE / "office_instance.json"


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def c():
    return dict(read_json(CONTRACT), fill_state="empty", sku_identity="exact_product")


def inventory(c, *extras):
    return dict(representation="dynamic_mesh", components=["body", *extras],
                **{k: c[k] for k in ("fill_state", "open_state", "transparency")})


@pytest.mark.parametrize("field,value", [
    ("fill_state", "half"), ("open_state", None), ("transparency", True),
    ("measured_aabb_m", {"min": [0, 0, 0], "max": [0, 1, 1]}),
    ("z_support_m", float("nan")), ("pose_world", {"translation_m": [0, 0, 0], "quaternion_xyzw": [0]*4}),
    ("label_observed", 1), ("is_interactive", "false"), ("provenance", {}),
    ("source_view_sha256s", ["bad"]), ("observed_components", ["inner_liquid"]),
])
def test_invalid_contract(c, field, value):
    with pytest.raises(ValueError):
        validate_contract(dict(c, **{field: value}))


@pytest.mark.parametrize("fill", ["empty", "unknown", "partial", "full"])
def test_liquid_follows_instance_observation(c, fill):
    c["fill_state"] = fill
    for component in ("water_column", "inner_liquid"):
        issues = state_issues(c, inventory(c, component))
        assert ("unverified_liquid" in issues) == (fill in ("empty", "unknown"))
    assert bool(state_issues(c, inventory(c))) == (fill in ("partial", "full"))


def test_closures_labels_extras_and_static_decor(c):
    c["open_state"] = "open"
    for role, issue in (("lid", "unverified_closure"), ("logo", "unverified_label"),
                        ("straw", "unobserved_component:straw")):
        assert issue in state_issues(c, inventory(c, role))
    c.update(open_state="closed", label_observed=True, label_texture_sha256="a"*64,
             observed_components=["cap", "label"])
    asset = inventory(c, "cap", "label")
    assert "unverified_label_artwork" in state_issues(c, dict(asset, label_texture_sha256="b"*64))
    assert not state_issues(c, dict(asset, label_texture_sha256="a"*64))
    assert "missing_observed_component:cap" in state_issues(c, inventory(c, "label"))
    decor = dict(c, category="flowers", organic_decor=True, is_interactive=False)
    assert ground_asset(decor)["route"] == "keep_in_static_nurec"
    assert "organic_decor_must_remain_static" in state_issues(decor, asset)
    assert not state_issues(decor, dict(representation="static_nurec", components=[]))
    assert state_issues(c, dict(representation="static_nurec", components=[]))
    assert ground_asset(dict(decor, is_interactive=True))["route"] != "keep_in_static_nurec"


def test_real_fixture_and_cli(tmp_path, capsys):
    # The brief provides the dimensions and leaves all visual states unresolved.
    c = validate_contract(read_json(CONTRACT))
    from jsonschema import Draft202012Validator
    Draft202012Validator(read_json(WORKFLOW / "r2s" / "instance_state.schema.json")).validate(c)
    out = tmp_path / "ground.json"
    assert main(["ground-asset", "--contract", str(CONTRACT), "--web-research",
                 str(FIXTURE / "web_research.json"), "--out", str(out)]) == 0
    receipt = read_json(out)
    assert json.loads(capsys.readouterr().out) == receipt
    assert receipt["route"] == "parametric_cad_with_source_texture"
    assert receipt["texture_status"] == "source_view_required"
    assert receipt["alignment"]["world_extents_m"] == [2*0.028, 2*0.028, 0.205]
    web = receipt["web_research"]
    assert web["identity_match"] == "family" and web["dimension_status"] == "unavailable"
    assert "550 ml" in web["details"][0]["value"] and not web["comparisons"]
    assert web["sources"][0]["snapshot_sha256"] == sha256_file(FIXTURE / "annual_report_excerpt.txt")


def descriptor(c, uid="bottle", **overrides):
    row = dict(id=uid, category="water bottle", tags=[], dimensions_m=[.056, .056, .205],
               inventory=inventory(c), uri=f"objaverse://{uid}")
    return dict(row, **overrides)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def write_sqlite(path, rows):
    import contextlib
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE assets (id TEXT, category TEXT, tags TEXT, dimensions_m TEXT, inventory TEXT, uri TEXT)")
        for r in reversed(rows):
            db.execute("INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?)",
                       (r["id"], r["category"], json.dumps(r["tags"]), json.dumps(r["dimensions_m"]),
                        json.dumps(r["inventory"]), r["uri"]))
        db.commit()
    return path


def test_descriptor_backends_signals_and_ties(tmp_path, c):
    rows = [descriptor(c, "b"), descriptor(c, "a"),
            descriptor(c, "aspect", dimensions_m=[.059, .055, .20]),
            descriptor(c, "scale", dimensions_m=[.056*1.1, .056*1.1, .205*1.1]),
            descriptor(c, "semantic", category="bottle"),
            descriptor(c, "heater", category="water heater"),
            descriptor(c, "huge", dimensions_m=[.56, .56, 2.05]),
            descriptor(c, "full", inventory=inventory(dict(c, fill_state="full"), "water_column"))]
    reports = [ground_asset(c, descriptor_catalog=path) for path in (
        write_jsonl(tmp_path / "d.jsonl", rows), write_sqlite(tmp_path / "d.db", rows))]
    assert reports[0] == reports[1]
    report = reports[0]
    assert report["route"] == "retrieved_3d_asset" and report["selected"]["id"] == "a"
    results = {r["id"]: r for r in report["candidates"]}
    assert len(results) == len(rows)
    assert results["aspect"]["aspect_similarity"] < results["scale"]["aspect_similarity"]
    assert results["scale"]["scale_similarity"] < results["aspect"]["scale_similarity"]
    assert results["semantic"]["semantic_match"] < results["a"]["semantic_match"]
    assert "weak_semantic_match" in results["heater"]["reasons"]
    assert "metric_mismatch" in results["huge"]["reasons"]
    assert "unverified_liquid" in results["full"]["reasons"]


def local_variant(tmp_path, c):
    mesh = tmp_path / "bottle.obj"
    mesh.write_text("v 0 0 0\nv 0.056 0 0\nv 0 0.056 0.205\nf 1 2 3\n", encoding="ascii")
    return descriptor(c, "local", path=mesh.name, sku=c["sku"], sha256=sha256_file(mesh))


def test_local_precedence_state_variants_and_stale_assets(tmp_path, c):
    local = local_variant(tmp_path, c)
    full = dict(local, id="full", inventory=inventory(dict(c, fill_state="full"), "water_column"))
    wrong = dict(local, id="wrong", sku="农夫山泉 380ml 饮用天然水")
    catalog = write(tmp_path / "sku.json", {"assets": [full, local, wrong]})
    descriptors = write_jsonl(tmp_path / "d.jsonl", [descriptor(c)])
    args = dict(local_catalog=catalog, descriptor_catalog=descriptors)
    report = ground_asset(c, **args)
    assert report["route"] == "local_sku_asset" and report["selected"]["id"] == "local"
    assert "sku_mismatch" in next(r for r in report["candidates"] if r["id"] == "wrong")["reasons"]
    assert ground_asset(dict(c, fill_state="full"), **args)["selected"]["id"] == "full"
    (tmp_path / "bottle.obj").write_text("changed")
    report = ground_asset(c, **args)
    assert report["route"] == "retrieved_3d_asset"
    assert "asset_hash_mismatch" in next(r for r in report["candidates"] if r["id"] == "local")["reasons"]
    (tmp_path / "bottle.obj").unlink()
    assert ground_asset(c, local_catalog=catalog)["route"] == "parametric_cad_with_source_texture"


def synthetic_bundle(tmp_path, identity, heights, kind="object"):
    # Test-only issuer and snapshot. No dimensional claim is attributed to Nongfu Spring.
    snapshot = tmp_path / "synthetic.txt"
    snapshot.write_text(f"Synthetic single-bottle height(s) in mm: {heights}", encoding="ascii")
    priors = [dict(parameter="dimensions", status="sourced_prior", source_id="mock",
                   claim_locator="synthetic test", unit="mm", axis_order=["height", "width", "depth"],
                   value=[h, 56, 56], uncertainty_fraction=.03, dimension_kind=kind) for h in heights]
    return write(tmp_path / "web.json", {
        "schema": "real2sim.web-research/1", "queries": [{"id": "q", "query": "synthetic variant test"}],
        "sources": [dict(id="mock", url="https://example.invalid/mock", type="manufacturer",
                         title="Synthetic dimensions", publisher="Test fixture", retrieved_at="2026-12-02T00:00:00Z",
                         snapshot_path=snapshot.name, snapshot_sha256=sha256_file(snapshot))],
        "objects": [dict(object_id="office_bottle", identity_match=identity, unresolved=["synthetic test"], priors=priors)],
    })


@pytest.mark.parametrize("identity,heights,kind,status,accepted", [
    ("exact_product", [205], "object", "compatible", True),
    ("exact_product", [184.5], "object", "compatible", True),  # inclusive 10%
    ("exact_product", [165], "object", "possible_variant_mismatch", False),
    ("exact_product", [165, 205], "object", "conflicting_priors", False),
    ("exact_product", [480], "shipping_package", "unavailable", True),
    ("family", [205], "object", "compatible", False),
    ("category", [205], "object", "compatible", False),
    ("unknown", [205], "object", "unavailable", False),
])
def test_web_prior_routing(tmp_path, c, identity, heights, kind, status, accepted):
    web = synthetic_bundle(tmp_path, identity, heights, kind)
    catalog = write(tmp_path / "catalog.json", [local_variant(tmp_path, c)])
    report = ground_asset(c, local_catalog=catalog, web_research=web, dimension_tolerance=.10)
    assert report["web_research"]["dimension_status"] == status
    assert (report["route"] == "local_sku_asset") == accepted
    assert report["alignment"]["world_extents_m"][2] == .205
    if status == "possible_variant_mismatch":
        assert report["web_research"]["comparisons"][0]["max_relative_error"] == pytest.approx(40/205)


def test_rotated_metric_reference(tmp_path, c):
    c["measured_aabb_m"] = dict(min=[0, 0, 0], max=[.05, .10, .20])
    c["pose_world"]["quaternion_xyzw"] = [0, 0, math.sqrt(.5), math.sqrt(.5)]
    catalog = write_jsonl(tmp_path / "d.jsonl", [descriptor(c, dimensions_m=[.10, .05, .20])])
    assert ground_asset(c, descriptor_catalog=catalog, dimension_tolerance=0)["selected"]["id"] == "bottle"


def test_scan_mesh_disambiguates_rotated_round_envelope(tmp_path, c):
    import numpy as np
    theta = np.arange(8) * math.pi/4
    c["pose_world"]["quaternion_xyzw"] = [0, 0, math.sin(math.pi/8), math.cos(math.pi/8)]
    mesh = tmp_path / "segmented.obj"
    mesh.write_text("".join(f"v {0.028*math.cos(t)} {0.028*math.sin(t)} {z}\n"
                            for z in (0, .205) for t in theta))
    catalog = write_jsonl(tmp_path / "d.jsonl", [descriptor(c)])
    # Rotating the catalog *box* overestimates the bounds of an octagonal bottle.
    assert ground_asset(c, descriptor_catalog=catalog)["selected"] is None
    report = ground_asset(c, descriptor_catalog=catalog, scan_mesh=mesh)
    assert report["selected"]["comparison_frame"] == "instance_local_scan"
    assert report["selected"]["max_relative_error"] < 1e-9
    c["measured_aabb_m"]["min"][0] -= 1
    with pytest.raises(ValueError, match="world bounds"):
        ground_asset(c, descriptor_catalog=catalog, scan_mesh=mesh)


def test_target_sku_with_family_identity_stays_uncertain_without_web(tmp_path, c):
    catalog = write(tmp_path / "catalog.json", [local_variant(tmp_path, c)])
    report = ground_asset(dict(c, sku_identity="family"), local_catalog=catalog)
    assert report["selected"] is None
    assert "exact_identity_unverified" in report["candidates"][0]["reasons"]


def test_invalid_web_hash_and_catalog_are_errors(tmp_path, c):
    path = synthetic_bundle(tmp_path, "exact_product", [205])
    (tmp_path / "synthetic.txt").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        ground_asset(c, web_research=path)
    duplicate = write_jsonl(tmp_path / "dup.jsonl", [descriptor(c), descriptor(c)])
    with pytest.raises(ValueError, match="Duplicate"):
        ground_asset(c, descriptor_catalog=duplicate)
    missing = tmp_path / "missing.db"
    with pytest.raises(sqlite3.Error):
        ground_asset(c, descriptor_catalog=missing)
    assert not missing.exists()
