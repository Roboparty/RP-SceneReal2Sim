"""Registered synthetic view pairs isolate geometry, texture, material and state errors."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow"))
from r2s.asset_grounding import ground_asset
from r2s.cli import main
from r2s.consistency import audit_consistency
from r2s.inputs_adapter import sha256_file
from r2s.instance_state import document_hash, read_json


def write(path, doc):
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def packet(directory, name, image, mask, inventory=None):
    png, seg = [directory / f"{name}_{key}.png" for key in ("rgb", "mask")]
    Image.fromarray(image).save(png)
    Image.fromarray(mask).save(seg)
    doc = dict(object_id="office_bottle", image=png.name, mask=seg.name,
               image_sha256=sha256_file(png), mask_sha256=sha256_file(seg),
               camera_sha256=document_hash({"test_camera": 1, "frame": 42}), crop_xywh=[8, 3, 48, 48])
    if inventory is not None:
        doc["inventory"] = inventory
    return write(directory / f"{name}.json", doc)


@pytest.fixture
def sample(tmp_path):
    c = read_json(Path(__file__).parent / "fixtures/nongfu550/office_instance.json")
    c.update(fill_state="empty", open_state="open", transparency="transparent")
    inventory = dict(representation="dynamic_mesh", components=["body"], fill_state="empty",
                     open_state="open", transparency="transparent")
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[8:40, 14:34] = 255
    image = np.full((48, 48, 3), 64, dtype=np.uint8)
    image[mask > 0] = [128, 128, 128]
    source = packet(tmp_path, "source", image, mask)
    c["source_view_sha256s"] = [document_hash(read_json(source))]
    return c, source, inventory, mask, image


def test_conditioned_route_and_cad_fallback(sample, tmp_path):
    c, source, _, _, _ = sample
    mesh = tmp_path / "scan.obj"
    mesh.write_text("v -0.028 -0.028 0\nv 0.028 -0.028 0\nv 0 0.028 0\nv 0 0 0.205\nf 1 2 3\nf 1 2 4\n")
    # Transparent rigid water bottle prefers OmniGlass CAD over Image-to-3D (avoids transparent reflection artifacts)
    trans_report = ground_asset(c, source_view=source, scan_mesh=mesh)
    assert trans_report["route"] == "parametric_cad_with_source_texture" and trans_report["selected"] is None
    assert trans_report["requires_omniglass"] is True
    assert trans_report["alignment"]["scan_mesh"]["sha256"] == sha256_file(mesh)
    assert trans_report["alignment"]["source_view"]["sha256"] == c["source_view_sha256s"][0]

    # Opaque concave/irregular object (e.g. ceramic mug with handle) routes to Image-to-3D conditioned on source view + scan
    opaque_c = dict(c, category="ceramic mug", transparency="opaque")
    report = ground_asset(opaque_c, source_view=source, scan_mesh=mesh)
    assert report["route"] == "image_to_3d_conditioned" and report["selected"] is None
    assert report["generators"] == ["Hunyuan3D-2", "TRELLIS"]
    assert report["alignment"]["scan_mesh"]["sha256"] == sha256_file(mesh)
    assert report["alignment"]["source_view"]["sha256"] == c["source_view_sha256s"][0]

    cad = ground_asset(opaque_c, source_view=source, allow_generation=False)
    assert cad["route"] == "parametric_cad_with_source_texture" and cad["texture_status"] == "source_view_available"


def test_objaverse_schema21_and_triangle_hygiene_and_opaque_glass_gate(sample, tmp_path):
    import sqlite3
    c, source, inv, mask, image = sample
    # 1. Certified Objaverse Schema 2.1 SQLite table `asset_descriptors` + triangle cap rejection
    db = tmp_path / "objaverse_v21.sqlite3"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE asset_descriptors (asset_id TEXT PRIMARY KEY, category TEXT, quality_overall INTEGER, "
        "status TEXT, canonical_path TEXT, descriptor_json TEXT)"
    )
    good_desc = {
        "asset_id": "objaverse:clean_mug",
        "display_name": "Grey Ceramic Mug",
        "obb_m": {"size_m": [0.056, 0.056, 0.205]},
        "material_tags": ["ceramic", "grey"],
        "triangle_count": 12000,
    }
    huge_desc = {
        "asset_id": "objaverse:huge_scan_mug",
        "display_name": "Photogrammetry Ceramic Mug",
        "obb_m": {"size_m": [0.056, 0.056, 0.205]},
        "material_tags": ["ceramic", "grey"],
        "triangle_count": 6231104,
    }
    conn.execute("INSERT INTO asset_descriptors VALUES (?,?,?,?,?,?)", ("objaverse:clean_mug", "mug", 85, "ACTIVE", "/data/clean.usdc", json.dumps(good_desc)))
    conn.execute("INSERT INTO asset_descriptors VALUES (?,?,?,?,?,?)", ("objaverse:huge_scan_mug", "mug", 95, "ACTIVE", "/data/huge.usdc", json.dumps(huge_desc)))
    conn.commit()
    conn.close()

    mug_c = dict(c, category="ceramic mug", transparency="opaque", fill_state="unknown", open_state="unknown", label_observed=False)
    mug_c.pop("sku", None)
    mug_c.pop("sku_identity", None)
    rep = ground_asset(mug_c, descriptor_catalog=db)
    assert rep["route"] == "retrieved_3d_asset"
    assert rep["selected"]["id"] == "objaverse:clean_mug"
    by_id = {r["id"]: r for r in rep["candidates"]}
    assert "excessive_triangle_count" in by_id["objaverse:huge_scan_mug"]["reasons"]

    # 2. Isaac Sim Blender opaque-white glass export detector
    white_render_img = image.copy()
    white_render_img[mask > 0] = [245, 245, 245]
    bad_render = packet(tmp_path, "render_white_glass", white_render_img, mask, inv)
    audit = audit_consistency(c, source, bad_render)
    assert audit["status"] == "fail"
    assert "suspected_opaque_white_glass_export" in audit["issues"].get("materials", [])


def test_audit_cli_determinism_and_state_only_failure(sample, tmp_path, capsys):
    c, source, inv, mask, image = sample
    render = packet(tmp_path, "render", image, mask // 255, inv)
    path = write(tmp_path / "contract.json", c)
    args = ["audit-consistency", "--contract", str(path), "--source-view", str(source), "--render-view", str(render)]
    receipts = []
    for i in range(2):
        out = tmp_path / f"{i}.json"
        assert main([*args, "--out", str(out)]) == 0
        receipts.append(out.read_bytes())
        assert json.loads(capsys.readouterr().out) == read_json(out)
    assert receipts[0] == receipts[1]
    passed = json.loads(receipts[0])
    assert passed["status"] == "pass" and passed["issues"] == {}
    assert passed["metrics"]["mask_iou"] == 1 and passed["metrics"]["mean_delta_e76"] == 0
    assert passed["metrics"]["source_mask_pixels"] == passed["metrics"]["overlap_pixels"] == 640
    assert passed["transparency_evidence"] == "registered_luma_only"
    inv["components"].extend(["inner_liquid", "lid", "label"])
    packet(tmp_path, "render", image, mask, inv)
    assert main(args) == 2
    failed = json.loads(capsys.readouterr().out)
    assert set(failed["issues"]) == set(failed["remediation"]) == {"state"}
    assert {"unverified_liquid", "unverified_closure", "unverified_label"} <= set(failed["issues"]["state"])


def test_module_entrypoint(sample, tmp_path):
    c, source, inv, mask, image = sample
    contract = write(tmp_path / "observed.json", c)
    render = packet(tmp_path, "render", image, mask, inv)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "workflow"))
    args = [sys.executable, "-m", "scene2sim", "audit-consistency", "--contract", str(contract),
            "--source-view", str(source), "--render-view", str(render)]
    for expected_code in (0, 2):
        result = subprocess.run(args, capture_output=True, text=True, env=env, check=False)
        assert result.returncode == expected_code, result.stderr
        assert json.loads(result.stdout)["status"] == ("pass" if expected_code == 0 else "fail")
        if expected_code == 0:
            packet(tmp_path, "render", image, mask, dict(inv, components=["body", "water_column"]))


@pytest.mark.parametrize("mode", ["shift", "slender", "hole", "disjoint"])
def test_silhouette_drift(sample, tmp_path, mode):
    c, source, inv, mask, image = sample
    if mode == "shift":
        mask = np.roll(mask, 4, axis=1)
    elif mode == "slender":
        mask[:, 28:] = 0
    elif mode == "hole":
        mask[12:32, 20:30] = 0
    else:
        mask[:] = 0
        mask[:, :10] = 255
    report = audit_consistency(c, source, packet(tmp_path, "out", image, mask, inv))
    geometry = report["issues"]["geometry"]
    assert report["status"] == "fail" and "mask_iou" in geometry
    assert ("bbox_edge_drift" in geometry) == (mode != "hole")
    if mode == "slender":
        assert "aspect_drift" in geometry
    if mode == "disjoint":
        assert report["metrics"]["registered_rgb_mae"] is None
        assert report["transparency_evidence"] == "no_common_pixels"


def test_color_drift_background_exclusion_and_quantization(sample, tmp_path):
    c, source, inv, mask, image = sample
    image[mask == 0] = [255, 0, 0]
    image[mask > 0] -= 1  # across a histogram bin boundary
    assert audit_consistency(c, source, packet(tmp_path, "small", image, mask, inv))["status"] == "pass"
    image[mask > 0] = [0, 0, 128]
    report = audit_consistency(c, source, packet(tmp_path, "blue", image, mask, inv))
    assert {"rgb_hist_tv", "lab_hist_tv", "mean_delta_e76"} <= set(report["issues"]["texture"])
    assert "luminance_mae" in report["issues"]["materials"]


def test_texture_permutation_with_same_histogram(sample, tmp_path):
    c, _, inv, mask, image = sample
    image[:, 24:] = 240
    source = packet(tmp_path, "split", image, mask)
    c["source_view_sha256s"] = [document_hash(read_json(source))]
    render = packet(tmp_path, "flipped", image[:, ::-1], mask, inv)
    report = audit_consistency(c, source, render)
    assert report["metrics"]["rgb_hist_tv"] == 0 and report["metrics"]["mean_delta_e76"] < 1e-8
    assert "registered_rgb_mae" in report["issues"]["texture"]


def test_alpha_mismatch_and_missing_alpha(sample, tmp_path):
    c, _, inv, mask, rgb = sample
    image = np.dstack([rgb, np.full_like(mask, 64)])
    source = packet(tmp_path, "translucent", image, mask)
    c["source_view_sha256s"] = [document_hash(read_json(source))]
    image[:, :, 3] = 255
    report = audit_consistency(c, source, packet(tmp_path, "opaque", image, mask, inv))
    assert report["issues"] == {"materials": ["alpha_mae"]}
    assert report["metrics"]["alpha_mae"] == pytest.approx(191/255)
    assert report["metrics"]["luminance_mae"] == 0
    assert report["transparency_evidence"] == "paired_alpha_and_luma"
    missing = audit_consistency(c, source, packet(tmp_path, "rgb", rgb, mask, inv))
    assert missing["issues"] == {"materials": ["missing_render_alpha"]}


@pytest.mark.parametrize("fault", ["camera", "roi", "id", "shape", "hash", "empty", "soft", "inventory", "contract"])
def test_invalid_evidence_fails_closed(sample, tmp_path, fault):
    c, source, inv, mask, image = sample
    if fault == "empty":
        mask.fill(0)
    if fault == "soft":
        mask[10, 20] = 127
    render = packet(tmp_path, "render", image, mask, inv)
    doc = read_json(render)
    if fault == "camera":
        doc["camera_sha256"] = "b"*64
    elif fault == "roi":
        doc["crop_xywh"][0] += 1
    elif fault == "id":
        doc["object_id"] = "another_bottle"
    elif fault == "shape":
        doc["crop_xywh"][2] = 14
    elif fault == "hash":
        doc["mask_sha256"] = "c"*64
    elif fault == "inventory":
        del doc["inventory"]
    elif fault == "contract":
        del c["provenance"]
    report = audit_consistency(c, source, write(render, doc))
    assert report["status"] == "fail" and report["remediation"]
    assert ("state" in report["issues"]) == (fault in ("inventory", "contract"))


def test_frozen_source_metadata_and_raster_drift(sample, tmp_path):
    c, source, inv, mask, image = sample
    render = packet(tmp_path, "render", image, mask, inv)
    doc = read_json(source)
    image[10:20] = 0
    src = tmp_path / doc["image"]
    Image.fromarray(image).save(src)
    assert "image SHA-256 mismatch" in audit_consistency(c, source, render)["issues"]["geometry"]
    doc["image_sha256"] = sha256_file(src)
    write(source, doc)
    assert "Source view differs from frozen instance evidence" in audit_consistency(c, source, render)["issues"]["geometry"]
    with pytest.raises(ValueError, match="frozen"):
        ground_asset(c, source_view=source)
