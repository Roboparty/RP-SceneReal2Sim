"""End-to-end CPU tests for Scene2Sim multi-input, 3DGS-to-PBR+background,
Digital Cousins, isolated refinement, Sim-in-the-Loop verify, and CLI."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

WORKFLOW_DIR = Path(__file__).resolve().parents[1] / "workflow"
if str(WORKFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_DIR))

import scene2sim
from r2s.cli import main as cli_main
from r2s.cousins import generate_digital_cousins
from r2s.gs_to_pbr import GaussianCloud, convert_3dgs_to_pbr_scene, load_3dgs, save_3dgs_ply
from r2s.inputs_adapter import freeze_input_manifest, validate_input_manifest
from r2s.scene_refine import apply_object_refinement
from r2s.sim_verify import verify_scene


def _make_synthetic_tabletop_3dgs(seed: int = 7, with_labels: bool = False) -> GaussianCloud:
    """Create a realistic tabletop 3DGS: wood table plane at z=0 + red mug + blue box + floaters."""
    rng = np.random.default_rng(seed)

    # Support table plane (z ~ 0.0, x in [-0.5, 0.5], y in [-0.4, 0.4])
    tx = rng.uniform(-0.5, 0.5, 450)
    ty = rng.uniform(-0.4, 0.4, 450)
    tz = rng.normal(0.0, 0.002, 450)
    t_xyz = np.column_stack([tx, ty, tz])
    t_rgb = np.clip(np.array([0.62, 0.46, 0.30]) + rng.normal(0, 0.02, (450, 3)), 0.05, 0.95)
    t_lbl = np.zeros(450, dtype=np.int32)

    # Foreground object 1: red mug centered around (-0.18, 0.05, z in [0.02, 0.14])
    o1_xyz = rng.uniform([-0.23, 0.00, 0.02], [-0.13, 0.10, 0.14], (120, 3))
    o1_rgb = np.clip(np.array([0.82, 0.14, 0.12]) + rng.normal(0, 0.02, (120, 3)), 0.05, 0.98)
    o1_lbl = np.full(120, 1, dtype=np.int32)

    # Foreground object 2: blue block centered around (0.18, -0.05, z in [0.02, 0.12])
    o2_xyz = rng.uniform([0.12, -0.11, 0.02], [0.24, 0.01, 0.12], (110, 3))
    o2_rgb = np.clip(np.array([0.12, 0.32, 0.85]) + rng.normal(0, 0.02, (110, 3)), 0.05, 0.98)
    o2_lbl = np.full(110, 2, dtype=np.int32)

    # Transparent floater noise (should be removed by opacity filter)
    f_xyz = rng.uniform([-0.3, -0.3, 0.4], [0.3, 0.3, 0.8], (25, 3))
    f_rgb = np.full((25, 3), 0.5)
    f_lbl = np.zeros(25, dtype=np.int32)

    xyz = np.vstack([t_xyz, o1_xyz, o2_xyz, f_xyz])
    rgb = np.vstack([t_rgb, o1_rgb, o2_rgb, f_rgb])
    opacity = np.concatenate([np.full(450 + 120 + 110, 0.92), np.full(25, 0.02)])
    scales = np.full((xyz.shape[0], 3), 0.008)
    rotations = np.column_stack([np.ones(xyz.shape[0]), np.zeros((xyz.shape[0], 3))])
    labels = np.concatenate([t_lbl, o1_lbl, o2_lbl, f_lbl]) if with_labels else None

    return GaussianCloud(xyz=xyz, rgb=rgb, opacity=opacity, scales=scales, rotations=rotations, labels=labels)


def _write_splat(path: Path, cloud: GaussianCloud) -> Path:
    dt = np.dtype([("pos", "<3f4"), ("scale", "<3f4"), ("rgba", "4u1"), ("rot", "4u1")])
    arr = np.zeros(cloud.count, dtype=dt)
    arr["pos"] = cloud.xyz.astype(np.float32)
    arr["scale"] = cloud.scales.astype(np.float32)
    arr["rgba"][:, :3] = np.clip(cloud.rgb * 255.0, 0, 255).astype(np.uint8)
    arr["rgba"][:, 3] = np.clip(cloud.opacity * 255.0, 0, 255).astype(np.uint8)
    arr["rot"] = np.clip(cloud.rotations * 128.0 + 128.0, 0, 255).astype(np.uint8)
    path.write_bytes(arr.tobytes())
    return path


def test_multimodal_ingest_and_hash_drift_detection(tmp_path: Path):
    # 1. 3DGS PLY modality auto-detection + metadata peek
    cloud = _make_synthetic_tabletop_3dgs()
    ply_path = save_3dgs_ply(tmp_path / "table.ply", cloud)
    m_path = tmp_path / "gs_input_manifest.json"
    doc = freeze_input_manifest(m_path, [ply_path])
    assert doc["modality"] == "3dgs"
    assert doc["inputs"][0]["ply_meta"]["is_3dgs"] is True
    assert doc["inputs"][0]["ply_meta"]["vertex_count"] == cloud.count
    check = validate_input_manifest(m_path)
    assert check["valid"] is True and check["verified_files"] == 1

    # 2. Mutating input triggers hash drift
    ply_path.write_bytes(ply_path.read_bytes() + b"\x00")
    drift = validate_input_manifest(m_path)
    assert drift["valid"] is False
    assert any("Hash drift" in e for e in drift["errors"])

    # 3. Single image + RGBD + Floorplan auto-detection
    from PIL import Image

    img1 = tmp_path / "rgb_0.png"
    img2 = tmp_path / "rgb_1.png"
    Image.new("RGB", (64, 48), (120, 80, 40)).save(img1)
    Image.new("RGB", (64, 48), (120, 80, 40)).save(img2)
    depth1 = tmp_path / "depth_0.npy"
    np.save(depth1, np.ones((48, 64), dtype=np.float32))

    single = freeze_input_manifest(tmp_path / "single.json", [img1])
    assert single["modality"] == "single_image"
    assert single["inputs"][0]["image_size"] == [64, 48]

    mv = freeze_input_manifest(tmp_path / "mv.json", [img1, img2])
    assert mv["modality"] == "multi_view"

    rgbd = freeze_input_manifest(tmp_path / "rgbd.json", [img1], depth_inputs=[depth1])
    assert rgbd["modality"] == "rgbd"
    assert rgbd["scale_evidence"] == "rgbd_metric"

    fp_json = tmp_path / "home.json"
    fp_json.write_text(json.dumps({"rooms": [{"id": "living"}]}), encoding="utf-8")
    fp = freeze_input_manifest(tmp_path / "fp_manifest.json", [fp_json])
    assert fp["modality"] == "floorplan"


def test_3dgs_loaders_roundtrip_ply_splat_npz(tmp_path: Path):
    cloud = _make_synthetic_tabletop_3dgs(with_labels=True)
    ply_p = save_3dgs_ply(tmp_path / "scene.ply", cloud)
    loaded_ply = load_3dgs(ply_p)
    assert loaded_ply.count == cloud.count
    assert np.allclose(loaded_ply.xyz, cloud.xyz, atol=1e-4)
    assert np.allclose(loaded_ply.rgb, cloud.rgb, atol=1e-3)
    assert loaded_ply.labels is not None and np.array_equal(loaded_ply.labels, cloud.labels)

    splat_p = _write_splat(tmp_path / "scene.splat", cloud)
    loaded_splat = load_3dgs(splat_p)
    assert loaded_splat.count == cloud.count
    assert np.allclose(loaded_splat.xyz, cloud.xyz, atol=1e-4)

    npz_p = tmp_path / "scene.npz"
    np.savez(npz_p, xyz=cloud.xyz, rgb=cloud.rgb, opacity=cloud.opacity, scales=cloud.scales, rotations=cloud.rotations)
    loaded_npz = load_3dgs(npz_p)
    assert loaded_npz.count == cloud.count


def test_3dgs_to_pbr_auto_decompose_hybrid_and_pbr_mesh(tmp_path: Path):
    cloud = _make_synthetic_tabletop_3dgs()
    ply_p = save_3dgs_ply(tmp_path / "tabletop.ply", cloud)

    out_dir = tmp_path / "twin_hybrid"
    res = convert_3dgs_to_pbr_scene(ply_p, out_dir, background_mode="both", scene_id="tabletop-demo")
    assert res["decomposition_mode"] == "auto_support_clusters"
    assert res["foreground_objects"] == 2
    assert res["background_gaussians"] < cloud.count - 200  # foreground + floaters removed

    # Verify GLB header magic (glTF 2.0) and PBR material JSON
    scene_doc = json.loads((out_dir / "scene.json").read_text(encoding="utf-8"))
    assert len(scene_doc["objects"]) == 2
    for obj in scene_doc["objects"]:
        glb = out_dir / obj["assets"]["glb"]
        raw = glb.read_bytes()
        magic, version, total_len = struct.unpack("<III", raw[:12])
        assert magic == 0x46546C67 and version == 2 and total_len == len(raw)
        assert (out_dir / obj["assets"]["obj"]).is_file()
        assert (out_dir / obj["assets"]["collision_obj"]).is_file()
        assert (out_dir / obj["assets"]["pbr_json"]).is_file()

    # Background excised 3DGS + baked PBR support + shell
    bg_ply = out_dir / scene_doc["background"]["gaussian_ply"]
    assert bg_ply.is_file()
    bg_loaded = load_3dgs(bg_ply)
    assert bg_loaded.count == scene_doc["background"]["gaussian_count"]
    assert (out_dir / scene_doc["background"]["support_glb"]).is_file()
    assert (out_dir / scene_doc["background"]["shell_glb"]).is_file()

    # OpenUSD & MuJoCo MJCF & Manifest integrity
    usda = (out_dir / "scene.usda").read_text(encoding="utf-8")
    assert 'upAxis = "Z"' in usda and "UsdPreviewSurface" in usda
    mjcf = (out_dir / "scene.xml").read_text(encoding="utf-8")
    assert "<mujoco" in mjcf and "<freejoint" in mjcf
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "ras/scene-package/1"
    assert manifest["producer"]["repo"] == "Roboparty/Scene2Sim"
    assert manifest["source"]["kind"] == "3dgs"

    # Verify passes static checks cleanly
    vrep = verify_scene(out_dir, run_mujoco=False)
    assert vrep["static_passed"] is True
    assert vrep["passed"] is True
    assert vrep["issues"] == []


def test_3dgs_explicit_boxes_and_semantic_labels(tmp_path: Path):
    cloud = _make_synthetic_tabletop_3dgs(with_labels=True)
    ply_p = save_3dgs_ply(tmp_path / "labeled.ply", cloud)

    # Semantic label mode
    out_lbl = tmp_path / "twin_labeled"
    res_lbl = convert_3dgs_to_pbr_scene(ply_p, out_lbl, background_mode="hybrid_gs")
    assert res_lbl["decomposition_mode"] == "semantic_labels"
    assert res_lbl["foreground_objects"] == 2

    # Explicit boxes mode with material hints & mass override
    spec_p = tmp_path / "objects_spec.json"
    spec_p.write_text(json.dumps({
        "objects": [
            {"id": "red_mug", "category": "mug", "material_hint": "ceramic", "mass_kg": 0.32,
             "bounds_min": [-0.25, -0.02, 0.015], "bounds_max": [-0.11, 0.12, 0.16]},
            {"id": "blue_block", "category": "block", "material_hint": "wood",
             "bounds_min": [0.10, -0.13, 0.015], "bounds_max": [0.26, 0.03, 0.14]},
        ]
    }), encoding="utf-8")
    out_box = tmp_path / "twin_boxes"
    res_box = convert_3dgs_to_pbr_scene(ply_p, out_box, objects_spec_path=spec_p)
    assert res_box["decomposition_mode"] == "explicit_boxes"
    doc = json.loads((out_box / "scene.json").read_text(encoding="utf-8"))
    mug = next(o for o in doc["objects"] if o["id"] == "red_mug")
    assert mug["physics"]["mass_kg"] == 0.32
    assert mug["pbr"]["material_hint"] == "ceramic"
    assert mug["pbr"]["baseColorFactor"][0] > 0.65  # red channel dominant


def test_sim_verify_refine_loop_and_digital_cousins(tmp_path: Path):
    cloud = _make_synthetic_tabletop_3dgs()
    ply_p = save_3dgs_ply(tmp_path / "base.ply", cloud)
    twin_dir = tmp_path / "twin"
    convert_3dgs_to_pbr_scene(ply_p, twin_dir, background_mode="hybrid_gs")

    # Inject a floating defect on obj_01 via geometry refinement
    bad_dir = tmp_path / "twin_floating"
    apply_object_refinement(
        twin_dir, bad_dir, object_id="obj_01",
        patch={"delta_position": [0.0, 0.0, 0.08]},
        reason="Inject floating test defect",
    )
    bad_rep = verify_scene(bad_dir, run_mujoco=False)
    assert bad_rep["static_passed"] is False
    assert any(i["check"] == "support_contact" and i["object_id"] == "obj_01" for i in bad_rep["issues"])

    # Reject mixed geometry + material edits
    with pytest.raises(ValueError, match="exactly one domain"):
        apply_object_refinement(
            bad_dir, tmp_path / "mixed_fail", object_id="obj_01",
            patch={"snap_to_support": True, "roughnessFactor": 0.3},
        )

    # Fix floating defect cleanly via isolated geometry refinement
    fixed_dir = tmp_path / "twin_fixed"
    apply_object_refinement(
        bad_dir, fixed_dir, object_id="obj_01",
        patch={"snap_to_support": True},
        reason="Snap obj_01 back onto support surface",
    )
    fixed_rep = verify_scene(fixed_dir, run_mujoco=False)
    assert fixed_rep["static_passed"] is True

    # Generate 4 collision-free Digital Cousins from fixed Digital Twin
    cousins_dir = tmp_path / "cousins"
    c_manifest = generate_digital_cousins(fixed_dir, cousins_dir, count=4, seed=42)
    assert c_manifest["count"] == 4
    assert len(c_manifest["cousins"]) == 4
    for entry in c_manifest["cousins"]:
        cdir = cousins_dir / entry["dir"]
        rep = verify_scene(cdir, run_mujoco=False)
        assert rep["static_passed"] is True


def test_scene2sim_cli_end_to_end(tmp_path: Path):
    cloud = _make_synthetic_tabletop_3dgs()
    ply_p = save_3dgs_ply(tmp_path / "cli_input.ply", cloud)

    assert cli_main(["ingest", "--inputs", str(ply_p), "--out", str(tmp_path / "in.json")]) == 0
    assert cli_main(["validate-input", str(tmp_path / "in.json")]) == 0
    assert cli_main([
        "from-3dgs", "--input", str(ply_p), "--out", str(tmp_path / "twin"),
        "--background-mode", "hybrid_gs",
    ]) == 0
    assert cli_main(["sim-verify", str(tmp_path / "twin"), "--no-mujoco"]) == 0
    assert cli_main([
        "cousins", "--base", str(tmp_path / "twin"), "--out", str(tmp_path / "cousins"),
        "--count", "2", "--seed", "7",
    ]) == 0
    assert scene2sim.__version__ == "0.3.0"


def test_mujoco_dynamic_gravity_settle_verification(tmp_path: Path):
    pytest.importorskip("mujoco")
    cloud = _make_synthetic_tabletop_3dgs()
    ply_p = save_3dgs_ply(tmp_path / "mj_input.ply", cloud)
    twin_dir = tmp_path / "twin_mj"
    convert_3dgs_to_pbr_scene(ply_p, twin_dir, background_mode="hybrid_gs")

    rep = verify_scene(twin_dir, run_mujoco=True, settle_seconds=0.4)
    assert rep["static_passed"] is True
    assert rep["dynamic_verified"] is True
    assert rep["checks"]["mujoco_settle"]["status"] == "passed"
    assert rep["checks"]["mujoco_settle"]["max_displacement_m"] < 0.01

    # Inject a 12 cm drop and confirm MuJoCo catches dynamic instability
    drop_dir = tmp_path / "twin_drop"
    apply_object_refinement(
        twin_dir, drop_dir, object_id="obj_01",
        patch={"delta_position": [0.0, 0.0, 0.12]},
        reason="Inject 12cm drop for MuJoCo settle test",
    )
    bad = verify_scene(drop_dir, run_mujoco=True, settle_seconds=0.4)
    assert bad["dynamic_verified"] is False
    assert bad["checks"]["mujoco_settle"]["status"] == "failed"
    assert any(i["check"] == "mujoco_settle" and i["object_id"] == "obj_01" for i in bad["issues"])


def test_tilted_3dgs_with_back_wall_and_cousin_yaw_export(tmp_path: Path):
    """Regression test: tilted tabletop + detached back wall + floaters + outliers must
    isolate only tabletop objects (not wall chunks) and propagate cousin yaw into MJCF/USDA."""
    import math
    rng = np.random.default_rng(123)
    table = np.column_stack([rng.uniform(-0.5, 0.5, 900), rng.uniform(-0.35, 0.35, 900), rng.normal(0.0, 0.002, 900)])
    wall = np.column_stack([rng.uniform(-0.6, 0.6, 300), rng.normal(0.65, 0.003, 300), rng.uniform(0.0, 0.8, 300)])
    o1 = rng.uniform([-0.25, -0.1, 0.02], [-0.15, 0.0, 0.12], (140, 3))
    o2 = rng.uniform([0.12, 0.02, 0.02], [0.24, 0.14, 0.11], (140, 3))
    xyz = np.vstack([table, wall, o1, o2])
    ax, ay = math.radians(10.0), math.radians(6.0)
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    xyz = (xyz @ (ry @ rx).T) + np.array([0.1, -0.05, 0.35])
    rgb = np.full_like(xyz, 0.6)
    cloud = GaussianCloud(
        xyz=xyz, rgb=rgb, opacity=np.full(len(xyz), 0.92),
        scales=np.full((len(xyz), 3), 0.008),
        rotations=np.column_stack([np.ones(len(xyz)), np.zeros((len(xyz), 3))]),
    )
    ply_p = save_3dgs_ply(tmp_path / "tilted_wall.ply", cloud)
    twin = tmp_path / "twin"
    res = convert_3dgs_to_pbr_scene(ply_p, twin, background_mode="hybrid_gs")
    assert res["foreground_objects"] == 2  # wall stays cleanly in background

    cousins = tmp_path / "cousins"
    generate_digital_cousins(twin, cousins, count=2, seed=2026)
    c0_xml = (cousins / "cousin_000" / "scene.xml").read_text(encoding="utf-8")
    c0_usda = (cousins / "cousin_000" / "scene.usda").read_text(encoding="utf-8")
    assert 'quat="' in c0_xml
    assert 'type="mesh"' in c0_xml
    assert "xformOp:orient" in c0_usda


def test_colmap_ydown_auto_detection_and_mujoco_mesh_settle(tmp_path: Path):
    """COLMAP / OpenCV / .splat scans use -Y as gravity up; auto mode must align to +Z."""
    pytest.importorskip("mujoco")
    rng = np.random.default_rng(77)
    # In COLMAP Y-down coordinates: table sits at y = 0, objects sit at y in [-0.14, -0.02] (above table!)
    table = np.column_stack([rng.uniform(-0.5, 0.5, 900), rng.normal(0.0, 0.002, 900), rng.uniform(-0.4, 0.4, 900)])
    o1 = np.column_stack([rng.uniform(-0.22, -0.10, 140), rng.uniform(-0.14, -0.02, 140), rng.uniform(-0.08, 0.04, 140)])
    o2 = np.column_stack([rng.uniform(0.10, 0.22, 140), rng.uniform(-0.12, -0.02, 140), rng.uniform(0.02, 0.14, 140)])
    xyz = np.vstack([table, o1, o2])
    rgb = np.full_like(xyz, 0.55)
    cloud = GaussianCloud(
        xyz=xyz, rgb=rgb, opacity=np.full(len(xyz), 0.9),
        scales=np.full((len(xyz), 3), 0.008),
        rotations=np.column_stack([np.ones(len(xyz)), np.zeros((len(xyz), 3))]),
    )
    ply_p = save_3dgs_ply(tmp_path / "colmap_ydown.ply", cloud)
    twin = tmp_path / "twin_colmap"
    res = convert_3dgs_to_pbr_scene(ply_p, twin, input_up_axis="auto", background_mode="hybrid_gs")
    assert res["foreground_objects"] == 2
    scene_doc = json.loads((twin / "scene.json").read_text(encoding="utf-8"))
    assert scene_doc["source"]["support_alignment"]["input_up_axis_detected"] == "-y"
    rep = verify_scene(twin, run_mujoco=True, settle_seconds=0.4)
    assert rep["static_passed"] is True
    assert rep["dynamic_verified"] is True


def _write_playcanvas_compressed_ply(path: Path, cloud: GaussianCloud) -> Path:
    """Write a valid PlayCanvas / SuperSplat / InteriorGS quantized 3dgs_compressed.ply."""
    n = cloud.count
    n_chunks = max(1, (n + 255) // 256)
    chunk_fields = [
        ("min_x", "<f4"), ("min_y", "<f4"), ("min_z", "<f4"),
        ("max_x", "<f4"), ("max_y", "<f4"), ("max_z", "<f4"),
        ("min_scale_x", "<f4"), ("min_scale_y", "<f4"), ("min_scale_z", "<f4"),
        ("max_scale_x", "<f4"), ("max_scale_y", "<f4"), ("max_scale_z", "<f4"),
        ("min_r", "<f4"), ("min_g", "<f4"), ("min_b", "<f4"),
        ("max_r", "<f4"), ("max_g", "<f4"), ("max_b", "<f4"),
    ]
    vert_fields = [
        ("packed_position", "<u4"),
        ("packed_rotation", "<u4"),
        ("packed_scale", "<u4"),
        ("packed_color", "<u4"),
    ]
    chunks = np.zeros(n_chunks, dtype=np.dtype(chunk_fields))
    verts = np.zeros(n, dtype=np.dtype(vert_fields))
    log_s = np.log(np.clip(cloud.scales, 1e-6, 10.0))

    for ci in range(n_chunks):
        lo, hi = ci * 256, min(n, (ci + 1) * 256)
        sub_xyz = cloud.xyz[lo:hi]
        sub_ls = log_s[lo:hi]
        sub_rgb = cloud.rgb[lo:hi]
        sub_op = cloud.opacity[lo:hi]
        pmin, pmax = sub_xyz.min(axis=0), sub_xyz.max(axis=0) + 1e-5
        smin, smax = sub_ls.min(axis=0), sub_ls.max(axis=0) + 1e-5
        cmin, cmax = sub_rgb.min(axis=0), sub_rgb.max(axis=0) + 1e-5
        chunks[ci] = (
            pmin[0], pmin[1], pmin[2], pmax[0], pmax[1], pmax[2],
            smin[0], smin[1], smin[2], smax[0], smax[1], smax[2],
            cmin[0], cmin[1], cmin[2], cmax[0], cmax[1], cmax[2],
        )
        qx = np.clip(np.round((sub_xyz[:, 0] - pmin[0]) / (pmax[0] - pmin[0]) * 2047), 0, 2047).astype(np.uint32)
        qy = np.clip(np.round((sub_xyz[:, 1] - pmin[1]) / (pmax[1] - pmin[1]) * 1023), 0, 1023).astype(np.uint32)
        qz = np.clip(np.round((sub_xyz[:, 2] - pmin[2]) / (pmax[2] - pmin[2]) * 2047), 0, 2047).astype(np.uint32)
        verts["packed_position"][lo:hi] = (qx << 21) | (qy << 11) | qz

        qsx = np.clip(np.round((sub_ls[:, 0] - smin[0]) / (smax[0] - smin[0]) * 2047), 0, 2047).astype(np.uint32)
        qsy = np.clip(np.round((sub_ls[:, 1] - smin[1]) / (smax[1] - smin[1]) * 1023), 0, 1023).astype(np.uint32)
        qsz = np.clip(np.round((sub_ls[:, 2] - smin[2]) / (smax[2] - smin[2]) * 2047), 0, 2047).astype(np.uint32)
        verts["packed_scale"][lo:hi] = (qsx << 21) | (qsy << 11) | qsz

        qr = np.clip(np.round((sub_rgb[:, 0] - cmin[0]) / (cmax[0] - cmin[0]) * 255), 0, 255).astype(np.uint32)
        qg = np.clip(np.round((sub_rgb[:, 1] - cmin[1]) / (cmax[1] - cmin[1]) * 255), 0, 255).astype(np.uint32)
        qb = np.clip(np.round((sub_rgb[:, 2] - cmin[2]) / (cmax[2] - cmin[2]) * 255), 0, 255).astype(np.uint32)
        qa = np.clip(np.round(sub_op * 255), 0, 255).astype(np.uint32)
        verts["packed_color"][lo:hi] = (qr << 24) | (qg << 16) | (qb << 8) | qa
        verts["packed_rotation"][lo:hi] = (0 << 30) | (512 << 20) | (512 << 10) | 512  # identity quat

    hdr = [
        "ply",
        "format binary_little_endian 1.0",
        f"element chunk {n_chunks}",
        *[f"property float {name}" for name, _ in chunk_fields],
        f"element vertex {n}",
        *[f"property uint {name}" for name, _ in vert_fields],
        "end_header\n",
    ]
    with path.open("wb") as fh:
        fh.write("\n".join(hdr).encode("ascii"))
        fh.write(chunks.tobytes())
        fh.write(verts.tobytes())
    return path


def test_playcanvas_compressed_ply_and_interiorgs_labels_adapter(tmp_path: Path):
    """Verify native decoding of PlayCanvas/InteriorGS compressed PLY + labels.json filtering."""
    from r2s.gs_to_pbr import load_objects_spec

    cloud = _make_synthetic_tabletop_3dgs()
    cply = _write_playcanvas_compressed_ply(tmp_path / "3dgs_compressed.ply", cloud)
    loaded = load_3dgs(cply)
    assert loaded.extra["source_format"] == "ply_compressed_playcanvas"
    assert loaded.count == cloud.count
    assert np.allclose(loaded.xyz, cloud.xyz, atol=2e-3)
    assert np.allclose(loaded.rgb, cloud.rgb, atol=2e-2)

    # InteriorGS-style labels.json (includes structural wall/floor that must be skipped + 2 furniture/object bboxes)
    labels_p = tmp_path / "labels.json"
    labels_p.write_text(json.dumps({
        "instances": [
            {"instance_id": "wall_0", "label": "wall", "bounding_box": {"min": [-1, -1, 0], "max": [1, 1, 2]}},
            {"instance_id": "mug_1", "label": "ceramic_mug", "material": "ceramic",
             "bounding_box": {"center": [-0.18, 0.05, 0.08], "size": [0.14, 0.14, 0.14]}},
            {"instance_id": "block_2", "label": "wood_block", "material": "wood",
             "bounding_box": {"min": [0.10, -0.13, 0.015], "max": [0.26, 0.03, 0.14]}},
        ]
    }), encoding="utf-8")
    specs = load_objects_spec(labels_p)
    assert len(specs) == 2 and {s["id"] for s in specs} == {"mug_1", "block_2"}

    out = tmp_path / "from_compressed"
    res = convert_3dgs_to_pbr_scene(cply, out, objects_spec_path=labels_p, background_mode="hybrid_gs")
    assert res["foreground_objects"] == 2
    rep = verify_scene(out, run_mujoco=False)
    assert rep["static_passed"] is True


def test_flat_base_grounding_prevents_tall_partial_scan_tipping(tmp_path: Path):
    """A tall top-heavy partial scan (missing underside) must stay upright in MuJoCo with flat-base grounding."""
    pytest.importorskip("mujoco")
    rng = np.random.default_rng(99)
    table = np.column_stack([rng.uniform(-0.5, 0.5, 600), rng.uniform(-0.4, 0.4, 600), rng.normal(0.0, 0.002, 600)])
    # Tall asymmetric bottle/lamp: narrow shifted stem at bottom (z=0.02..0.15) + wide heavy top (z=0.15..0.38)
    stem = rng.uniform([0.04, 0.04, 0.02], [0.09, 0.09, 0.16], (60, 3))
    top = rng.uniform([-0.06, -0.06, 0.16], [0.09, 0.09, 0.38], (160, 3))
    xyz = np.vstack([table, stem, top])
    rgb = np.full_like(xyz, 0.6)
    cloud = GaussianCloud(
        xyz=xyz, rgb=rgb, opacity=np.full(len(xyz), 0.92),
        scales=np.full((len(xyz), 3), 0.008),
        rotations=np.column_stack([np.ones(len(xyz)), np.zeros((len(xyz), 3))]),
    )
    ply_p = save_3dgs_ply(tmp_path / "tall_asymmetric.ply", cloud)

    twin = tmp_path / "twin_flat"
    convert_3dgs_to_pbr_scene(ply_p, twin, ground_flat_base=True, background_mode="hybrid_gs")
    rep = verify_scene(twin, run_mujoco=True, settle_seconds=0.5)
    assert rep["static_passed"] is True
    assert rep["dynamic_verified"] is True
    assert rep["checks"]["mujoco_settle"]["max_displacement_m"] < 0.01


def test_highres_marching_cubes_uv_pbr_texture_and_coacd_concave_bowl(tmp_path: Path):
    """End-to-end proof of:
      1. Smooth Marching Cubes surface reconstruction
      2. Spatially-varying UV-baked PBR albedo.png (red exterior + blue interior!) embedded in GLB & MJCF
      3. CoACD concave multi-hull decomposition letting a dropped ball rest INSIDE a hollow bowl in MuJoCo!
    """
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("coacd")
    pytest.importorskip("skimage")
    from PIL import Image

    rng = np.random.default_rng(2026)
    table = np.column_stack([rng.uniform(-0.5, 0.5, 800), rng.uniform(-0.4, 0.4, 800), rng.normal(0.0, 0.002, 800)])
    t_rgb = np.full((800, 3), [0.55, 0.42, 0.28])

    # Hollow open bowl: bottom disk (z=0.02..0.04, r<=0.11) + cylindrical wall (z=0.02..0.14, r in [0.09, 0.11])
    # Exterior (r > 0.10) is RED; interior cavity (r <= 0.10) is BLUE!
    n_base = 400
    ang = rng.uniform(0, 2 * np.pi, n_base)
    rad = np.sqrt(rng.uniform(0, 0.11 ** 2, n_base))
    b_xyz = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.02, 0.042, n_base)])
    b_rgb = np.full((n_base, 3), [0.10, 0.25, 0.90])  # blue interior floor

    n_wall = 1200
    ang_w = rng.uniform(0, 2 * np.pi, n_wall)
    rad_w = rng.uniform(0.088, 0.115, n_wall)
    w_xyz = np.column_stack([rad_w * np.cos(ang_w), rad_w * np.sin(ang_w), rng.uniform(0.02, 0.14, n_wall)])
    w_rgb = np.where((rad_w > 0.101)[:, None], np.array([0.90, 0.12, 0.12]), np.array([0.10, 0.25, 0.90]))

    xyz = np.vstack([table, b_xyz, w_xyz])
    rgb = np.vstack([t_rgb, b_rgb, w_rgb])
    cloud = GaussianCloud(
        xyz=xyz, rgb=rgb, opacity=np.full(len(xyz), 0.95),
        scales=np.full((len(xyz), 3), 0.006),
        rotations=np.column_stack([np.ones(len(xyz)), np.zeros((len(xyz), 3))]),
    )
    ply_p = save_3dgs_ply(tmp_path / "hollow_bowl.ply", cloud)
    twin = tmp_path / "twin_bowl"
    res = convert_3dgs_to_pbr_scene(
        ply_p, twin, background_mode="hybrid_gs",
        mesh_backend="marching_cubes", mesh_resolution=36, texture_size=256,
        use_coacd=True, coacd_threshold=0.04, coacd_max_hulls=12,
        ground_flat_base=False,
    )
    assert res["foreground_objects"] == 1
    doc = json.loads((twin / "scene.json").read_text(encoding="utf-8"))
    obj = doc["objects"][0]
    assert obj["assets"]["mesh_backend"] == "marching_cubes_gaussian_density"
    assert obj["assets"]["collision_backend"] == "coacd"
    assert len(obj["assets"]["collision_hulls"]) >= 2

    # Verify spatially-varying albedo texture contains BOTH red and blue regions
    albedo_im = np.asarray(Image.open(twin / obj["assets"]["albedo_png"]), dtype=np.float32) / 255.0
    has_red = bool(np.any((albedo_im[:, :, 0] > 0.65) & (albedo_im[:, :, 2] < 0.35)))
    has_blue = bool(np.any((albedo_im[:, :, 2] > 0.65) & (albedo_im[:, :, 0] < 0.35)))
    assert has_red and has_blue, "Baked UV albedo texture must capture spatially-varying red+blue colors"

    # Verify MJCF binds texture & splits visual/collision hulls, AND drop a ball INTO the hollow bowl!
    xml_text = (twin / "scene.xml").read_text(encoding="utf-8")
    assert "<texture " in xml_text and "_hull_00" in xml_text
    # Inject a 2cm radius probe ball above the bowl cavity and step MuJoCo
    bx, by, bz = obj["pose"]["position"]
    rim_z = obj["bounds_world_max"][2]
    ball_xml = xml_text.replace(
        "  </worldbody>",
        f'    <body name="probe_ball" pos="{bx:.4f} {by:.4f} {rim_z + 0.06:.4f}"><freejoint/><geom type="sphere" size="0.02" mass="0.05"/></body>\n  </worldbody>',
    )
    probe_xml = twin / "scene_probe.xml"
    probe_xml.write_text(ball_xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(probe_xml))
    data = mujoco.MjData(model)
    for _ in range(400):
        mujoco.mj_step(model, data)
    ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "probe_ball")
    final_ball_z = float(data.xpos[ball_id, 2])
    # A sealed convex hull would keep the ball on top of rim_z (~0.14); CoACD lets it settle INSIDE (< rim_z - 0.03)!
    assert final_ball_z < rim_z - 0.03, f"Ball did not enter concave bowl cavity: final_z={final_ball_z}, rim_z={rim_z}"


def test_upgrade_object_asset_cli(tmp_path: Path):
    pytest.importorskip("trimesh")
    import trimesh
    cloud = _make_synthetic_tabletop_3dgs()
    ply_p = save_3dgs_ply(tmp_path / "base.ply", cloud)
    twin = tmp_path / "twin"
    convert_3dgs_to_pbr_scene(ply_p, twin, background_mode="hybrid_gs", mesh_backend="voxel", use_coacd=False)

    ext_mesh = tmp_path / "custom_mug.obj"
    trimesh.creation.cylinder(radius=0.05, height=0.12, sections=24).export(ext_mesh)

    up_dir = tmp_path / "twin_upgraded"
    rc = cli_main([
        "upgrade-asset", "--base", str(twin), "--out", str(up_dir),
        "--object", "obj_01", "--mesh", str(ext_mesh),
        "--reason", "Swap coarse voxel with smooth cylinder asset",
    ])
    assert rc == 0
    rep = verify_scene(up_dir, run_mujoco=False)
    assert rep["static_passed"] is True
    doc = json.loads((up_dir / "scene.json").read_text(encoding="utf-8"))
    obj = next(o for o in doc["objects"] if o["id"] == "obj_01")
    assert "external_asset(custom_mug.obj)" in obj["assets"]["mesh_backend"]
