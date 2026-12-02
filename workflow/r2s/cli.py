"""Unified Agent-Native CLI for Scene2Sim."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cousins import generate_digital_cousins
from .gs_to_pbr import convert_3dgs_to_pbr_scene
from .inputs_adapter import SUPPORTED_MODALITIES, freeze_input_manifest, validate_input_manifest
from .isaac_hybrid_upgrade import audit_video_jitter, upgrade_nurec_hybrid_usd
from .scene_refine import apply_object_refinement, upgrade_object_asset
from .sim_verify import verify_scene


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scene2sim",
        description="Scene2Sim: Agent-Native Multi-Input Real-to-Sim Scene Reconstruction & Verification",
    )
    parser.add_argument("--version", action="version", version="Scene2Sim 0.3.0")
    sub = parser.add_subparsers(dest="command", required=True)

    ground = sub.add_parser("ground-asset", help="Route an observed instance using SKU, state and metric evidence")
    ground.add_argument("--contract", required=True, help="Instance-state JSON")
    ground.add_argument("--web-research", help="real2sim.web-research/1 bundle with adjacent snapshots")
    ground.add_argument("--local-catalog", help="Local SKU mesh catalog JSON")
    ground.add_argument("--descriptor-catalog", help="Objaverse-style JSONL or SQLite catalog")
    ground.add_argument("--source-view", help="Frozen image, mask, camera and crop manifest")
    ground.add_argument("--scan-mesh", help="Segmented instance mesh in metric Z-up world coordinates")
    ground.add_argument("--dimension-tolerance", type=float, default=0.15, help="Maximum scan-relative per-axis error")
    ground.add_argument("--no-generation", action="store_true", help="Use source-textured CAD for unmatched instances")
    ground.add_argument("--out", help="Fresh JSON receipt path (also printed to stdout)")

    audit = sub.add_parser("audit-consistency", help="Compare a replacement against a frozen same-camera object crop")
    audit.add_argument("--contract", required=True)
    audit.add_argument("--source-view", required=True, help="Frozen source view JSON")
    audit.add_argument("--render-view", required=True, help="Render view JSON with replacement inventory")
    audit.add_argument("--out", help="Fresh JSON receipt path (also printed to stdout)")

    # 1. ingest (multi-modal input freeze)
    p_ing = sub.add_parser("ingest", help="Freeze & verify multi-modal scene inputs (image/multi_view/rgbd/video/measured/floorplan/3dgs)")
    p_ing.add_argument("--inputs", nargs="+", required=True, help="Primary input file(s)")
    p_ing.add_argument("--out", required=True, help="Output input_manifest.json path")
    p_ing.add_argument("--kind", choices=SUPPORTED_MODALITIES, help="Explicit modality override")
    p_ing.add_argument("--depth", nargs="+", help="Optional depth frames for RGB-D")
    p_ing.add_argument("--cameras", help="Optional cameras.json file")
    p_ing.add_argument("--objects-spec", help="Optional 3D boxes / object hints JSON")
    p_ing.add_argument("--scale-evidence", help="Scale evidence label")
    p_ing.add_argument("--scale-meters", type=float, help="Explicit metric scale factor")
    p_ing.add_argument("--up-axis", choices=("Z", "Y"), default="Z")
    p_ing.add_argument("--notes", default="")
    p_ing.add_argument("--overwrite", action="store_true")

    p_ving = sub.add_parser("validate-input", help="Validate SHA-256 integrity of a frozen input_manifest.json")
    p_ving.add_argument("manifest")

    # 2. from-3dgs (3DGS -> PBR objects + background)
    p_gs = sub.add_parser("from-3dgs", help="Decompose 3DGS (.ply/.splat/.npz/.json) into editable PBR objects + background")
    p_gs.add_argument("--input", required=True, help="Input 3DGS file (.ply/.splat/.npz/.json)")
    p_gs.add_argument("--out", required=True, help="Fresh output directory for scene_package")
    p_gs.add_argument("--scene-id", help="Scene package ID")
    p_gs.add_argument("--background-mode", choices=("hybrid_gs", "pbr_mesh", "both"), default="hybrid_gs")
    p_gs.add_argument("--objects-spec", help="Optional JSON specifying 3D object boxes / categories / material hints")
    p_gs.add_argument("--scale", type=float, default=1.0, help="Metric scale multiplier")
    p_gs.add_argument("--scale-evidence", default="uncalibrated_3dgs")
    p_gs.add_argument("--input-up-axis", choices=("auto", "z", "z_up", "y", "y_up", "y_down", "colmap", "-y"), default="auto", help="Input up axis (auto detects COLMAP y_down vs Blender/Isaac z_up)")
    p_gs.add_argument("--no-align-gravity", action="store_true", help="Keep original coordinate orientation")
    p_gs.add_argument("--min-opacity", type=float, default=0.1)
    p_gs.add_argument("--plane-threshold", type=float, default=0.015)
    p_gs.add_argument("--cluster-voxel", type=float, default=0.035)
    p_gs.add_argument("--min-cluster-points", type=int, default=15)
    p_gs.add_argument("--mesh-resolution", type=int, default=36)
    p_gs.add_argument("--mesh-backend", choices=("auto", "marching_cubes", "voxel"), default="auto")
    p_gs.add_argument("--texture-size", type=int, default=512, help="Baked PBR UV atlas resolution (e.g. 512 or 1024)")
    p_gs.add_argument("--no-coacd", action="store_true", help="Disable CoACD concave convex decomposition")
    p_gs.add_argument("--coacd-threshold", type=float, default=0.05)
    p_gs.add_argument("--coacd-max-hulls", type=int, default=12)
    p_gs.add_argument("--max-object-extent", type=float, default=1.6)
    p_gs.add_argument("--max-objects", type=int, default=16)
    p_gs.add_argument("--workspace-radius", type=float, help="Optional XY radius around support center for foreground extraction")
    p_gs.add_argument("--no-flat-base", action="store_true", help="Disable flat-base completion for resting objects")

    # 3. cousins (Digital Twin -> Digital Cousins)
    p_cs = sub.add_parser("cousins", help="Generate N physically-valid Digital Cousin scenes from a frozen Digital Twin")
    p_cs.add_argument("--base", required=True, help="Base Digital Twin directory (with scene.json)")
    p_cs.add_argument("--out", required=True, help="Fresh output directory for cousins")
    p_cs.add_argument("--count", type=int, default=5)
    p_cs.add_argument("--seed", type=int, default=20261201)
    p_cs.add_argument("--pos-jitter", type=float, default=0.06)
    p_cs.add_argument("--yaw-jitter-deg", type=float, default=25.0)
    p_cs.add_argument("--min-clearance", type=float, default=0.015)
    p_cs.add_argument("--color-jitter", type=float, default=0.12)
    p_cs.add_argument("--roughness-jitter", type=float, default=0.15)

    # 4. sim-verify (Static + MuJoCo Sim-in-the-Loop verification)
    p_sv = sub.add_parser("sim-verify", help="Verify scene geometry, support contact, PBR, manifest, and optional MuJoCo settle")
    p_sv.add_argument("scene_dir", help="Scene package directory containing scene.json")
    p_sv.add_argument("--no-mujoco", action="store_true", help="Skip MuJoCo gravity settle check")
    p_sv.add_argument("--settle-seconds", type=float, default=0.5)
    p_sv.add_argument("--max-penetration", type=float, default=0.005)
    p_sv.add_argument("--max-float", type=float, default=0.015)
    p_sv.add_argument("--out", help="Optional path to write sim_verify_report.json")

    # 5. refine (isolated single-object geometry/material/physics edit)
    p_rf = sub.add_parser("refine", help="Apply an isolated single-object geometry, material, or physics patch to a new directory")
    p_rf.add_argument("--base", required=True, help="Base scene directory")
    p_rf.add_argument("--out", required=True, help="New output directory")
    p_rf.add_argument("--object", required=True, help="Target object ID")
    p_rf.add_argument("--patch-json", required=True, help="JSON string or path to patch JSON file")
    p_rf.add_argument("--base-sha256", help="Optional expected SHA-256 of base scene.json")
    p_rf.add_argument("--reason", default="")

    # 5b. upgrade-asset (swap coarse object with external high-res .glb/.obj + CoACD)
    p_ua = sub.add_parser("upgrade-asset", help="Replace a foreground object with an external high-res .glb/.obj (Hunyuan3D/TRELLIS/CAD) + CoACD")
    p_ua.add_argument("--base", required=True)
    p_ua.add_argument("--out", required=True)
    p_ua.add_argument("--object", required=True)
    p_ua.add_argument("--mesh", required=True, help="External .glb or .obj mesh file")
    p_ua.add_argument("--no-coacd", action="store_true")
    p_ua.add_argument("--coacd-threshold", type=float, default=0.05)
    p_ua.add_argument("--coacd-max-hulls", type=int, default=12)
    p_ua.add_argument("--reason", default="")

    # 5c. upgrade-usd (Route 1+ Hybrid NuRec/3DGS -> unified Visual+Collision CAD/PBR + OmniGlass.mdl)
    p_uu = sub.add_parser(
        "upgrade-usd",
        help="Upgrade an Isaac Sim NuRec/3DGS USD scene into a Route 1+ hybrid unified CAD/PBR + OmniGlass layered USD",
    )
    p_uu.add_argument("--orig", required=True, help="Original NuRec/3DGS USD scene path (kept unmodified)")
    p_uu.add_argument("--out", required=True, help="Output layered USD path")
    p_uu.add_argument("--spec", help="Optional JSON spec describing CAD visual+collision replacements")
    p_uu.add_argument("--dynamic-prefix", default="/World/Dynamic")
    p_uu.add_argument("--keep-dynamic-3dgs", action="store_true", help="Do not hide dynamic ParticleField3DGaussianSplat prims")
    p_uu.add_argument("--no-omniglass", action="store_true", help="Skip automatic UsdPreviewSurface -> OmniGlass.mdl patching")
    p_uu.add_argument("--skip-colored-glass", action="store_true", help="Keep tinted/dark glass bottles opaque to avoid caustic noise")
    p_uu.add_argument("--report", help="Optional path to write upgrade receipt JSON")

    # 5d. audit-jitter (Quantitative static-ROI temporal jitter + RTX PathTracing config gate)
    p_aj = sub.add_parser(
        "audit-jitter",
        help="Audit static-ROI temporal jitter on a rendered MP4 and validate RTX PathTracing stability settings",
    )
    p_aj.add_argument("--video", required=True, help="Rendered MP4 video path")
    p_aj.add_argument("--rois", help="Optional JSON dict mapping roi_name -> [y0, y1, x0, x1]")
    p_aj.add_argument("--frame-start", type=int, default=40)
    p_aj.add_argument("--frame-count", type=int, default=10)
    p_aj.add_argument("--max-mean", type=float, default=0.75)
    p_aj.add_argument("--max-p99", type=float, default=12.0)
    p_aj.add_argument("--spp", type=int)
    p_aj.add_argument("--total-spp", type=int)
    p_aj.add_argument("--blend-factor", type=float)
    p_aj.add_argument("--out", help="Optional path to write jitter audit report JSON")

    # 5e. audit-multiview (Multi-view turntable consistency gate for small objects)
    p_am = sub.add_parser(
        "audit-multiview",
        help="Audit multiple registered turntable views (side azimuths + top-down) of one small object",
    )
    p_am.add_argument("--contract", required=True, help="Instance-state JSON")
    p_am.add_argument("--pairs", required=True, help="JSON list of {view_id, source_view, render_view} pairs")
    p_am.add_argument("--min-views", type=int, default=2)
    p_am.add_argument("--min-pass-ratio", type=float, default=1.0)
    p_am.add_argument("--out", help="Fresh JSON receipt path")

    # 6. workcell & export-package (pass-through to existing deterministic modules)
    p_wc = sub.add_parser("workcell", help="Deterministic workcell reconstruction from measurements & targets")
    p_wc.add_argument("args", nargs=argparse.REMAINDER)

    p_ep = sub.add_parser("export-package", help="Export/validate canonical scene_package manifest")
    p_ep.add_argument("args", nargs=argparse.REMAINDER)

    # 7. workflow (existing quality_v2 resumable DAG)
    p_wf = sub.add_parser("workflow", help="Resumable quality_v2 multi-stage reconstruction DAG (run/status/accept/revise/freeze)")
    p_wf.add_argument("args", nargs=argparse.REMAINDER)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)

    if ns.command in ("ground-asset", "audit-consistency", "audit-multiview"):
        import sqlite3
        from .asset_grounding import ground_asset
        from .consistency import HINTS, audit_consistency, audit_multiview_consistency
        from .instance_state import read_json

        try:
            contract = read_json(ns.contract)
            if ns.command == "audit-consistency":
                result = audit_consistency(contract, ns.source_view, ns.render_view)
            elif ns.command == "audit-multiview":
                pairs_raw = read_json(ns.pairs)
                pairs_base = Path(ns.pairs).resolve().parent
                pairs = []
                for row in pairs_raw:
                    sp = Path(row["source_view"])
                    rp = Path(row["render_view"])
                    pairs.append({
                        "view_id": row.get("view_id", ""),
                        "source_view": str(sp if sp.is_absolute() else (pairs_base / sp)),
                        "render_view": str(rp if rp.is_absolute() else (pairs_base / rp)),
                    })
                result = audit_multiview_consistency(
                    contract, pairs, min_views=ns.min_views, min_pass_ratio=ns.min_pass_ratio
                )
            else:
                result = ground_asset(contract, web_research=ns.web_research, local_catalog=ns.local_catalog,
                                      descriptor_catalog=ns.descriptor_catalog, dimension_tolerance=ns.dimension_tolerance,
                                      source_view=ns.source_view, scan_mesh=ns.scan_mesh, allow_generation=not ns.no_generation)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if ns.command in ("audit-consistency", "audit-multiview"):
                result = dict(schema="scene2sim/consistency/1", status="fail",
                              issues={"state": [str(exc)]}, remediation={"state": HINTS["state"]})
            else:
                result = dict(schema="scene2sim/asset-grounding/1", status="fail", error=str(exc))
        payload = json.dumps(result, indent=2, allow_nan=False)
        if ns.out:
            output = Path(ns.out)
            output.parent.mkdir(exist_ok=True, parents=True)
            try:
                with output.open("x", encoding="utf-8") as stream:
                    stream.write(payload + "\n")
            except OSError as exc:
                parser.error(str(exc))
        print(payload)
        return 2 if result.get("status") == "fail" else 0

    if ns.command == "ingest":
        result = freeze_input_manifest(
            ns.out,
            ns.inputs,
            kind=ns.kind,
            depth_inputs=ns.depth,
            cameras=ns.cameras,
            objects_spec=ns.objects_spec,
            scale_evidence=ns.scale_evidence,
            scale_meters=ns.scale_meters,
            up_axis=ns.up_axis,
            notes=ns.notes,
            overwrite=ns.overwrite,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if ns.command == "validate-input":
        result = validate_input_manifest(ns.manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["valid"] else 2

    if ns.command == "from-3dgs":
        result = convert_3dgs_to_pbr_scene(
            ns.input,
            ns.out,
            scene_id=ns.scene_id,
            background_mode=ns.background_mode,
            objects_spec_path=ns.objects_spec,
            scale_factor=ns.scale,
            scale_evidence=ns.scale_evidence,
            align_gravity=not ns.no_align_gravity,
            input_up_axis=ns.input_up_axis,
            min_opacity=ns.min_opacity,
            plane_threshold_m=ns.plane_threshold,
            cluster_voxel_m=ns.cluster_voxel,
            min_cluster_points=ns.min_cluster_points,
            mesh_resolution=ns.mesh_resolution,
            mesh_backend=ns.mesh_backend,
            texture_size=ns.texture_size,
            use_coacd=not ns.no_coacd,
            coacd_threshold=ns.coacd_threshold,
            coacd_max_hulls=ns.coacd_max_hulls,
            max_object_extent_m=ns.max_object_extent,
            max_objects=ns.max_objects,
            workspace_radius_m=ns.workspace_radius,
            ground_flat_base=not ns.no_flat_base,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if ns.command == "cousins":
        result = generate_digital_cousins(
            ns.base,
            ns.out,
            count=ns.count,
            seed=ns.seed,
            pos_jitter_m=ns.pos_jitter,
            yaw_jitter_deg=ns.yaw_jitter_deg,
            min_clearance_m=ns.min_clearance,
            color_jitter=ns.color_jitter,
            roughness_jitter=ns.roughness_jitter,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if ns.command == "sim-verify":
        result = verify_scene(
            ns.scene_dir,
            run_mujoco=not ns.no_mujoco,
            settle_seconds=ns.settle_seconds,
            max_penetration_m=ns.max_penetration,
            max_float_m=ns.max_float,
            out_report=ns.out,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 2

    if ns.command == "refine":
        raw = ns.patch_json
        patch_path = Path(raw)
        patch = json.loads(patch_path.read_text(encoding="utf-8")) if patch_path.is_file() else json.loads(raw)
        result = apply_object_refinement(
            ns.base,
            ns.out,
            object_id=ns.object,
            patch=patch,
            expected_base_sha256=ns.base_sha256,
            reason=ns.reason,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if ns.command == "upgrade-asset":
        result = upgrade_object_asset(
            ns.base,
            ns.out,
            object_id=ns.object,
            mesh_path=ns.mesh,
            use_coacd=not ns.no_coacd,
            coacd_threshold=ns.coacd_threshold,
            coacd_max_hulls=ns.coacd_max_hulls,
            reason=ns.reason,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if ns.command == "upgrade-usd":
        spec = json.loads(Path(ns.spec).read_text(encoding="utf-8")) if ns.spec else None
        result = upgrade_nurec_hybrid_usd(
            ns.orig,
            ns.out,
            spec=spec,
            dynamic_prefix=ns.dynamic_prefix,
            hide_dynamic_3dgs=not ns.keep_dynamic_3dgs,
            patch_omniglass=not ns.no_omniglass,
            skip_colored_glass=ns.skip_colored_glass,
        )
        if ns.report:
            Path(ns.report).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if ns.command == "audit-jitter":
        rois = json.loads(Path(ns.rois).read_text(encoding="utf-8")) if ns.rois else None
        rtx_cfg = {}
        if ns.spp is not None:
            rtx_cfg["spp"] = ns.spp
        if ns.total_spp is not None:
            rtx_cfg["total_spp"] = ns.total_spp
        if ns.blend_factor is not None:
            rtx_cfg["blend_factor"] = ns.blend_factor
        result = audit_video_jitter(
            ns.video,
            rois=rois,
            frame_start=ns.frame_start,
            frame_count=ns.frame_count,
            rtx_config=rtx_cfg or None,
            max_mean_threshold=ns.max_mean,
            max_p99_threshold=ns.max_p99,
        )
        if ns.out:
            Path(ns.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 2

    if ns.command == "workcell":
        from . import workcell

        return int(workcell.main(ns.args) or 0)

    if ns.command == "export-package":
        from . import scene_package

        return int(scene_package.main(ns.args) or 0)

    if ns.command == "workflow":
        wp = argparse.ArgumentParser(prog="scene2sim workflow")
        wsub = wp.add_subparsers(dest="action", required=True)
        for name in ("run", "status", "freeze"):
            q = wsub.add_parser(name)
            q.add_argument("case")
            if name == "run":
                q.add_argument("--until")
                q.add_argument("--retry-failed", action="store_true")
        q = wsub.add_parser("accept")
        q.add_argument("case"); q.add_argument("stage"); q.add_argument("response")
        q = wsub.add_parser("revise")
        q.add_argument("case"); q.add_argument("stage"); q.add_argument("--reason", required=True)
        q = wsub.add_parser("check-scene")
        q.add_argument("scene")
        q = wsub.add_parser("patch")
        q.add_argument("scene"); q.add_argument("patch"); q.add_argument("output")
        q.add_argument("--authority", required=True); q.add_argument("--evidence", action="append", default=[])
        a = wp.parse_args(ns.args)
        if a.action == "check-scene":
            from .contracts import scene_check
            res = scene_check(json.loads(Path(a.scene).read_text(encoding="utf-8")))
        elif a.action == "patch":
            from .contracts import apply_layout_patch
            res = apply_layout_patch(
                json.loads(Path(a.scene).read_text(encoding="utf-8")),
                json.loads(Path(a.patch).read_text(encoding="utf-8")),
                a.authority,
                a.evidence,
            )
            Path(a.output).write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            from .core import Workflow
            w = Workflow(a.case)
            if a.action == "run":
                res = w.run(a.until, a.retry_failed)
            elif a.action == "status":
                res = {k: {"status": v["status"], "valid": w.valid(k), "attempt": v["attempt"], "directory": v["directory"]} for k, v in w.state["stages"].items()}
            elif a.action == "accept":
                res = {"accepted": w.accept(a.stage, a.response)}
            elif a.action == "revise":
                res = {"invalidated": w.revise(a.stage, a.reason)}
            else:
                res = w.freeze()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
