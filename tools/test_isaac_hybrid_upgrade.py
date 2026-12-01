"""Unit tests for Route 1+ Hybrid NuRec/3DGS USD Upgrade, OmniGlass Patching,
Auto Room Light Estimation, Filtered Pass-2 v2 Shadow Compositing, and Temporal Jitter Audit."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

WORKFLOW_DIR = Path(__file__).resolve().parents[1] / "workflow"
if str(WORKFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_DIR))

from r2s.cli import build_parser
from r2s.isaac_hybrid_upgrade import (
    _classify_transmissive_material,
    audit_temporal_jitter,
    estimate_room_lighting,
    filter_shadow_transmission,
)
from r2s.isaac_shadow_compositor import composite_shadow_frame, to_lin_lum


class TestIsaacHybridUpgrade(unittest.TestCase):
    def test_transmissive_material_classification(self) -> None:
        cab_glass = _classify_transmissive_material(
            "CabGlass", {"opacity": 1.0, "ior": 1.52, "roughness": 0.03, "diffuseColor": (0.95, 0.98, 0.98)}
        )
        self.assertIsNotNone(cab_glass)
        self.assertEqual(cab_glass["kind"], "glass")
        self.assertTrue(cab_glass["thin_walled"])

        pet = _classify_transmissive_material(
            "ClearPlastic", {"opacity": 1.0, "ior": 1.49, "roughness": 0.05, "diffuseColor": (0.95, 0.94, 0.98)}
        )
        self.assertIsNotNone(pet)
        self.assertEqual(pet["kind"], "pet")
        self.assertTrue(pet["thin_walled"])

        water = _classify_transmissive_material(
            "WaterInside", {"opacity": 1.0, "ior": 1.33, "roughness": 0.02, "diffuseColor": (0.88, 0.93, 0.98)}
        )
        self.assertIsNotNone(water)
        self.assertEqual(water["kind"], "liquid")
        self.assertFalse(water["thin_walled"])

        # Opaque materials must NEVER be misclassified as glass
        for name in ("Walnut_Wood", "BottleLabel", "Red_Cap", "Brushed_Brass", "CabinetWhiteMatte"):
            self.assertIsNone(_classify_transmissive_material(name, {"opacity": 1.0, "ior": 1.45, "roughness": 0.35}))

    def test_estimate_room_lighting_bias_and_kelvin(self) -> None:
        # Cool bright window on right (+X), darker warm interior on left
        img = np.full((120, 160, 3), 80, dtype=np.uint8)
        img[:50, 110:, :] = [210, 225, 245]  # cool blue-white daylight on right
        est = estimate_room_lighting(img)
        self.assertGreater(est["horiz_bias"], 0.3)
        self.assertGreater(est["kelvin"], 5000.0)

        # Warm overhead light on left
        img_warm = np.full((120, 160, 3), 70, dtype=np.uint8)
        img_warm[:50, :50, :] = [245, 220, 185]
        est_w = estimate_room_lighting(img_warm)
        self.assertLess(est_w["horiz_bias"], -0.3)
        self.assertLess(est_w["kelvin"], 4300.0)

    def test_shadow_filter_cad_exclusion_and_motion_ema(self) -> None:
        H, W = 64, 64
        T_raw = np.full((H, W), 0.97, dtype=np.float32)  # slight Monte Carlo noise above gate
        T_raw[20:40, 20:40] = 0.55  # real cast shadow
        catcher_mask = np.ones((H, W), dtype=bool)
        catcher_mask[:, :15] = False  # CAD furniture occluder region

        T1 = filter_shadow_transmission(T_raw, catcher_mask, T_prev_ema=None)
        # Non-catcher CAD pixels MUST be exact 1.000
        self.assertTrue(np.allclose(T1[:, :15], 1.0))
        # Outside shadow (T_raw=0.97 > gate_high=0.935) MUST be gated to 1.000
        self.assertGreater(float(T1[5, 50]), 0.995)
        # Inside real shadow MUST darken significantly
        self.assertLess(float(T1[30, 30]), 0.65)

        # Large shadow shift (> ema_motion_thresh=0.10) should snap cleanly without trailing ghost
        T_raw2 = np.full((H, W), 0.98, dtype=np.float32)
        T_raw2[20:40, 35:55] = 0.55
        T2 = filter_shadow_transmission(T_raw2, catcher_mask, T_prev_ema=T1)
        self.assertGreater(float(T2[30, 22]), 0.95)  # old shadow vacated immediately
        self.assertLess(float(T2[30, 45]), 0.65)     # new shadow active immediately

    def test_composite_shadow_frame(self) -> None:
        beauty = np.full((64, 64, 3), 200, dtype=np.uint8)
        flr_clean = np.full((32, 32, 3), 180, dtype=np.uint8)
        flr_with = flr_clean.copy()
        flr_with[10:22, 10:22] = 90
        mask = np.ones((32, 32), dtype=bool)
        comp, T = composite_shadow_frame(beauty, to_lin_lum(flr_clean), flr_with, mask)
        self.assertEqual(comp.shape, beauty.shape)
        self.assertEqual(int(comp[2, 2, 0]), 200)     # unshadowed region untouched
        self.assertLess(int(comp[32, 32, 0]), 165)    # shadowed center darkened

    def test_audit_temporal_jitter_and_rtx_gates(self) -> None:
        base = np.full((100, 100, 3), 140, dtype=np.uint8)
        clean_frames = [base.copy() for _ in range(6)]
        rois = {"cab_left": [10, 50, 10, 50]}

        ok_rep = audit_temporal_jitter(clean_frames, rois, rtx_config={"spp": 48, "total_spp": 48, "blend_factor": 0.0})
        self.assertTrue(ok_rep["passed"])
        self.assertEqual(ok_rep["rois"]["cab_left"]["mean"], 0.0)

        # Catch totalSpp > spp freeze bug & high blendFactor smear
        bad_cfg = audit_temporal_jitter(clean_frames, rois, rtx_config={"spp": 16, "total_spp": 64, "blend_factor": 0.5})
        self.assertFalse(bad_cfg["passed"])
        self.assertEqual(len(bad_cfg["issues"]), 2)

        # Catch dynamic 3DGS-style jitter
        rng = np.random.default_rng(42)
        noisy_frames = [
            np.clip(base.astype(np.int16) + rng.integers(-15, 16, size=base.shape), 0, 255).astype(np.uint8)
            for _ in range(6)
        ]
        bad_jit = audit_temporal_jitter(noisy_frames, rois)
        self.assertFalse(bad_jit["passed"])
        self.assertGreater(bad_jit["rois"]["cab_left"]["mean"], 5.0)

    def test_cli_registers_upgrade_usd_and_audit_jitter(self) -> None:
        parser = build_parser()
        ns_u = parser.parse_args(["upgrade-usd", "--orig", "a.usd", "--out", "b.usd", "--skip-colored-glass"])
        self.assertEqual(ns_u.command, "upgrade-usd")
        self.assertTrue(ns_u.skip_colored_glass)
        ns_a = parser.parse_args(["audit-jitter", "--video", "v.mp4", "--spp", "48", "--total-spp", "48"])
        self.assertEqual(ns_a.command, "audit-jitter")
        self.assertEqual(ns_a.spp, 48)

    def test_pxr_usd_upgrade_if_available(self) -> None:
        try:
            from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
        except ImportError:
            self.skipTest("OpenUSD pxr not installed in this Python environment")

        from r2s.isaac_hybrid_upgrade import upgrade_nurec_hybrid_usd

        with tempfile.TemporaryDirectory() as td:
            orig = Path(td) / "orig.usda"
            out = Path(td) / "upgraded.usda"
            st = Usd.Stage.CreateNew(str(orig))
            st.DefinePrim("/World", "Xform")
            st.DefinePrim("/World/Static/Background", "OmniNuRecFieldAsset")
            st.DefinePrim("/World/Dynamic/Obj0/Gaussians", "ParticleField3DGaussianSplat")
            mat = UsdShade.Material.Define(st, "/World/Looks/CabGlass")
            sh = UsdShade.Shader.Define(st, "/World/Looks/CabGlass/Principled_BSDF")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
            sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.52)
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.03)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            st.GetRootLayer().Save()

            receipt = upgrade_nurec_hybrid_usd(orig, out)
            self.assertEqual(receipt["hidden_dynamic_3dgs_count"], 1)
            self.assertEqual(receipt["omniglass_patched_count"], 1)
            self.assertTrue(receipt["post_audit"]["static_bg_stable"])
            self.assertTrue(receipt["post_audit"]["dynamic_jitter_free"])


if __name__ == "__main__":
    unittest.main()
