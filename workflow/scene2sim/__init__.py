"""Scene2Sim public Python package facade."""
from r2s.cousins import generate_digital_cousins
from r2s.gs_to_pbr import GaussianCloud, convert_3dgs_to_pbr_scene, load_3dgs, save_3dgs_ply
from r2s.inputs_adapter import SUPPORTED_MODALITIES, freeze_input_manifest, validate_input_manifest
from r2s.scene_refine import apply_object_refinement
from r2s.sim_verify import verify_scene

__all__ = [
    "GaussianCloud",
    "SUPPORTED_MODALITIES",
    "apply_object_refinement",
    "convert_3dgs_to_pbr_scene",
    "freeze_input_manifest",
    "generate_digital_cousins",
    "load_3dgs",
    "save_3dgs_ply",
    "validate_input_manifest",
    "verify_scene",
]
__version__ = "0.3.0"
