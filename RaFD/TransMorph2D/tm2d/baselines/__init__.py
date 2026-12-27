"""External classical and deep learning 2D registration baselines for echocardiography."""

from .classical import (
    list_classical_baselines,
    run_classical_baseline,
    run_optflow_dis,
    run_optflow_farneback,
    run_sitk_bspline,
    run_sitk_diff_demons,
    run_sitk_sym_demons,
)
from .corrmlp import CorrMLP2D
from .factory import (
    BaselineConfig,
    BaselineRegistrationAdapter,
    ClassicalRegistrationAdapter,
    build_baseline_system,
    canonical_baseline_name,
    count_parameters,
    is_classical_baseline,
    list_baselines,
    summarize_baselines,
    train_baseline_one_epoch,
)
from .lapirn import LapIRN2D, compose_pixel_flow_2d, compute_lapirn_pyramid_sim_loss
from .transmorph_bspl import CubicBSplineInterpolator2d, TransMorphBSpl2D
from .voxelmorph import VecInt2d, VoxelMorph2D, VoxelMorphDiff2D, resize_disp_2d

__all__ = [
    # Classical
    "list_classical_baselines",
    "run_classical_baseline",
    "run_sitk_diff_demons",
    "run_sitk_sym_demons",
    "run_sitk_bspline",
    "run_optflow_dis",
    "run_optflow_farneback",
    # Deep models
    "VoxelMorph2D",
    "VoxelMorphDiff2D",
    "LapIRN2D",
    "TransMorphBSpl2D",
    "CorrMLP2D",
    # Building blocks
    "VecInt2d",
    "resize_disp_2d",
    "compose_pixel_flow_2d",
    "compute_lapirn_pyramid_sim_loss",
    "CubicBSplineInterpolator2d",
    # Factory & adapters
    "BaselineConfig",
    "BaselineRegistrationAdapter",
    "ClassicalRegistrationAdapter",
    "list_baselines",
    "canonical_baseline_name",
    "is_classical_baseline",
    "build_baseline_system",
    "count_parameters",
    "summarize_baselines",
    "train_baseline_one_epoch",
]
