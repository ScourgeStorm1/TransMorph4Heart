"""Deterministic CPU classical 2D registration baselines (SimpleITK + OpenCV Optical Flow).

All functions follow the exact `tm2d.coords.warp_with_pixel_flow` coordinate convention:
  - Input:  `moving_np`, `fixed_np` of shape `(H, W)` (float in [0, 1] or general intensity)
  - Output: `disp_px` of shape `(2, H, W)`, `np.float32`, where:
        disp_px[0] = dH (vertical row offset in pixels)
        disp_px[1] = dW (horizontal col offset in pixels)
    such that:
        warped[h, w] = moving[h + dH(h, w), w + dW(h, w)]

Canonical names (matching `paper_benchmark/MASTER_PROTOCOL.md` Section 4.4):
  - `sitk_diff_demons`  : Multi-resolution Diffeomorphic Demons (Vercauteren et al., NeuroImage 2009)
  - `sitk_sym_demons`   : Multi-resolution Fast Symmetric Forces Demons (Thirion 1998 / Rogelj 2006)
  - `sitk_bspline`      : Multi-resolution Cubic B-Spline FFD + Mattes MI + L-BFGS2 (Rueckert et al., TMI 1999)
  - `optflow_dis`       : Dense Inverse Search Optical Flow (Kroeger et al., ECCV 2016)
  - `optflow_farneback` : Polynomial-Expansion Dense Optical Flow (Farneback, SCIA 2003)
"""

from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import SimpleITK as sitk

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency guard
    cv2 = None
    CV2_AVAILABLE = False


CLASSICAL_METADATA: Dict[str, Dict[str, Any]] = {
    "sitk_diff_demons": {
        "diffeomorphic": True,
        "citation": "Vercauteren et al., NeuroImage 2009 (SimpleITK DiffeomorphicDemons)",
    },
    "sitk_sym_demons": {
        "diffeomorphic": False,
        "citation": "Thirion 1998 / Rogelj & Kovacic 2006 (SimpleITK FastSymmetricForcesDemons)",
    },
    "sitk_bspline": {
        "diffeomorphic": False,
        "citation": "Rueckert et al., IEEE TMI 1999 (SimpleITK Multi-Res Cubic B-Spline FFD + MI)",
    },
    "optflow_dis": {
        "diffeomorphic": False,
        "citation": "Kroeger et al., ECCV 2016 (OpenCV DIS Optical Flow)",
    },
    "optflow_farneback": {
        "diffeomorphic": False,
        "citation": "Farneback, SCIA 2003 (OpenCV Farneback Optical Flow)",
    },
}

_CLASSICAL_ALIASES: Dict[str, str] = {
    "sitk_diff_demons": "sitk_diff_demons",
    "sitk_diffeo_demons": "sitk_diff_demons",
    "diff_demons": "sitk_diff_demons",
    "diffeo_demons": "sitk_diff_demons",
    "diffeomorphic_demons": "sitk_diff_demons",
    "sitk_sym_demons": "sitk_sym_demons",
    "sym_demons": "sitk_sym_demons",
    "symmetric_demons": "sitk_sym_demons",
    "fast_sym_demons": "sitk_sym_demons",
    "sitk_bspline": "sitk_bspline",
    "sitk_bspline_ffd": "sitk_bspline",
    "bspline": "sitk_bspline",
    "bspline_ffd": "sitk_bspline",
    "optflow_dis": "optflow_dis",
    "cv2_dis": "optflow_dis",
    "cv2_dis_flow": "optflow_dis",
    "dis": "optflow_dis",
    "dis_flow": "optflow_dis",
    "optflow_farneback": "optflow_farneback",
    "cv2_farneback": "optflow_farneback",
    "farneback": "optflow_farneback",
}


def _to_float32_hw(arr: np.ndarray) -> np.ndarray:
    """Validate and coerce an image array to contiguous 2D float32 (H, W)."""
    x = np.asarray(arr, dtype=np.float32)
    while x.ndim > 2 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 2:
        raise ValueError(f"Expected 2D image array (H, W), got shape {tuple(x.shape)}")
    return np.ascontiguousarray(x, dtype=np.float32)


def _to_uint8_hw(arr: np.ndarray) -> np.ndarray:
    """Scale float image to uint8 [0, 255] cleanly for OpenCV optical flow."""
    x = _to_float32_hw(arr)
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi <= 1.0 + 1e-4 and lo >= -1e-4:
        scaled = np.clip(x, 0.0, 1.0) * 255.0
    elif hi > lo + 1e-8:
        scaled = (x - lo) / (hi - lo) * 255.0
    else:
        scaled = np.zeros_like(x)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def _itk_disp_to_pixel_flow(disp_itk: sitk.Image) -> np.ndarray:
    """Convert SimpleITK 2D displacement field (ITK x=col, y=row) to `(2, H, W)` `(dH, dW)`."""
    arr = sitk.GetArrayFromImage(disp_itk)  # (H, W, 2) where [..., 0] = dW, [..., 1] = dH
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise RuntimeError(f"Unexpected SimpleITK displacement field array shape: {arr.shape}")
    disp_px = np.stack([arr[..., 1], arr[..., 0]], axis=0).astype(np.float32, copy=False)
    return np.ascontiguousarray(disp_px, dtype=np.float32)


@contextmanager
def _sitk_threads(num_threads: int):
    """Temporarily set SimpleITK global default thread count and restore afterward.

    SimpleITK composite filters (e.g. DiffeomorphicDemons' internal exponential map and
    smoothing sub-filters) inherit the global default thread count rather than only the
    outer filter's thread setting. Using 1 thread on 256x256 2D slices avoids multi-thread
    barrier overhead (~6x faster on Windows) and guarantees bit-exact determinism.
    """
    prev = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(max(1, int(num_threads)))
    try:
        yield
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(prev)


def _run_sitk_demons_pyramid(
    moving_np: np.ndarray,
    fixed_np: np.ndarray,
    filter_cls: Callable[[], Any],
    schedule: Sequence[Tuple[int, int]] = ((4, 30), (2, 25), (1, 10)),
    smooth_disp_sigma: float = 2.0,
    smooth_update_sigma: float = 1.0,
    max_step_length: float = 2.0,
    num_threads: int = 1,
) -> np.ndarray:
    """Multi-resolution SimpleITK Demons pyramid returning `(2, H, W)` float32 `(dH, dW)`."""
    mov = _to_float32_hw(moving_np)
    fix = _to_float32_hw(fixed_np)
    if mov.shape != fix.shape:
        raise ValueError(f"Shape mismatch: moving={mov.shape} vs fixed={fix.shape}")

    h, w = fix.shape
    min_dim = min(h, w)

    # Filter out shrink factors that would make the coarse level smaller than 16 px
    eff_schedule = [(int(s), int(it)) for s, it in schedule if (s == 1 or min_dim // s >= 16)]
    if not eff_schedule:
        eff_schedule = [(1, 20)]

    with _sitk_threads(num_threads):
        mov_itk = sitk.GetImageFromArray(mov)
        fix_itk = sitk.GetImageFromArray(fix)

        disp = None
        for shrink, iters in eff_schedule:
            if shrink > 1:
                g_var = float((0.5 * shrink) ** 2)
                f_blur = sitk.DiscreteGaussian(fix_itk, g_var)
                m_blur = sitk.DiscreteGaussian(mov_itk, g_var)
                f_lvl = sitk.Shrink(f_blur, [shrink, shrink])
                m_lvl = sitk.Shrink(m_blur, [shrink, shrink])
            else:
                f_lvl, m_lvl = fix_itk, mov_itk

            filt = filter_cls()
            filt.SetNumberOfThreads(max(1, int(num_threads)))
            filt.SetNumberOfIterations(int(iters))
            filt.SetStandardDeviations(float(smooth_disp_sigma))
            if hasattr(filt, "SetSmoothUpdateField"):
                filt.SetSmoothUpdateField(True)
                filt.SetUpdateFieldStandardDeviations(float(smooth_update_sigma))
            if hasattr(filt, "SetMaximumUpdateStepLength"):
                filt.SetMaximumUpdateStepLength(float(max_step_length))

            if disp is not None:
                disp = sitk.Resample(
                    disp,
                    f_lvl,
                    sitk.Transform(),
                    sitk.sitkLinear,
                    0.0,
                    disp.GetPixelID(),
                )
                disp = filt.Execute(f_lvl, m_lvl, disp)
            else:
                disp = filt.Execute(f_lvl, m_lvl)

        return _itk_disp_to_pixel_flow(disp)


def run_sitk_diff_demons(
    moving_np: np.ndarray,
    fixed_np: np.ndarray,
    schedule: Sequence[Tuple[int, int]] = ((4, 30), (2, 25), (1, 10)),
    smooth_disp_sigma: float = 2.0,
    smooth_update_sigma: float = 1.0,
    max_step_length: float = 2.0,
    num_threads: int = 1,
) -> np.ndarray:
    """Multi-resolution SimpleITK Diffeomorphic Demons (Vercauteren et al., NeuroImage 2009)."""
    return _run_sitk_demons_pyramid(
        moving_np=moving_np,
        fixed_np=fixed_np,
        filter_cls=sitk.DiffeomorphicDemonsRegistrationFilter,
        schedule=schedule,
        smooth_disp_sigma=smooth_disp_sigma,
        smooth_update_sigma=smooth_update_sigma,
        max_step_length=max_step_length,
        num_threads=num_threads,
    )


def run_sitk_sym_demons(
    moving_np: np.ndarray,
    fixed_np: np.ndarray,
    schedule: Sequence[Tuple[int, int]] = ((4, 30), (2, 25), (1, 10)),
    smooth_disp_sigma: float = 2.0,
    smooth_update_sigma: float = 1.0,
    max_step_length: float = 2.0,
    num_threads: int = 1,
) -> np.ndarray:
    """Multi-resolution SimpleITK Fast Symmetric Forces Demons (Thirion / Rogelj & Kovacic)."""
    return _run_sitk_demons_pyramid(
        moving_np=moving_np,
        fixed_np=fixed_np,
        filter_cls=sitk.FastSymmetricForcesDemonsRegistrationFilter,
        schedule=schedule,
        smooth_disp_sigma=smooth_disp_sigma,
        smooth_update_sigma=smooth_update_sigma,
        max_step_length=max_step_length,
        num_threads=num_threads,
    )


def run_sitk_bspline(
    moving_np: np.ndarray,
    fixed_np: np.ndarray,
    mesh_size: Tuple[int, int] = (5, 5),
    scale_factors: Sequence[int] = (1, 2, 3),
    shrink_factors: Sequence[int] = (4, 2, 1),
    smoothing_sigmas: Sequence[float] = (3.0, 1.5, 0.5),
    num_iterations: int = 50,
    metric: str = "mi",
    histogram_bins: int = 32,
    num_threads: int = 1,
) -> np.ndarray:
    """Multi-resolution SimpleITK Cubic B-Spline FFD (Rueckert et al., IEEE TMI 1999).

    Uses Mattes Mutual Information (or MeanSquares / Correlation) with deterministic full
    sampling and L-BFGS2 multi-resolution control-point grid refinement.
    """
    mov = _to_float32_hw(moving_np)
    fix = _to_float32_hw(fixed_np)
    if mov.shape != fix.shape:
        raise ValueError(f"Shape mismatch: moving={mov.shape} vs fixed={fix.shape}")

    min_dim = min(fix.shape)
    levels = [
        (int(sf), int(sh), float(sg))
        for sf, sh, sg in zip(scale_factors, shrink_factors, smoothing_sigmas)
        if (sh == 1 or min_dim // sh >= 16)
    ]
    if not levels:
        levels = [(1, 1, 0.5)]
    eff_scales = [lv[0] for lv in levels]
    eff_shrinks = [lv[1] for lv in levels]
    eff_sigmas = [lv[2] for lv in levels]

    with _sitk_threads(num_threads):
        mov_itk = sitk.GetImageFromArray(mov)
        fix_itk = sitk.GetImageFromArray(fix)

        tx = sitk.BSplineTransformInitializer(fix_itk, [int(mesh_size[0]), int(mesh_size[1])], order=3)
        reg = sitk.ImageRegistrationMethod()
        reg.SetNumberOfThreads(max(1, int(num_threads)))

        m_key = str(metric).lower()
        if m_key == "mi":
            reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=int(histogram_bins))
        elif m_key == "corr":
            reg.SetMetricAsCorrelation()
        elif m_key == "msq":
            reg.SetMetricAsMeanSquares()
        else:
            raise ValueError(f"Unsupported B-spline metric='{metric}'. Expected 'mi', 'corr', or 'msq'.")

        reg.SetMetricSamplingStrategy(reg.NONE)
        reg.SetOptimizerAsLBFGS2(
            solutionAccuracy=1e-4,
            numberOfIterations=int(num_iterations),
            deltaConvergenceTolerance=1e-5,
        )
        reg.SetInitialTransformAsBSpline(tx, inPlace=True, scaleFactors=eff_scales)
        reg.SetShrinkFactorsPerLevel(eff_shrinks)
        reg.SetSmoothingSigmasPerLevel(eff_sigmas)
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
        reg.SetInterpolator(sitk.sitkLinear)

        out_tx = reg.Execute(fix_itk, mov_itk)

        disp_filt = sitk.TransformToDisplacementFieldFilter()
        disp_filt.SetNumberOfThreads(max(1, int(num_threads)))
        disp_filt.SetReferenceImage(fix_itk)
        disp_itk = disp_filt.Execute(out_tx)
        return _itk_disp_to_pixel_flow(disp_itk)


def run_optflow_dis(
    moving_np: np.ndarray,
    fixed_np: np.ndarray,
    preset: str = "medium",
    variational_refinement_iters: int = 5,
) -> np.ndarray:
    """OpenCV DIS Optical Flow (Kroeger et al., ECCV 2016) in exact backward pull convention.

    OpenCV computes `flow(y, x) = (fx, fy)` such that `prev(y, x) ≈ next(y + fy, x + fx)`.
    Passing `prev=fixed`, `next=moving` directly yields the exact backward pull displacement
    on the fixed grid: `dH = flow[..., 1]`, `dW = flow[..., 0]`.
    """
    if not CV2_AVAILABLE:
        raise ImportError("opencv-python-headless is required for `optflow_dis`.")
    mov_u8 = _to_uint8_hw(moving_np)
    fix_u8 = _to_uint8_hw(fixed_np)
    if mov_u8.shape != fix_u8.shape:
        raise ValueError(f"Shape mismatch: moving={mov_u8.shape} vs fixed={fix_u8.shape}")

    preset_map = {
        "ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
        "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
        "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
    }
    p_key = str(preset).lower()
    if p_key not in preset_map:
        raise ValueError(f"Unsupported DIS preset='{preset}'. Expected one of {list(preset_map.keys())}.")

    dis = cv2.DISOpticalFlow_create(preset_map[p_key])
    dis.setUseSpatialPropagation(True)
    dis.setUseMeanNormalization(True)
    dis.setVariationalRefinementIterations(int(variational_refinement_iters))
    flow = dis.calc(fix_u8, mov_u8, None)  # (H, W, 2): [..., 0] = dW, [..., 1] = dH
    disp_px = np.stack([flow[..., 1], flow[..., 0]], axis=0).astype(np.float32, copy=False)
    return np.ascontiguousarray(disp_px, dtype=np.float32)


def run_optflow_farneback(
    moving_np: np.ndarray,
    fixed_np: np.ndarray,
    pyr_scale: float = 0.5,
    levels: int = 5,
    winsize: int = 19,
    iterations: int = 7,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
) -> np.ndarray:
    """OpenCV Farneback Dense Optical Flow (Farneback, SCIA 2003) in exact backward pull convention."""
    if not CV2_AVAILABLE:
        raise ImportError("opencv-python-headless is required for `optflow_farneback`.")
    mov_u8 = _to_uint8_hw(moving_np)
    fix_u8 = _to_uint8_hw(fixed_np)
    if mov_u8.shape != fix_u8.shape:
        raise ValueError(f"Shape mismatch: moving={mov_u8.shape} vs fixed={fix_u8.shape}")

    flow = cv2.calcOpticalFlowFarneback(
        fix_u8,
        mov_u8,
        None,
        float(pyr_scale),
        int(levels),
        int(winsize),
        int(iterations),
        int(poly_n),
        float(poly_sigma),
        0,
    )
    disp_px = np.stack([flow[..., 1], flow[..., 0]], axis=0).astype(np.float32, copy=False)
    return np.ascontiguousarray(disp_px, dtype=np.float32)


_CLASSICAL_RUNNERS: Dict[str, Callable[..., np.ndarray]] = {
    "sitk_diff_demons": run_sitk_diff_demons,
    "sitk_sym_demons": run_sitk_sym_demons,
    "sitk_bspline": run_sitk_bspline,
    "optflow_dis": run_optflow_dis,
    "optflow_farneback": run_optflow_farneback,
}


def _norm_key(name: str) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def is_classical_baseline(name: str) -> bool:
    return _norm_key(name) in _CLASSICAL_ALIASES


def canonical_classical_name(name: str) -> str:
    norm = _norm_key(name)
    if norm not in _CLASSICAL_ALIASES:
        raise KeyError(f"Unknown classical baseline '{name}'. Available: {list_classical_baselines()}")
    return _CLASSICAL_ALIASES[norm]


def list_classical_baselines() -> List[str]:
    names = ["sitk_diff_demons", "sitk_sym_demons", "sitk_bspline"]
    if CV2_AVAILABLE:
        names.extend(["optflow_dis", "optflow_farneback"])
    return names


def run_classical_baseline(
    name: str,
    moving_np: np.ndarray,
    fixed_np: np.ndarray,
    **kwargs,
) -> np.ndarray:
    """Run a named classical registration baseline and return `disp_px` of shape `(2, H, W)`."""
    canon = canonical_classical_name(name)
    return _CLASSICAL_RUNNERS[canon](moving_np, fixed_np, **kwargs)
