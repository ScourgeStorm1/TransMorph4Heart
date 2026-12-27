"""Pure quantitative registration metrics (strict absent-class handling, mm spacing, pixel Jacobian, ICE)."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .coords import warp_with_pixel_flow

try:
    from scipy.ndimage import binary_erosion, distance_transform_edt
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


# =========================================================
# NaN-Safe Accumulators
# =========================================================
class MetricTracker:
    """NaN/Inf-safe scalar accumulator tracking mean, std, and valid count."""

    def __init__(self):
        self.values: List[float] = []

    def update(self, v, n: int = 1):
        if v is None:
            return
        fv = float(v)
        if np.isnan(fv) or np.isinf(fv):
            return
        for _ in range(max(int(n), 1)):
            self.values.append(fv)

    @property
    def avg(self) -> float:
        return float(np.mean(self.values)) if self.values else float("nan")

    @property
    def std(self) -> float:
        return float(np.std(self.values)) if self.values else float("nan")

    @property
    def count(self) -> int:
        return len(self.values)


class AverageMeter:
    """Lightweight NaN/Inf-safe running weighted average for training loops."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = float("nan")

    def update(self, val: float, n: int = 1):
        v = float(val)
        if np.isnan(v) or np.isinf(v):
            return
        self.val = v
        self.sum += v * int(n)
        self.count += int(n)
        self.avg = self.sum / max(self.count, 1)


# =========================================================
# Image Similarity Metrics
# =========================================================
def mse_metric(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.mean((x.float() - y.float()) ** 2)


def mae_metric(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(x.float() - y.float()))


def global_ncc_metric(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    yf = y.float()
    x_c = xf - xf.mean(dim=(2, 3), keepdim=True)
    y_c = yf - yf.mean(dim=(2, 3), keepdim=True)
    num = (x_c * y_c).mean(dim=(2, 3))
    den = torch.sqrt((x_c ** 2).mean(dim=(2, 3)) * (y_c ** 2).mean(dim=(2, 3)) + eps)
    return (num / (den + eps)).mean()


def local_ncc_metric(x: torch.Tensor, y: torch.Tensor, win: int = 9, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    yf = y.float()
    filt = torch.ones((1, 1, win, win), device=xf.device, dtype=xf.dtype)
    pad = win // 2
    win_size = float(win * win)

    x_sum = F.conv2d(xf, filt, padding=pad)
    y_sum = F.conv2d(yf, filt, padding=pad)
    x2_sum = F.conv2d(xf * xf, filt, padding=pad)
    y2_sum = F.conv2d(yf * yf, filt, padding=pad)
    xy_sum = F.conv2d(xf * yf, filt, padding=pad)

    u_x = x_sum / win_size
    u_y = y_sum / win_size
    cross = xy_sum - u_y * x_sum - u_x * y_sum + u_x * u_y * win_size
    x_var = (x2_sum - 2.0 * u_x * x_sum + u_x * u_x * win_size).clamp_min(0.0)
    y_var = (y2_sum - 2.0 * u_y * y_sum + u_y * u_y * win_size).clamp_min(0.0)

    cc = (cross * cross) / (x_var * y_var + eps)
    return cc.clamp(0.0, 1.0).mean()


# =========================================================
# Pixel-Space Deformation & Topology Metrics
# =========================================================
def jacobian_determinant_2d(disp_px: torch.Tensor) -> torch.Tensor:
    """Discrete Jacobian determinant of phi(h, w) = (h + u, w + v) on pixel displacement [B, 2, H, W]."""
    u = disp_px[:, 0].float()
    v = disp_px[:, 1].float()
    du_dh = u[:, 1:, :-1] - u[:, :-1, :-1]
    du_dw = u[:, :-1, 1:] - u[:, :-1, :-1]
    dv_dh = v[:, 1:, :-1] - v[:, :-1, :-1]
    dv_dw = v[:, :-1, 1:] - v[:, :-1, :-1]
    return (1.0 + du_dh) * (1.0 + dv_dw) - du_dw * dv_dh


def jacobian_determinant_4dir_2d(disp_px: torch.Tensor) -> torch.Tensor:
    """
    4-direction discrete Jacobian determinant (2D analog of Liu et al., IJCV 2024) on interior grid [1:-1, 1:-1].
    Computes all 4 corner finite-difference stencils {(++), (+-), (-+), (--)} -> tensor [B, 4, H-2, W-2].
    A pixel is topologically folded if ANY of the 4 corner determinants <= 0.
    """
    u = disp_px[:, 0].float()
    v = disp_px[:, 1].float()

    du_dh_p = u[:, 2:, 1:-1] - u[:, 1:-1, 1:-1]
    du_dh_m = u[:, 1:-1, 1:-1] - u[:, :-2, 1:-1]
    du_dw_p = u[:, 1:-1, 2:] - u[:, 1:-1, 1:-1]
    du_dw_m = u[:, 1:-1, 1:-1] - u[:, 1:-1, :-2]

    dv_dh_p = v[:, 2:, 1:-1] - v[:, 1:-1, 1:-1]
    dv_dh_m = v[:, 1:-1, 1:-1] - v[:, :-2, 1:-1]
    dv_dw_p = v[:, 1:-1, 2:] - v[:, 1:-1, 1:-1]
    dv_dw_m = v[:, 1:-1, 1:-1] - v[:, 1:-1, :-2]

    j_pp = (1.0 + du_dh_p) * (1.0 + dv_dw_p) - du_dw_p * dv_dh_p
    j_pm = (1.0 + du_dh_p) * (1.0 + dv_dw_m) - du_dw_m * dv_dh_p
    j_mp = (1.0 + du_dh_m) * (1.0 + dv_dw_p) - du_dw_p * dv_dh_m
    j_mm = (1.0 + du_dh_m) * (1.0 + dv_dw_m) - du_dw_m * dv_dh_m
    return torch.stack([j_pp, j_pm, j_mp, j_mm], dim=1)


def jacobian_stats(disp_px: torch.Tensor, roi_mask: Optional[torch.Tensor] = None) -> Dict[str, float]:
    jac = jacobian_determinant_2d(disp_px)
    fold_ratio = float((jac <= 0).float().mean().item())
    jac_mean = float(jac.mean().item())
    jac_std = float(jac.std(unbiased=False).item())
    log_jac_std = float(torch.log(jac.clamp_min(1e-6)).std(unbiased=False).item())

    fold_ratio_heart = float("nan")
    if roi_mask is not None:
        m = (roi_mask[:, 0, :-1, :-1] > 0.5).float()
        if m.sum().item() > 0:
            fold_ratio_heart = float((((jac <= 0).float() * m).sum() / m.sum()).item())

    fold_ratio_4dir = float("nan")
    fold_ratio_heart_4dir = float("nan")
    if disp_px.shape[2] >= 3 and disp_px.shape[3] >= 3:
        jac4 = jacobian_determinant_4dir_2d(disp_px)
        folded4 = (jac4 <= 0).any(dim=1).float()
        fold_ratio_4dir = float(folded4.mean().item())
        if roi_mask is not None:
            m4 = (roi_mask[:, 0, 1:-1, 1:-1] > 0.5).float()
            if m4.sum().item() > 0:
                fold_ratio_heart_4dir = float(((folded4 * m4).sum() / m4.sum()).item())

    return {
        "fold_ratio": fold_ratio,
        "fold_ratio_heart": fold_ratio_heart,
        "fold_ratio_4dir": fold_ratio_4dir,
        "fold_ratio_heart_4dir": fold_ratio_heart_4dir,
        "jac_mean": jac_mean,
        "jac_std": jac_std,
        "log_jac_std": log_jac_std,
    }


def flow_magnitude(disp_px: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((disp_px.float() ** 2).sum(dim=1, keepdim=True) + 1e-8)


def inverse_consistency_error(
    disp_fwd_px: torch.Tensor,
    disp_bwd_px: torch.Tensor,
    roi_mask: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    """Compute Inverse Consistency Error ||u_fwd(x) + u_bwd(x + u_fwd(x))||_2 in pixels."""
    warped_bwd = warp_with_pixel_flow(disp_bwd_px, disp_fwd_px, mode="bilinear", padding_mode="border")
    err = torch.sqrt(((disp_fwd_px.float() + warped_bwd) ** 2).sum(dim=1, keepdim=True) + 1e-8)
    ice_all = float(err.mean().item())
    ice_heart = float("nan")
    if roi_mask is not None and (roi_mask > 0.5).sum().item() > 0:
        m = (roi_mask > 0.5).float()
        ice_heart = float(((err * m).sum() / m.sum()).item())
    return ice_all, ice_heart


def get_heart_bg_masks(seg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if seg.dim() == 3:
        seg = seg.unsqueeze(1)
    heart = (seg > 0).float() if seg.shape[1] == 1 else seg[:, 1:].sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    return heart, 1.0 - heart


def region_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    num = (x * mask).sum(dim=(1, 2, 3))
    den = mask.sum(dim=(1, 2, 3)).clamp_min(eps)
    return (num / den).mean()


# =========================================================
# Strict Segmentation Metrics (Dice, HD95, ASSD in px & mm)
# =========================================================
def _surface_distances(
    mask1: np.ndarray,
    mask2: np.ndarray,
    spacing_hw: Optional[Tuple[float, float]] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if not SCIPY_AVAILABLE:
        return None, None
    s1 = mask1.astype(bool)
    s2 = mask2.astype(bool)
    if s1.sum() == 0 or s2.sum() == 0:
        return None, None

    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    surf1 = np.logical_xor(s1, binary_erosion(s1, structure=struct, border_value=0))
    surf2 = np.logical_xor(s2, binary_erosion(s2, structure=struct, border_value=0))
    if surf1.sum() == 0:
        surf1 = s1
    if surf2.sum() == 0:
        surf2 = s2

    sampling = tuple(float(v) for v in spacing_hw) if spacing_hw is not None else None
    dt1 = distance_transform_edt(~surf1, sampling=sampling)
    dt2 = distance_transform_edt(~surf2, sampling=sampling)
    return dt2[surf1], dt1[surf2]


def hd95_assd_binary(
    pred: np.ndarray,
    target: np.ndarray,
    spacing_hw: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float]:
    if not SCIPY_AVAILABLE:
        return float("nan"), float("nan")
    d12, d21 = _surface_distances(pred, target, spacing_hw=spacing_hw)
    if d12 is None or d21 is None or len(d12) == 0 or len(d21) == 0:
        return float("nan"), float("nan")
    all_d = np.concatenate([d12, d21], axis=0)
    return float(np.percentile(all_d, 95)), float(0.5 * (d12.mean() + d21.mean()))


def seg_metrics_multiclass(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: Optional[int] = None,
    exclude_background: bool = True,
    spacing_hw: Optional[Tuple[float, float]] = None,
    compute_surface: bool = True,
) -> Dict[str, object]:
    """
    Strict multi-class Dice, HD95 (px & mm), and ASSD (px & mm).
    Absent classes (denom == 0 in both pred and target) are skipped, NEVER faked as Dice=1.0 / HD95=0.0.
    """
    if pred.dim() == 4 and pred.shape[1] == 1:
        pred = pred[:, 0]
    if target.dim() == 4 and target.shape[1] == 1:
        target = target[:, 0]

    pred_np = pred.detach().cpu().numpy().astype(np.int32)
    target_np = target.detach().cpu().numpy().astype(np.int32)
    if num_classes is None:
        num_classes = int(max(pred_np.max(), target_np.max()) + 1)

    start_cls = 1 if exclude_background else 0
    has_phys = (
        spacing_hw is not None
        and len(spacing_hw) == 2
        and all(np.isfinite(s) and s > 0 for s in spacing_hw)
    )

    case_dices, case_hd_px, case_as_px, case_hd_mm, case_as_mm = [], [], [], [], []
    per_cls_lists: Dict[int, List[float]] = {c: [] for c in range(start_cls, num_classes)}

    for b in range(pred_np.shape[0]):
        b_dice, b_hd_px, b_as_px, b_hd_mm, b_as_mm = [], [], [], [], []
        for c in range(start_cls, num_classes):
            pb = pred_np[b] == c
            tb = target_np[b] == c
            denom = int(pb.sum()) + int(tb.sum())
            if denom == 0:
                continue

            d = (2.0 * int((pb & tb).sum())) / float(denom)
            b_dice.append(d)
            per_cls_lists[c].append(d)

            if compute_surface:
                hd_px, as_px = hd95_assd_binary(pb, tb, spacing_hw=None)
                if not np.isnan(hd_px):
                    b_hd_px.append(hd_px)
                if not np.isnan(as_px):
                    b_as_px.append(as_px)
                if has_phys:
                    hd_mm, as_mm = hd95_assd_binary(pb, tb, spacing_hw=spacing_hw)
                    if not np.isnan(hd_mm):
                        b_hd_mm.append(hd_mm)
                    if not np.isnan(as_mm):
                        b_as_mm.append(as_mm)

        if b_dice:
            case_dices.append(float(np.mean(b_dice)))
        if b_hd_px:
            case_hd_px.append(float(np.mean(b_hd_px)))
        if b_as_px:
            case_as_px.append(float(np.mean(b_as_px)))
        if b_hd_mm:
            case_hd_mm.append(float(np.mean(b_hd_mm)))
        if b_as_mm:
            case_as_mm.append(float(np.mean(b_as_mm)))

    return {
        "dice": float(np.mean(case_dices)) if case_dices else float("nan"),
        "hd95_px": float(np.mean(case_hd_px)) if case_hd_px else float("nan"),
        "assd_px": float(np.mean(case_as_px)) if case_as_px else float("nan"),
        "hd95_mm": float(np.mean(case_hd_mm)) if case_hd_mm else float("nan"),
        "assd_mm": float(np.mean(case_as_mm)) if case_as_mm else float("nan"),
        "per_class_dice": {
            c: (float(np.mean(vals)) if vals else float("nan"))
            for c, vals in per_cls_lists.items()
        },
    }


def dice_mean_strict(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: Optional[int] = None,
    exclude_background: bool = True,
) -> float:
    return float(
        seg_metrics_multiclass(
            pred, target, num_classes=num_classes, exclude_background=exclude_background, compute_surface=False
        )["dice"]
    )
