"""Pure 2D cardiac ultrasound registration losses and vectorized ROI weighting."""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .coords import warp_with_pixel_flow


# =========================================================
# Image Similarity Losses (Vectorized Spatial Maps)
# =========================================================
class SSIMMap2d(nn.Module):
    """Cached, AMP-safe 2D SSIM loss exposing both scalar forward() and spatial loss_map()."""

    def __init__(self, win_size: int = 11, sigma: float = 1.5, data_range: float = 1.0):
        super().__init__()
        self.win_size = int(win_size)
        self.data_range = float(data_range)
        coords = torch.arange(self.win_size, dtype=torch.float32) - (self.win_size // 2)
        g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g1d = g1d / g1d.sum()
        g2d = (g1d[:, None] * g1d[None, :]).unsqueeze(0).unsqueeze(0)
        self.register_buffer("window", g2d)

    def loss_map(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        x = y_pred.float()
        y = y_true.float()
        C = x.shape[1]
        win = self.window.to(device=x.device, dtype=x.dtype).expand(C, 1, self.win_size, self.win_size)
        pad = self.win_size // 2

        mu1 = F.conv2d(x, win, padding=pad, groups=C)
        mu2 = F.conv2d(y, win, padding=pad, groups=C)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

        sigma1_sq = (F.conv2d(x * x, win, padding=pad, groups=C) - mu1_sq).clamp_min(0.0)
        sigma2_sq = (F.conv2d(y * y, win, padding=pad, groups=C) - mu2_sq).clamp_min(0.0)
        sigma12 = F.conv2d(x * y, win, padding=pad, groups=C) - mu1_mu2

        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2
        ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
        )
        return (1.0 - ssim_map.clamp(-1.0, 1.0)).mean(dim=1, keepdim=True)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return self.loss_map(y_pred, y_true).mean()


class LNCC2d(nn.Module):
    """AMP-safe 2D Local Normalized Cross-Correlation loss returning (1 - LNCC) in [0, 1]."""

    def __init__(self, win: int = 9, eps: float = 1e-5):
        super().__init__()
        self.win = int(win)
        self.eps = float(eps)
        self.register_buffer("filt", torch.ones(1, 1, self.win, self.win))

    def loss_map(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        x = y_pred.float()
        y = y_true.float()
        filt = self.filt.to(device=x.device, dtype=x.dtype)
        pad = self.win // 2
        win_size = float(self.win * self.win)

        x_sum = F.conv2d(x, filt, padding=pad)
        y_sum = F.conv2d(y, filt, padding=pad)
        x2_sum = F.conv2d(x * x, filt, padding=pad)
        y2_sum = F.conv2d(y * y, filt, padding=pad)
        xy_sum = F.conv2d(x * y, filt, padding=pad)

        u_x = x_sum / win_size
        u_y = y_sum / win_size
        cross = xy_sum - u_y * x_sum - u_x * y_sum + u_x * u_y * win_size
        x_var = (x2_sum - 2.0 * u_x * x_sum + u_x * u_x * win_size).clamp_min(0.0)
        y_var = (y2_sum - 2.0 * u_y * y_sum + u_y * u_y * win_size).clamp_min(0.0)

        cc = (cross * cross) / (x_var * y_var + self.eps)
        return 1.0 - cc.clamp(0.0, 1.0)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return self.loss_map(y_pred, y_true).mean()


class SSIMLNCCLoss(nn.Module):
    """Blended SSIM + Local NCC loss tailored to echocardiography."""

    def __init__(self, ssim_weight: float = 0.5, lncc_weight: float = 0.5, lncc_win: int = 9):
        super().__init__()
        self.ssim_weight = float(ssim_weight)
        self.lncc_weight = float(lncc_weight)
        self.ssim_loss = SSIMMap2d(win_size=11, data_range=1.0)
        self.lncc_loss = LNCC2d(win=lncc_win)

    def loss_map(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return (
            self.ssim_weight * self.ssim_loss.loss_map(y_pred, y_true)
            + self.lncc_weight * self.lncc_loss.loss_map(y_pred, y_true)
        )

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return self.loss_map(y_pred, y_true).mean()


class MSEMap2d(nn.Module):
    def loss_map(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return (y_pred.float() - y_true.float()).pow(2)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return self.loss_map(y_pred, y_true).mean()


class GlobalNCCLoss2d(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        x = y_pred.float() - y_pred.float().mean(dim=(2, 3), keepdim=True)
        y = y_true.float() - y_true.float().mean(dim=(2, 3), keepdim=True)
        num = (x * y).mean(dim=(2, 3))
        den = torch.sqrt((x ** 2).mean(dim=(2, 3)) * (y ** 2).mean(dim=(2, 3)) + self.eps)
        return 1.0 - (num / (den + self.eps)).mean()


def build_similarity_loss(name: str, device: torch.device, lncc_win: int = 9) -> nn.Module:
    name = name.lower()
    if name == "ssim":
        return SSIMMap2d(win_size=11, data_range=1.0).to(device)
    if name == "lncc":
        return LNCC2d(win=lncc_win).to(device)
    if name == "ssim_lncc":
        return SSIMLNCCLoss(ssim_weight=0.5, lncc_weight=0.5, lncc_win=lncc_win).to(device)
    if name == "mse":
        return MSEMap2d().to(device)
    if name == "ncc":
        return GlobalNCCLoss2d().to(device)
    raise ValueError(f"Unsupported sim_loss: {name}")


# =========================================================
# ROI-Weighted Similarity Helper (Zero GPU-CPU Sync)
# =========================================================
def build_sim_roi_mask(
    target_img: torch.Tensor,
    target_seg: torch.Tensor,
    roi_mode: str = "heart_dilate_sector",
    dilate_kernel: int = 31,
) -> torch.Tensor:
    if target_seg.dim() == 3:
        target_seg = target_seg.unsqueeze(1)
    sector = (target_img.abs() > 1e-6).float()
    heart = (target_seg > 0).float()

    mode = roi_mode.lower()
    if mode == "none":
        return torch.ones_like(sector)
    if mode == "sector":
        return sector
    if mode == "heart":
        return heart
    if mode == "heart_sector":
        return heart * sector

    if dilate_kernel > 1:
        pad = dilate_kernel // 2
        heart_dil = (F.max_pool2d(heart, kernel_size=dilate_kernel, stride=1, padding=pad) > 0).float()
    else:
        heart_dil = heart

    if mode == "heart_dilate":
        return heart_dil
    if mode == "heart_dilate_sector":
        return heart_dil * sector
    raise ValueError(f"Unsupported roi_mode: {roi_mode}")


def compute_roi_blended_sim_loss(
    warped: torch.Tensor,
    target_img: torch.Tensor,
    target_seg: torch.Tensor,
    criterion_img: nn.Module,
    roi_mode: str = "heart_dilate_sector",
    roi_sim_alpha: float = 0.8,
    roi_dilate_kernel: int = 31,
) -> torch.Tensor:
    """Blended global + pixel-masked ROI similarity in ONE vectorized GPU pass."""
    if not hasattr(criterion_img, "loss_map") or roi_mode == "none" or roi_sim_alpha <= 0:
        return criterion_img(warped, target_img)

    loss_map = criterion_img.loss_map(warped, target_img)
    full_loss = loss_map.mean()
    roi_mask = build_sim_roi_mask(target_img, target_seg, roi_mode=roi_mode, dilate_kernel=roi_dilate_kernel)
    roi_mask = roi_mask.to(dtype=loss_map.dtype)

    roi_denom = roi_mask.sum(dim=(1, 2, 3))
    roi_num = (loss_map * roi_mask).sum(dim=(1, 2, 3))
    sample_full = loss_map.mean(dim=(1, 2, 3))
    roi_loss = torch.where(roi_denom > 1e-6, roi_num / roi_denom.clamp_min(1e-6), sample_full).mean()

    alpha = float(np.clip(roi_sim_alpha, 0.0, 1.0))
    return (1.0 - alpha) * full_loss + alpha * roi_loss


# =========================================================
# Anatomical & Topological Regularization Losses
# =========================================================
def soft_dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    exclude_background: bool = True,
) -> torch.Tensor:
    """Strict batch soft Dice loss over [B, C, H, W]; skips absent classes cleanly."""
    p = pred.float()
    t = target.float()
    if exclude_background and p.shape[1] > 1:
        p, t = p[:, 1:], t[:, 1:]

    dims = (0, 2, 3)
    inter = (p * t).sum(dim=dims)
    denom = p.sum(dim=dims) + t.sum(dim=dims)
    valid = denom > eps
    if not valid.any():
        return torch.zeros((), device=p.device, dtype=p.dtype)
    return 1.0 - ((2.0 * inter[valid] + eps) / (denom[valid] + eps)).mean()


class Grad2d(nn.Module):
    """First-order 2D spatial gradient regularizer supporting l1, l2, charbonnier, and optional edge weighting."""

    def __init__(
        self,
        penalty: str = "l2",
        edge_aware: bool = False,
        edge_lambda: float = 2.0,
        charbonnier_eps: float = 1e-3,
        scale: float = 1.0,
    ):
        super().__init__()
        self.penalty = penalty.lower()
        self.edge_aware = edge_aware
        self.edge_lambda = edge_lambda
        self.charbonnier_eps = charbonnier_eps
        self.scale = float(scale)

    def forward(self, disp: torch.Tensor, ref: torch.Tensor = None) -> torch.Tensor:
        f = disp.float()
        dy = f[:, :, 1:, :] - f[:, :, :-1, :]
        dx = f[:, :, :, 1:] - f[:, :, :, :-1]

        if self.penalty == "l2":
            dy, dx = dy * dy, dx * dx
        elif self.penalty == "l1":
            dy, dx = dy.abs(), dx.abs()
        else:
            eps2 = self.charbonnier_eps ** 2
            dy, dx = torch.sqrt(dy * dy + eps2), torch.sqrt(dx * dx + eps2)

        if self.edge_aware and ref is not None and ref.dim() == 4:
            ref_m = ref.float().mean(dim=1, keepdim=True)
            wx = torch.exp(-self.edge_lambda * (ref_m[:, :, :, 1:] - ref_m[:, :, :, :-1]).abs()).detach()
            wy = torch.exp(-self.edge_lambda * (ref_m[:, :, 1:, :] - ref_m[:, :, :-1, :]).abs()).detach()
            dx, dy = dx * wx, dy * wy

        return 0.5 * (dx.mean() + dy.mean()) * self.scale


class BendingEnergy2d(nn.Module):
    """Second-order 2D bending energy (permits smooth radial LV contraction while suppressing speckle jitter)."""

    def forward(self, disp_px: torch.Tensor, ref: torch.Tensor = None) -> torch.Tensor:
        d = disp_px.float()
        dy = d[:, :, 1:, :] - d[:, :, :-1, :]
        dx = d[:, :, :, 1:] - d[:, :, :, :-1]
        dyy = dy[:, :, 1:, :] - dy[:, :, :-1, :]
        dxx = dx[:, :, :, 1:] - dx[:, :, :, :-1]
        dxy = dy[:, :, :, 1:] - dy[:, :, :, :-1]
        return (dyy.pow(2).mean() + dxx.pow(2).mean() + 2.0 * dxy.pow(2).mean()) / 4.0


def multi_scale_smoothness(
    disp_px: torch.Tensor,
    reg_fn: nn.Module,
    scales: Tuple[float, ...] = (1.0, 0.5, 0.25),
    weights: Tuple[float, ...] = (1.0, 0.4, 0.2),
) -> torch.Tensor:
    total = torch.zeros((), device=disp_px.device, dtype=torch.float32)
    for s, w in zip(scales, weights):
        f = disp_px if s == 1.0 else F.interpolate(disp_px.float(), scale_factor=s, mode="bilinear", align_corners=True) * s
        total = total + float(w) * reg_fn(f)
    return total


class JacobianDetLoss2d(nn.Module):
    """Explicit anti-folding barrier penalizing det(J) < margin on pixel-unit displacement."""

    def __init__(self, margin: float = 0.1):
        super().__init__()
        self.margin = float(margin)

    def forward(self, disp_px: torch.Tensor) -> torch.Tensor:
        u = disp_px[:, 0].float()
        v = disp_px[:, 1].float()
        du_dh = u[:, 1:, :-1] - u[:, :-1, :-1]
        du_dw = u[:, :-1, 1:] - u[:, :-1, :-1]
        dv_dh = v[:, 1:, :-1] - v[:, :-1, :-1]
        dv_dw = v[:, :-1, 1:] - v[:, :-1, :-1]
        jac = (1.0 + du_dh) * (1.0 + dv_dw) - du_dw * dv_dh
        return F.relu(self.margin - jac).pow(2).mean()


class InverseConsistencyLoss2d(nn.Module):
    """Symmetric bidirectional inverse consistency loss in pixel units."""

    def forward(self, disp_fwd_px: torch.Tensor, disp_bwd_px: torch.Tensor) -> torch.Tensor:
        fwd = disp_fwd_px.float()
        bwd = disp_bwd_px.float()
        warped_bwd = warp_with_pixel_flow(bwd, fwd, mode="bilinear", padding_mode="border")
        warped_fwd = warp_with_pixel_flow(fwd, bwd, mode="bilinear", padding_mode="border")
        return 0.5 * ((fwd + warped_bwd).pow(2).mean() + (bwd + warped_fwd).pow(2).mean())
