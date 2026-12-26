"""Ultrasound Speckle-Invariant Structural Losses & Phase-Transitive Cycle Consistency (v3).

Components (every term independently toggleable for controlled ablations):
1. `MIND2dLoss`: 2D differentiable MIND-SSC / MIND structural descriptor loss with
   scale-relative local noise variance clamping (exact multiplicative gain invariance
   I -> c*I and robust to Rayleigh speckle).
2. `MultiScaleLNCC2d`: Anti-aliased image-pyramid + multi-window 2D Local NCC loss.
3. `CompositeEchoSimLoss`: Toggleable composite SSIM + Multi-Scale LNCC + MIND loss
   with optional `despeckle_sigma` Gaussian pre-filtering (blinds full-res objective
   to 1-2px Rayleigh speckle grains so gradients drive true myocardial wall motion!).
4. `PyramidEchoSimLoss`: Native-scale anti-aliased pyramid deep supervision across
   Level 3 (1/8, 32x32), Level 2 (1/4, 64x64), and Level 1 (1/2, 128x128) strictly
   masked to the raw acoustic sector in Pure Unsupervised mode (ZERO GT mask leakage!).
5. `unsupervised_sector_sim_loss`: Strictly GT-mask-free acoustic-sector similarity.
6. `TransitiveCycleLoss`: Unsupervised cardiac-cycle triplet composition consistency.
7. `SpeckleGateRegLoss`: Coherence-weighted spatial gate regularizer.
"""

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.TransMorph import GaussianSmoothing2d
from tm2d.coords import warp_with_pixel_flow
from tm2d.losses import LNCC2d, SSIMMap2d
from tm2d.proposed.speckle_diff import compose_flows


def _make_gaussian_2d(ksize: int, sigma: float) -> torch.Tensor:
    ksize = int(ksize)
    coords = torch.arange(ksize, dtype=torch.float32) - (ksize // 2)
    g1d = torch.exp(-(coords ** 2) / (2.0 * float(sigma) ** 2))
    g1d = g1d / g1d.sum()
    return (g1d[:, None] * g1d[None, :]).unsqueeze(0).unsqueeze(0)


def _antialias_downsample(x: torch.Tensor, scale: float, min_size: int = 8) -> torch.Tensor:
    H, W = x.shape[2], x.shape[3]
    hs = max(int(round(H * scale)), min_size)
    ws = max(int(round(W * scale)), min_size)
    if hs == H and ws == W:
        return x
    if scale == 0.5 and H % 2 == 0 and W % 2 == 0 and H // 2 >= min_size and W // 2 >= min_size:
        return F.avg_pool2d(x, kernel_size=2, stride=2)
    if scale == 0.25 and H % 4 == 0 and W % 4 == 0 and H // 4 >= min_size and W // 4 >= min_size:
        return F.avg_pool2d(x, kernel_size=4, stride=4)
    return F.interpolate(x, size=(hs, ws), mode="area")


# =========================================================
# 2D Differentiable MIND-SSC / MIND Descriptor Loss
# =========================================================
class MIND2dLoss(nn.Module):
    """
    2D Differentiable MIND-SSC / MIND descriptor loss with exact multiplicative
    gain invariance (I -> c*I) and multi-scale anti-aliased capture radius.
    """

    def __init__(
        self,
        radius: int = 2,
        patch_size: int = 5,
        patch_sigma: float = 1.0,
        scales: Sequence[float] = (1.0, 0.5, 0.25),
        scale_weights: Optional[Sequence[float]] = None,
        mode: str = "ssc",
        loss_type: str = "l1",
        eps: float = 1e-12,
    ):
        super().__init__()
        mode = mode.lower()
        if mode not in ("ssc", "mind4", "mind8"):
            raise ValueError(f"Unsupported MIND mode: {mode}")
        loss_type = loss_type.lower()
        if loss_type not in ("l1", "l2"):
            raise ValueError(f"Unsupported loss_type: {loss_type}")

        self.radius = int(radius)
        self.patch_size = int(patch_size)
        self.patch_pad = self.patch_size // 2
        self.scales = tuple(float(s) for s in scales)
        if scale_weights is None:
            if len(self.scales) == 3:
                scale_weights = (0.45, 0.35, 0.20)
            elif len(self.scales) == 2:
                scale_weights = (0.60, 0.40)
            else:
                scale_weights = tuple(1.0 / len(self.scales) for _ in self.scales)
        if len(self.scales) != len(scale_weights):
            raise ValueError("scales and scale_weights must have equal length.")
        w_sum = sum(float(w) for w in scale_weights)
        self.scale_weights = tuple(float(w) / max(w_sum, 1e-8) for w in scale_weights)
        self.mode = mode
        self.loss_type = loss_type
        self.eps = float(eps)

        self.register_buffer("patch_kernel", _make_gaussian_2d(self.patch_size, patch_sigma))

    def _pairwise_sq_diffs(self, img: torch.Tensor) -> torch.Tensor:
        r = self.radius
        padded = F.pad(img, (r, r, r, r), mode="replicate")
        _, _, Hp, Wp = padded.shape
        H, W = Hp - 2 * r, Wp - 2 * r

        c = padded[:, :, r : r + H, r : r + W]
        n = padded[:, :, 0:H, r : r + W]
        s = padded[:, :, 2 * r : 2 * r + H, r : r + W]
        w = padded[:, :, r : r + H, 0:W]
        e = padded[:, :, r : r + H, 2 * r : 2 * r + W]

        if self.mode == "ssc":
            diffs = [
                (n - s) ** 2, (w - e) ** 2, (n - w) ** 2,
                (n - e) ** 2, (s - w) ** 2, (s - e) ** 2,
            ]
        elif self.mode == "mind4":
            diffs = [(c - n) ** 2, (c - s) ** 2, (c - w) ** 2, (c - e) ** 2]
        else:
            nw = padded[:, :, 0:H, 0:W]
            ne = padded[:, :, 0:H, 2 * r : 2 * r + W]
            sw = padded[:, :, 2 * r : 2 * r + H, 0:W]
            se = padded[:, :, 2 * r : 2 * r + H, 2 * r : 2 * r + W]
            diffs = [
                (c - n) ** 2, (c - s) ** 2, (c - w) ** 2, (c - e) ** 2,
                (c - nw) ** 2, (c - ne) ** 2, (c - sw) ** 2, (c - se) ** 2,
            ]
        return torch.cat(diffs, dim=1)

    def descriptor(self, img: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=img.device.type, enabled=False):
            x = img.float()
            if x.shape[1] > 1:
                x = x.mean(dim=1, keepdim=True)
            dp = self._pairwise_sq_diffs(x)
            K = dp.shape[1]
            k = self.patch_kernel.to(device=x.device, dtype=torch.float32).expand(K, 1, -1, -1)
            if self.patch_pad > 0:
                dp = F.pad(dp, (self.patch_pad,) * 4, mode="replicate")
            dp = F.conv2d(dp, k, groups=K)

            dp_min = dp.min(dim=1, keepdim=True).values
            dp_shift = (dp - dp_min).clamp_min(0.0)

            v = dp.mean(dim=1, keepdim=True)
            v_mean = v.mean(dim=(2, 3), keepdim=True)
            floor = min(self.eps, 1e-12)
            v_min = (0.01 * v_mean).clamp_min(floor)
            v_max = (1000.0 * v_mean).clamp_min(floor)
            v_clamped = torch.maximum(torch.minimum(v, v_max), v_min)

            return torch.exp(-dp_shift / v_clamped)

    def _single_scale_map(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        d_pred = self.descriptor(y_pred)
        d_true = self.descriptor(y_true)
        if self.loss_type == "l1":
            return (d_pred - d_true).abs().mean(dim=1, keepdim=True)
        return (d_pred - d_true).pow(2).mean(dim=1, keepdim=True)

    def loss_map(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            xp = y_pred.float()
            yt = y_true.float()
            H, W = xp.shape[2], xp.shape[3]
            min_sz = 2 * self.radius + 4
            total = torch.zeros((xp.size(0), 1, H, W), device=xp.device, dtype=torch.float32)
            for s, w in zip(self.scales, self.scale_weights):
                if s == 1.0:
                    m = self._single_scale_map(xp, yt)
                else:
                    xp_s = _antialias_downsample(xp, s, min_size=min_sz)
                    yt_s = _antialias_downsample(yt, s, min_size=min_sz)
                    m_s = self._single_scale_map(xp_s, yt_s)
                    m = F.interpolate(m_s, size=(H, W), mode="bilinear", align_corners=True)
                total = total + w * m
            return total

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return self.loss_map(y_pred, y_true).mean()


# =========================================================
# Multi-Scale / Pyramid Local NCC & Composite Similarity
# =========================================================
class MultiScaleLNCC2d(nn.Module):
    """Anti-aliased image-pyramid + multi-window 2D Local NCC loss."""

    def __init__(
        self,
        wins: Sequence[int] = (11,),
        scales: Sequence[float] = (1.0, 0.5, 0.25),
        scale_weights: Optional[Sequence[float]] = None,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.wins = tuple(int(w) for w in wins)
        self.scales = tuple(float(s) for s in scales)
        if scale_weights is None:
            if len(self.scales) == 3:
                scale_weights = (0.35, 0.35, 0.30)
            elif len(self.scales) == 2:
                scale_weights = (0.55, 0.45)
            else:
                scale_weights = tuple(1.0 / len(self.scales) for _ in self.scales)
        w_sum = sum(float(w) for w in scale_weights)
        self.scale_weights = tuple(float(w) / max(w_sum, 1e-8) for w in scale_weights)
        self.modules_lncc = nn.ModuleList([LNCC2d(win=w, eps=eps) for w in self.wins])

    def _eval_wins(self, xp: torch.Tensor, yt: torch.Tensor) -> torch.Tensor:
        acc = None
        w_win = 1.0 / float(len(self.modules_lncc))
        for mod in self.modules_lncc:
            lm = mod.loss_map(xp, yt)
            acc = (w_win * lm) if acc is None else (acc + w_win * lm)
        return acc

    def loss_map(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            xp = y_pred.float()
            yt = y_true.float()
            H, W = xp.shape[2], xp.shape[3]
            min_sz = max(self.wins) + 2
            total = torch.zeros((xp.size(0), 1, H, W), device=xp.device, dtype=torch.float32)
            for s, sw in zip(self.scales, self.scale_weights):
                if s == 1.0:
                    m = self._eval_wins(xp, yt)
                else:
                    xp_s = _antialias_downsample(xp, s, min_size=min_sz)
                    yt_s = _antialias_downsample(yt, s, min_size=min_sz)
                    m_s = self._eval_wins(xp_s, yt_s)
                    m = F.interpolate(m_s, size=(H, W), mode="bilinear", align_corners=True)
                total = total + sw * m
            return total

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return self.loss_map(y_pred, y_true).mean()


class CompositeEchoSimLoss(nn.Module):
    """
    Individually toggleable composite ultrasound similarity loss with optional
    `despeckle_sigma` Gaussian pre-filtering (blinds full-res objective to 1-2px
    Rayleigh speckle grains so gradients drive true myocardial boundary alignment!):
        L_sim = w_ssim * SSIM + w_lncc * MultiScaleLNCC + w_mind * MIND-SSC
    """

    def __init__(
        self,
        w_ssim: float = 0.10,
        w_lncc: float = 0.45,
        w_mind: float = 0.45,
        ssim_win: int = 11,
        lncc_wins: Sequence[int] = (11,),
        lncc_scales: Sequence[float] = (1.0, 0.5, 0.25),
        mind_radius: int = 2,
        mind_patch_size: int = 5,
        mind_scales: Sequence[float] = (1.0, 0.5, 0.25),
        mind_mode: str = "ssc",
        despeckle_sigma: float = 0.0,
    ):
        super().__init__()
        self.w_ssim = float(w_ssim)
        self.w_lncc = float(w_lncc)
        self.w_mind = float(w_mind)
        self.despeckle_sigma = float(despeckle_sigma)
        if (self.w_ssim + self.w_lncc + self.w_mind) <= 0:
            raise ValueError("At least one of (w_ssim, w_lncc, w_mind) must be > 0.")

        self.despeckler = GaussianSmoothing2d(sigma=self.despeckle_sigma) if self.despeckle_sigma > 0 else None
        self.ssim_mod = SSIMMap2d(win_size=ssim_win, data_range=1.0) if self.w_ssim > 0 else None
        self.lncc_mod = MultiScaleLNCC2d(wins=lncc_wins, scales=lncc_scales) if self.w_lncc > 0 else None
        self.mind_mod = (
            MIND2dLoss(
                radius=mind_radius,
                patch_size=mind_patch_size,
                scales=mind_scales,
                mode=mind_mode,
            )
            if self.w_mind > 0
            else None
        )

    def loss_map(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            xp = y_pred.float()
            yt = y_true.float()
            if self.despeckler is not None:
                xp = self.despeckler(xp)
                yt = self.despeckler(yt)
            total = None
            if self.ssim_mod is not None:
                term = self.w_ssim * self.ssim_mod.loss_map(xp, yt)
                total = term if total is None else (total + term)
            if self.lncc_mod is not None:
                term = self.w_lncc * self.lncc_mod.loss_map(xp, yt)
                total = term if total is None else (total + term)
            if self.mind_mod is not None:
                term = self.w_mind * self.mind_mod.loss_map(xp, yt)
                total = term if total is None else (total + term)
            return total

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return self.loss_map(y_pred, y_true).mean()


def build_proposed_sim_loss(
    sim_loss: str = "ssim_lncc_mind",
    device: Optional[torch.device] = None,
    w_ssim: Optional[float] = None,
    w_lncc: Optional[float] = None,
    w_mind: Optional[float] = None,
    lncc_wins: Sequence[int] = (11,),
    lncc_scales: Sequence[float] = (1.0, 0.5, 0.25),
    mind_radius: int = 2,
    mind_scales: Sequence[float] = (1.0, 0.5, 0.25),
    despeckle_sigma: float = 1.0,
) -> CompositeEchoSimLoss:
    """Factory mapping clean ablation names or explicit weights to `CompositeEchoSimLoss`."""
    presets = {
        "ssim": (1.0, 0.0, 0.0),
        "lncc": (0.0, 1.0, 0.0),
        "mind": (0.0, 0.0, 1.0),
        "ssim_lncc": (0.5, 0.5, 0.0),
        "lncc_mind": (0.0, 0.5, 0.5),
        "ms_lncc_mind": (0.0, 0.5, 0.5),
        "ssim_mind": (0.20, 0.0, 0.80),
        "ssim_lncc_mind": (0.10, 0.45, 0.45),
    }
    key = sim_loss.lower()
    if key not in presets:
        raise ValueError(f"Unsupported sim_loss={sim_loss}. Options: {list(presets.keys())}")
    ds, dl, dm = presets[key]
    mod = CompositeEchoSimLoss(
        w_ssim=ds if w_ssim is None else float(w_ssim),
        w_lncc=dl if w_lncc is None else float(w_lncc),
        w_mind=dm if w_mind is None else float(w_mind),
        lncc_wins=lncc_wins,
        lncc_scales=lncc_scales,
        mind_radius=mind_radius,
        mind_scales=mind_scales,
        despeckle_sigma=despeckle_sigma,
    )
    return mod.to(device) if device is not None else mod


class PyramidEchoSimLoss(nn.Module):
    """
    Native-scale anti-aliased pyramid deep supervision across:
      - Level 3 (1/8 res, 32x32): win=5 LNCC + MIND(r=1, p=3) + SSIM(5)
      - Level 2 (1/4 res, 64x64): win=7 LNCC + MIND(r=1, p=3) + SSIM(7)
      - Level 1 (1/2 res, 128x128): win=9 LNCC + MIND(r=2, p=5) + SSIM(9)
    Strictly respects ablated `(w_ssim, w_lncc, w_mind)` weights and raw acoustic sector.
    """

    def __init__(self, w_ssim: float, w_lncc: float, w_mind: float):
        super().__init__()
        self.crit_l3 = CompositeEchoSimLoss(
            w_ssim=w_ssim, w_lncc=w_lncc, w_mind=w_mind,
            ssim_win=5, lncc_wins=(5,), lncc_scales=(1.0,),
            mind_radius=1, mind_patch_size=3, mind_scales=(1.0,),
            mind_mode="ssc", despeckle_sigma=0.0,
        )
        self.crit_l2 = CompositeEchoSimLoss(
            w_ssim=w_ssim, w_lncc=w_lncc, w_mind=w_mind,
            ssim_win=7, lncc_wins=(7,), lncc_scales=(1.0, 0.5),
            mind_radius=1, mind_patch_size=3, mind_scales=(1.0, 0.5),
            mind_mode="ssc", despeckle_sigma=0.0,
        )
        self.crit_l1 = CompositeEchoSimLoss(
            w_ssim=w_ssim, w_lncc=w_lncc, w_mind=w_mind,
            ssim_win=9, lncc_wins=(9,), lncc_scales=(1.0, 0.5),
            mind_radius=2, mind_patch_size=5, mind_scales=(1.0, 0.5),
            mind_mode="ssc", despeckle_sigma=0.0,
        )

    def forward_level(
        self,
        level: int,
        warped: torch.Tensor,
        target: torch.Tensor,
        use_sector_mask: bool = True,
        sector_blend_alpha: float = 0.85,
    ) -> torch.Tensor:
        if level == 3:
            crit = self.crit_l3
        elif level == 2:
            crit = self.crit_l2
        else:
            crit = self.crit_l1
        return unsupervised_sector_sim_loss(
            warped,
            target,
            crit,
            use_sector_mask=use_sector_mask,
            sector_blend_alpha=sector_blend_alpha,
        )


def unsupervised_sector_sim_loss(
    warped: torch.Tensor,
    target_img: torch.Tensor,
    criterion_img: nn.Module,
    use_sector_mask: bool = True,
    sector_blend_alpha: float = 0.85,
) -> torch.Tensor:
    """
    Strictly GT-mask-free similarity loss restricted to the raw acoustic ultrasound sector
    `sector = (target_img.abs() > 1e-6)`. Guarantees ZERO segmentation leakage.
    """
    if not use_sector_mask or not hasattr(criterion_img, "loss_map"):
        return criterion_img(warped, target_img)
    with torch.amp.autocast(device_type=warped.device.type, enabled=False):
        lmap = criterion_img.loss_map(warped.float(), target_img.float())
        full_loss = lmap.mean()
        sector = (target_img.float().abs() > 1e-6).float()
        denom = sector.sum(dim=(1, 2, 3))
        num = (lmap * sector).sum(dim=(1, 2, 3))
        sample_full = lmap.mean(dim=(1, 2, 3))
        sec_loss = torch.where(denom > 1e-6, num / denom.clamp_min(1e-6), sample_full).mean()
        alpha = max(0.0, min(1.0, float(sector_blend_alpha)))
        return (1.0 - alpha) * full_loss + alpha * sec_loss


# =========================================================
# Unsupervised Phase-Transitive Cardiac Cycle Consistency
# =========================================================
class TransitiveCycleLoss(nn.Module):
    """
    Unsupervised Phase-Transitive Composition & Inverse Cycle Consistency for
    cardiac-cycle triplets (I_A, I_B, I_C):

      phi_ABC = compose_flows(disp_ab, disp_bc) = disp_bc + warp(disp_ab, disp_bc)

      (a) Flow-group transitivity: SmoothL1_beta(disp_ac, sg(phi_ABC))
      (b) Warped-image transitivity: L_sim(warp(I_A, phi_ABC), I_C)
      (c) Exact SVF / inverse cycle closure: 0.5 * (|u o u_inv|_1 + |u_inv o u|_1)
      (d) 3-frame closed cardiac loop A -> B -> C -> A: |phi_ABC o u_CA|_1
    """

    def __init__(
        self,
        w_flow: float = 0.30,
        w_img: float = 0.50,
        w_svf_cycle: float = 0.10,
        w_loop: float = 0.10,
        detach_short: bool = True,
        smooth_l1_beta: float = 1.0,
        use_sector_mask: bool = True,
    ):
        super().__init__()
        self.w_flow = float(w_flow)
        self.w_img = float(w_img)
        self.w_svf_cycle = float(w_svf_cycle)
        self.w_loop = float(w_loop)
        self.detach_short = bool(detach_short)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.use_sector_mask = bool(use_sector_mask)

    @staticmethod
    def _masked_mean(err_map: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return err_map.mean()
        m = mask.to(device=err_map.device, dtype=err_map.dtype)
        if m.shape[1] == 1 and err_map.shape[1] > 1:
            m = m.expand_as(err_map)
        denom = m.sum(dim=(1, 2, 3))
        num = (err_map * m).sum(dim=(1, 2, 3))
        fallback = err_map.mean(dim=(1, 2, 3))
        return torch.where(denom > 1e-6, num / denom.clamp_min(1e-6), fallback).mean()

    @staticmethod
    def svf_inverse_cycle_error(disp_fwd: torch.Tensor, disp_inv: torch.Tensor) -> torch.Tensor:
        c1 = compose_flows(disp_fwd, disp_inv)
        c2 = compose_flows(disp_inv, disp_fwd)
        return 0.5 * (c1.abs().mean() + c2.abs().mean())

    def forward(
        self,
        img_a: torch.Tensor,
        img_c: torch.Tensor,
        disp_ab: torch.Tensor,
        disp_bc: torch.Tensor,
        disp_ac: torch.Tensor,
        criterion_img: nn.Module,
        disp_ba_inv: Optional[torch.Tensor] = None,
        disp_cb_inv: Optional[torch.Tensor] = None,
        disp_ca_inv: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=disp_ac.device.type, enabled=False):
            u_ab = disp_ab.float()
            u_bc = disp_bc.float()
            u_ac = disp_ac.float()
            ia = img_a.float()
            ic = img_c.float()
            sec_c = (ic.abs() > 1e-6).float() if self.use_sector_mask else None

            phi_abc = compose_flows(u_ab, u_bc)

            if self.w_flow > 0:
                phi_abc_ref = compose_flows(u_ab.detach(), u_bc.detach()) if self.detach_short else phi_abc
                flow_err = F.smooth_l1_loss(u_ac, phi_abc_ref, beta=self.smooth_l1_beta, reduction="none")
                loss_flow = self._masked_mean(flow_err, sec_c)
            else:
                loss_flow = torch.zeros((), device=u_ac.device, dtype=torch.float32)

            if self.w_img > 0:
                warped_abc = warp_with_pixel_flow(ia, phi_abc, mode="bilinear", padding_mode="border")
                loss_img = unsupervised_sector_sim_loss(
                    warped_abc, ic, criterion_img, use_sector_mask=self.use_sector_mask
                )
            else:
                loss_img = torch.zeros((), device=u_ac.device, dtype=torch.float32)

            if self.w_svf_cycle > 0:
                ic_terms = []
                if disp_ba_inv is not None:
                    ic_terms.append(self.svf_inverse_cycle_error(u_ab, disp_ba_inv.float()))
                if disp_cb_inv is not None:
                    ic_terms.append(self.svf_inverse_cycle_error(u_bc, disp_cb_inv.float()))
                if disp_ca_inv is not None:
                    ic_terms.append(self.svf_inverse_cycle_error(u_ac, disp_ca_inv.float()))
                loss_svf = (
                    sum(ic_terms) / float(len(ic_terms))
                    if ic_terms
                    else torch.zeros((), device=u_ac.device, dtype=torch.float32)
                )
            else:
                loss_svf = torch.zeros((), device=u_ac.device, dtype=torch.float32)

            if self.w_loop > 0 and disp_ca_inv is not None:
                loop_disp = compose_flows(phi_abc, disp_ca_inv.float())
                sec_a = (ia.abs() > 1e-6).float() if self.use_sector_mask else None
                loss_loop = self._masked_mean(loop_disp.abs(), sec_a)
            else:
                loss_loop = torch.zeros((), device=u_ac.device, dtype=torch.float32)

            total = (
                self.w_flow * loss_flow
                + self.w_img * loss_img
                + self.w_svf_cycle * loss_svf
                + self.w_loop * loss_loop
            )
            stats = {
                "trans_total": float(total.detach().item()),
                "trans_flow": float(loss_flow.detach().item()),
                "trans_img": float(loss_img.detach().item()),
                "trans_svf_ic": float(loss_svf.detach().item()),
                "trans_loop": float(loss_loop.detach().item()),
            }
            return total, stats


# =========================================================
# Coherence-Aligned Spatial Gate Regularizer
# =========================================================
class SpeckleGateRegLoss(nn.Module):
    """Coherence-weighted spatial gate sparsity regularizer."""

    def __init__(self, bg_weight: float = 0.05):
        super().__init__()
        self.bg_weight = float(bg_weight)

    def forward(self, gate_map: torch.Tensor, speckle_coh: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.amp.autocast(device_type=gate_map.device.type, enabled=False):
            g = gate_map.float()
            if speckle_coh is None:
                return g.mean()
            penalty_w = self.bg_weight + (1.0 - speckle_coh.float().detach().clamp(0.0, 1.0))
            return (penalty_w * g).mean()
