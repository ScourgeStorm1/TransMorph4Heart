"""Faithful 2D LapIRN (3-Level Coarse-to-Fine Laplacian Pyramid Registration Network).

Reference:
  - Mok, T. C. W., & Chung, A. C. S. (2020).
    Large Deformation Diffeomorphic Image Registration with Laplacian Pyramid Networks.
    MICCAI 2020, LNCS 12263, pp. 211-221.
  - Mok, T. C. W., & Chung, A. C. S. (2021).
    Conditional Deformable Image Registration with Convolutional Neural Network (cLapIRN).
    MICCAI 2021 / CVPR 2020-2021 pyramid registration family.

Design highlights:
  - 3-level image pyramid: 1/4 resolution -> 1/2 resolution -> full resolution.
  - Residual CNN blocks at each scale with cross-scale feature propagation.
  - Exact FP32 pull-warp displacement composition at each level:
        compose(u_prev, du) = du + warp(u_prev, du)
    so that warp(warp(I, u_prev), du) == warp(I, compose(u_prev, du)).
  - Optional diffeomorphic SVF integration (`use_svf=True`) per level.
"""

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from tm2d.coords import SpatialTransformer2d, warp_with_pixel_flow
from tm2d.losses import compute_roi_blended_sim_loss
from .voxelmorph import VecInt2d, _init_flow_conv, resize_disp_2d


def compose_pixel_flow_2d(first_disp: torch.Tensor, second_disp: torch.Tensor) -> torch.Tensor:
    """Exact FP32 pull-warp displacement composition in pixel coordinates.

    Given:
      I1(x) = I(x + first_disp(x))
      I2(x) = I1(x + second_disp(x))
    Then:
      I2(x) = I(x + second_disp(x) + first_disp(x + second_disp(x)))
    so `composed = second_disp + warp_with_pixel_flow(first_disp, second_disp)`.
    """
    with torch.amp.autocast(device_type=first_disp.device.type, enabled=False):
        u1 = first_disp.float()
        u2 = second_disp.float()
        warped_u1 = warp_with_pixel_flow(u1, u2, mode="bilinear", padding_mode="border")
        return u2 + warped_u1


class _ResBlock2d(nn.Module):
    """Residual convolutional block used in LapIRN pyramid stages."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.act2 = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.conv1(x))
        out = self.conv2(out)
        return self.act2(x + out)


class _LapIRNStage(nn.Module):
    """Single resolution stage of LapIRN predicting a residual 2D displacement field."""

    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        num_res_blocks: int = 4,
        prev_feat_channels: int = 0,
        max_disp_ratio: float = 0.4,
    ):
        super().__init__()
        self.max_disp_ratio = float(max_disp_ratio)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        if prev_feat_channels > 0:
            self.fuse_prev = nn.Sequential(
                nn.Conv2d(base_channels + prev_feat_channels, base_channels, kernel_size=3, stride=1, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            )
        else:
            self.fuse_prev = None

        mid_ch = base_channels * 2
        self.down = nn.Sequential(
            nn.Conv2d(base_channels, mid_ch, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res_blocks = nn.Sequential(*[_ResBlock2d(mid_ch) for _ in range(num_res_blocks)])
        self.up_conv = nn.Sequential(
            nn.Conv2d(mid_ch + base_channels, base_channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.flow_head = nn.Conv2d(base_channels, 2, kernel_size=3, stride=1, padding=1)
        _init_flow_conv(self.flow_head, weight_std=1e-5, bias_val=0.0)

    def forward(
        self,
        x_in: torch.Tensor,
        prev_feat: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, w = x_in.shape[2], x_in.shape[3]
        s = self.stem(x_in)
        if self.fuse_prev is not None and prev_feat is not None:
            pf = F.interpolate(prev_feat, size=(h, w), mode="bilinear", align_corners=False)
            s = self.fuse_prev(torch.cat([s, pf], dim=1))

        d = self.down(s)
        d = self.res_blocks(d)
        u = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        feat = self.up_conv(torch.cat([u, s], dim=1))

        raw = self.flow_head(feat).float()
        # Smoothly bound residual displacement while keeping exact unit slope at 0
        max_h = max(self.max_disp_ratio * float(h), 1.0)
        max_w = max(self.max_disp_ratio * float(w), 1.0)
        du_h = max_h * torch.tanh(raw[:, 0:1] / max_h)
        du_w = max_w * torch.tanh(raw[:, 1:2] / max_w)
        du = torch.cat([du_h, du_w], dim=1)
        return du, feat


class LapIRN2D(nn.Module):
    """3-level coarse-to-fine 2D Laplacian Pyramid Image Registration Network.

    Default `base_channels=48, num_res_blocks=4` gives ~2.6M parameters across the
    three pyramid stages (1/4, 1/2, 1/1 resolution).
    """

    def __init__(
        self,
        img_size: Tuple[int, int] = (256, 256),
        base_channels: int = 48,
        num_res_blocks: int = 4,
        use_svf: bool = False,
        int_steps: int = 7,
        max_disp_ratio: float = 0.4,
    ):
        super().__init__()
        self.img_size = tuple(int(s) for s in img_size)
        self.use_svf = bool(use_svf)
        self.int_steps = int(int_steps)

        h, w = self.img_size
        self.size_lv3 = (h, w)
        self.size_lv2 = (max(h // 2, 1), max(w // 2, 1))
        self.size_lv1 = (max(h // 4, 1), max(w // 4, 1))

        self.stage1 = _LapIRNStage(
            in_channels=2,
            base_channels=base_channels,
            num_res_blocks=num_res_blocks,
            prev_feat_channels=0,
            max_disp_ratio=max_disp_ratio,
        )
        self.stage2 = _LapIRNStage(
            in_channels=4,
            base_channels=base_channels,
            num_res_blocks=num_res_blocks,
            prev_feat_channels=base_channels,
            max_disp_ratio=max_disp_ratio,
        )
        self.stage3 = _LapIRNStage(
            in_channels=4,
            base_channels=base_channels,
            num_res_blocks=num_res_blocks,
            prev_feat_channels=base_channels,
            max_disp_ratio=max_disp_ratio,
        )

        self.stn_lv1 = SpatialTransformer2d(self.size_lv1, mode="bilinear", padding_mode="border")
        self.stn_lv2 = SpatialTransformer2d(self.size_lv2, mode="bilinear", padding_mode="border")
        self.stn_lv3 = SpatialTransformer2d(self.size_lv3, mode="bilinear", padding_mode="border")

        if self.use_svf:
            self.vec_lv1 = VecInt2d(self.size_lv1, nsteps=self.int_steps)
            self.vec_lv2 = VecInt2d(self.size_lv2, nsteps=self.int_steps)
            self.vec_lv3 = VecInt2d(self.size_lv3, nsteps=self.int_steps)
        else:
            self.vec_lv1 = None
            self.vec_lv2 = None
            self.vec_lv3 = None

    @staticmethod
    def _normalize_disp_for_input(disp: torch.Tensor) -> torch.Tensor:
        """Scale pixel displacement to O(1) range before feeding as CNN input channels."""
        h, w = disp.shape[2], disp.shape[3]
        norm = torch.empty_like(disp)
        norm[:, 0] = disp[:, 0] / max(float(h) * 0.5, 1.0)
        norm[:, 1] = disp[:, 1] / max(float(w) * 0.5, 1.0)
        return norm

    def forward_with_aux(
        self,
        moving: torch.Tensor,
        fixed: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # Build 3-level Gaussian/average image pyramid
        m3, f3 = moving, fixed
        m2 = F.avg_pool2d(m3, kernel_size=2, stride=2)
        f2 = F.avg_pool2d(f3, kernel_size=2, stride=2)
        m1 = F.avg_pool2d(m2, kernel_size=2, stride=2)
        f1 = F.avg_pool2d(f2, kernel_size=2, stride=2)

        # Level 1 (coarsest: H/4 x W/4)
        du1, feat1 = self.stage1(torch.cat([m1, f1], dim=1))
        u1 = self.vec_lv1(du1) if self.vec_lv1 is not None else du1
        w1 = self.stn_lv1(m1, u1)

        # Level 2 (middle: H/2 x W/2)
        u1_up = resize_disp_2d(u1, self.size_lv2)
        m2_w = self.stn_lv2(m2, u1_up).to(dtype=m2.dtype)
        u1_norm = self._normalize_disp_for_input(u1_up).to(dtype=m2.dtype)
        du2, feat2 = self.stage2(torch.cat([m2_w, f2, u1_norm], dim=1), prev_feat=feat1)
        du2 = self.vec_lv2(du2) if self.vec_lv2 is not None else du2
        u2 = compose_pixel_flow_2d(u1_up, du2)
        w2 = self.stn_lv2(m2, u2)

        # Level 3 (finest: H x W)
        u2_up = resize_disp_2d(u2, self.size_lv3)
        m3_w = self.stn_lv3(m3, u2_up).to(dtype=m3.dtype)
        u2_norm = self._normalize_disp_for_input(u2_up).to(dtype=m3.dtype)
        du3, _ = self.stage3(torch.cat([m3_w, f3, u2_norm], dim=1), prev_feat=feat2)
        du3 = self.vec_lv3(du3) if self.vec_lv3 is not None else du3
        u3 = compose_pixel_flow_2d(u2_up, du3)

        warped = self.stn_lv3(m3, u3)
        aux = {
            "disp_lv1": u1,
            "disp_lv2": u2,
            "disp_lv3": u3,
            "warped_lv1": w1,
            "warped_lv2": w2,
            "fixed_lv1": f1.float(),
            "fixed_lv2": f2.float(),
        }
        return warped, u3, aux

    def forward(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(x, (tuple, list)):
            moving, fixed = x
        else:
            moving, fixed = x[:, 0:1, :, :], x[:, 1:2, :, :]
        warped, disp_px, _ = self.forward_with_aux(moving, fixed)
        return warped, disp_px


def compute_lapirn_pyramid_sim_loss(
    out,
    fixed: torch.Tensor,
    fixed_seg: Optional[torch.Tensor],
    criterion_img: nn.Module,
    roi_mode: str = "sector",
    roi_sim_alpha: float = 0.8,
    roi_dilate_kernel: int = 31,
    level_weights: Sequence[float] = (0.25, 0.5, 1.0),
    normalize_weights: bool = True,
) -> torch.Tensor:
    """Authentic 3-level Laplacian pyramid deep-supervision similarity loss for LapIRN2D.

    Evaluates `compute_roi_blended_sim_loss` at 1/4, 1/2, and 1/1 resolutions so coarse
    pyramid stages receive direct large-capture-radius gradients (Mok & Chung, MICCAI 2020).
    When `roi_mode` is `"sector"` or `"none"`, `fixed_seg` is NEVER accessed (bitwise zero
    GT-mask leakage for Pure Unsupervised Track A).
    """
    aux = getattr(out, "aux", None) or {}
    warped_full = out.warped

    if len(level_weights) != 3:
        raise ValueError(f"Expected 3 level_weights (lv1, lv2, lv3), got {level_weights}")
    w1, w2, w3 = [float(w) for w in level_weights]
    w_sum = (w1 + w2 + w3) if normalize_weights else 1.0
    if w_sum <= 0.0:
        raise ValueError("Sum of level_weights must be positive.")

    mask_free = str(roi_mode).lower() in ("sector", "none")

    def _seg_for_scale(target_img: torch.Tensor, down_factor: int) -> Tuple[torch.Tensor, int]:
        if mask_free or fixed_seg is None:
            return torch.zeros(
                (target_img.shape[0], 1, target_img.shape[2], target_img.shape[3]),
                device=target_img.device,
                dtype=torch.long,
            ), 1
        seg = fixed_seg.unsqueeze(1) if fixed_seg.dim() == 3 else fixed_seg
        if seg.shape[-2:] != target_img.shape[-2:]:
            seg = F.interpolate(seg.float(), size=target_img.shape[-2:], mode="nearest").long()
        k_scaled = max(3, int(round(roi_dilate_kernel / float(down_factor))) | 1)
        return seg, k_scaled

    seg3, k3 = _seg_for_scale(fixed, 1)
    loss3 = compute_roi_blended_sim_loss(
        warped_full, fixed, seg3, criterion_img,
        roi_mode=roi_mode, roi_sim_alpha=roi_sim_alpha, roi_dilate_kernel=k3,
    )

    if "warped_lv1" not in aux or "warped_lv2" not in aux:
        return loss3

    f2 = aux.get("fixed_lv2", F.avg_pool2d(fixed.float(), kernel_size=2, stride=2))
    f1 = aux.get("fixed_lv1", F.avg_pool2d(f2, kernel_size=2, stride=2))
    seg2, k2 = _seg_for_scale(f2, 2)
    seg1, k1 = _seg_for_scale(f1, 4)

    loss2 = compute_roi_blended_sim_loss(
        aux["warped_lv2"], f2, seg2, criterion_img,
        roi_mode=roi_mode, roi_sim_alpha=roi_sim_alpha, roi_dilate_kernel=k2,
    )
    loss1 = compute_roi_blended_sim_loss(
        aux["warped_lv1"], f1, seg1, criterion_img,
        roi_mode=roi_mode, roi_sim_alpha=roi_sim_alpha, roi_dilate_kernel=k1,
    )
    return (w1 * loss1 + w2 * loss2 + w3 * loss3) / w_sum
