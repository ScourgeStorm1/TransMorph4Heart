"""SpeckleCycleDiff v3: Siamese Multi-Scale Correlation-SVF Pyramid with
Physics-Guided Dual-Band Speckle Gating for 2D Echocardiography Registration.

Key Innovations (every component individually toggleable for controlled ablation):
1. `SiameseSwinEncoder`: Shared hybrid Conv+Swin Transformer Siamese encoder extracting
   gain-resilient multi-scale feature pyramids F^(0..3) at 1/1, 1/2, 1/4, 1/8 resolutions
   (with FPN top-down global Swin context injected into 1/8 and 1/4 scales).
   - Enables exact shared encoding for bidirectional pairs (A->B, B->A) and cardiac-cycle
     triplets (A->B, B->C, A->C), cutting encoder compute in half with bitwise equivalence.
2. `LocalCorrelation2d`: Explicit FP32 L2-normalized 2D local correlation cost volume +
   differentiable soft-argmax displacement hint at 1/8 (r=4, +/-32px), 1/4 (r=3, +/-12px),
   and 1/2 (r=2, +/-4px) scales. L2 normalization grants intrinsic invariance to ultrasound
   brightness gain shifts and acoustic shadow attenuation.
3. 4-Level Coarse-to-Fine Diffeomorphic Composition (`1/8 -> 1/4 -> 1/2 -> 1/1`):
       phi_3 = exp(+v_3)                                          [1/8: 32x32, +/-32px]
       phi_2 = phi_3 o exp(+v_2)                                  [1/4: 64x64, +/-12px]
       phi_1 = phi_2 o exp(+v_1)                                  [1/2: 128x128, +/-4px]
       phi_0 = phi_1 o exp(+alpha(x) * smooth(v_0))               [1/1: 256x256, speckle-gated]
   with exact analytical 4-level Lie-group inverse in a single forward pass:
       phi_inv = exp(-alpha*v_0) o exp(-v_1) o exp(-v_2) o exp(-v_3).
4. `DualBandSpeckleGate`: Physics-guided Spatial Speckle-Confidence Gate alpha(x) in (0, 1)
   conditioned on differentiable Rayleigh CV + 2D structure-tensor coherence C(x) + aligned
   residual cues, modulating a smooth band-limited fine boundary velocity (blocking 1-2px
   speckle jitter while preserving crisp endocardial/epicardial borders).
"""

import copy
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal

from models.TransMorph import (
    CONFIGS as TM_CONFIGS,
    GaussianSmoothing2d,
    SwinTransformer,
)
from tm2d.coords import SpatialTransformer2d, warp_with_pixel_flow
from tm2d.registry import RegistrationAdapter, RegistrationOutput


# =========================================================
# Exact FP32 Flow Composition, Upsampling & SVF Integration
# =========================================================
def compose_flows(
    disp_ab: torch.Tensor,
    disp_bc: torch.Tensor,
    padding_mode: str = "border",
) -> torch.Tensor:
    """
    Exact FP32 pull-warp displacement composition for A -> B -> C:
        W(W(I_A, u_AB), u_BC) == W(I_A, compose_flows(u_AB, u_BC)),
        compose_flows(u_AB, u_BC) = u_BC + warp_with_pixel_flow(u_AB, u_BC).
    """
    with torch.amp.autocast(device_type=disp_ab.device.type, enabled=False):
        u_ab = disp_ab.float()
        u_bc = disp_bc.float()
        warped_ab = warp_with_pixel_flow(u_ab, u_bc, mode="bilinear", padding_mode=padding_mode)
        return u_bc + warped_ab


def upsample_pixel_flow(flow: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """
    Upsample pixel-unit displacement `[B, 2, Hc, Wc]` -> `[B, 2, Hf, Wf]` preserving
    exact `align_corners=True` normalized coordinate geometry:
        dH_f = dH_c * (Hf - 1) / (Hc - 1),   dW_f = dW_c * (Wf - 1) / (Wc - 1).
    """
    with torch.amp.autocast(device_type=flow.device.type, enabled=False):
        f = flow.float()
        Hc, Wc = f.shape[2], f.shape[3]
        Hf, Wf = int(size[0]), int(size[1])
        if (Hc, Wc) == (Hf, Wf):
            return f
        up = F.interpolate(f, size=(Hf, Wf), mode="bilinear", align_corners=True)
        scale_h = float(max(Hf - 1, 1)) / float(max(Hc - 1, 1))
        scale_w = float(max(Wf - 1, 1)) / float(max(Wc - 1, 1))
        return torch.stack([up[:, 0] * scale_h, up[:, 1] * scale_w], dim=1)


class VecInt2d(nn.Module):
    """FP32 2D Stationary Velocity Field (SVF) scaling-and-squaring integrator."""

    def __init__(self, nsteps: int = 7, padding_mode: str = "border"):
        super().__init__()
        if nsteps < 0:
            raise ValueError(f"nsteps must be >= 0, got {nsteps}")
        self.nsteps = int(nsteps)
        self.padding_mode = str(padding_mode)
        self.scale = 1.0 / float(2 ** self.nsteps)
        self._grid_cache: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}

    def _get_base_grid(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, device)
        grid = self._grid_cache.get(key)
        if grid is None:
            gh, gw = torch.meshgrid(
                torch.arange(h, device=device, dtype=torch.float32),
                torch.arange(w, device=device, dtype=torch.float32),
                indexing="ij",
            )
            grid = torch.stack([gh, gw], dim=0).unsqueeze(0)
            if len(self._grid_cache) > 32:
                self._grid_cache.clear()
            self._grid_cache[key] = grid
        return grid

    def _warp_self(self, flow: torch.Tensor, base_grid: torch.Tensor) -> torch.Tensor:
        _, _, H, W = flow.shape
        new_locs = base_grid + flow
        norm_h = 2.0 * (new_locs[:, 0] / max(H - 1, 1) - 0.5)
        norm_w = 2.0 * (new_locs[:, 1] / max(W - 1, 1) - 0.5)
        sample_grid = torch.stack([norm_w, norm_h], dim=-1)
        return F.grid_sample(
            flow,
            sample_grid,
            mode="bilinear",
            padding_mode=self.padding_mode,
            align_corners=True,
        )

    def forward(self, vec: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=vec.device.type, enabled=False):
            if self.nsteps == 0:
                return vec.float()
            flow = vec.float() * self.scale
            _, _, H, W = flow.shape
            base_grid = self._get_base_grid(H, W, flow.device)
            for _ in range(self.nsteps):
                flow = flow + self._warp_self(flow, base_grid)
            return flow


# =========================================================
# L2-Normalized 2D Local Correlation Cost Volume
# =========================================================
class LocalCorrelation2d(nn.Module):
    """
    Memory-efficient, gain-invariant L2-normalized 2D local correlation cost volume
    with differentiable soft-argmax expected displacement hint (FP32).

    Convention (matching pull-warp `I_warped(h, w) = I_moving(h + dH, w + dW)`):
        corr[dh, dw](h, w) = < F_f_hat(h, w), F_m_hat(h + dh, w + dw) >
    so a correlation peak at offset (dh, dw) directly corresponds to residual
    displacement (dH, dW) = (dh, dw) in native grid pixels!
    """

    def __init__(self, radius: int = 3, init_temp: float = 10.0):
        super().__init__()
        self.radius = int(radius)
        self.out_channels = (2 * self.radius + 1) ** 2
        self.log_temp = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(init_temp))), dtype=torch.float32))

        offs = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
        oh, ow = torch.meshgrid(offs, offs, indexing="ij")
        self.register_buffer("offset_h", oh.reshape(1, self.out_channels, 1, 1))
        self.register_buffer("offset_w", ow.reshape(1, self.out_channels, 1, 1))

    def forward(
        self, feat_fixed: torch.Tensor, feat_moving_warped: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=feat_fixed.device.type, enabled=False):
            ff = F.normalize(feat_fixed.float(), p=2, dim=1, eps=1e-6)
            fm = F.normalize(feat_moving_warped.float(), p=2, dim=1, eps=1e-6)
            r = self.radius
            _, _, H, W = ff.shape
            fm_pad = F.pad(fm, (r, r, r, r), mode="constant", value=0.0)

            vols = []
            for dh in range(-r, r + 1):
                hs = r + dh
                for dw in range(-r, r + 1):
                    ws = r + dw
                    vols.append((ff * fm_pad[:, :, hs : hs + H, ws : ws + W]).sum(dim=1, keepdim=True))
            corr = torch.cat(vols, dim=1)  # [B, (2r+1)^2, H, W] in [-1, 1]

            temp = self.log_temp.exp().clamp(1.0, 50.0)
            prob = F.softmax(corr * temp, dim=1)
            oh = self.offset_h.to(device=corr.device, dtype=torch.float32)
            ow = self.offset_w.to(device=corr.device, dtype=torch.float32)
            hint_h = (prob * oh).sum(dim=1, keepdim=True)
            hint_w = (prob * ow).sum(dim=1, keepdim=True)
            hint = torch.cat([hint_h, hint_w], dim=1)  # [B, 2, H, W]
            return corr, hint


# =========================================================
# Physics-Inspired Ultrasound Speckle & Coherence Descriptor
# =========================================================
def _make_gaussian_kernel_2d(ksize: int, sigma: float) -> torch.Tensor:
    ksize = int(ksize)
    coords = torch.arange(ksize, dtype=torch.float32) - (ksize // 2)
    g1d = torch.exp(-(coords ** 2) / (2.0 * float(sigma) ** 2))
    g1d = g1d / g1d.sum()
    return (g1d[:, None] * g1d[None, :]).unsqueeze(0).unsqueeze(0)


class UltrasoundSpeckleDescriptor(nn.Module):
    """
    Differentiable, zero-annotation local ultrasound physics descriptor (FP32).

    For each image I in {moving_or_warped, fixed}, extracts 3 bounded maps in [0, 1]:
      1. Local Rayleigh speckle dispersion (Coefficient of Variation CV)
      2. 2D Structure-Tensor directional coherence C(x) in [0, 1]
      3. Coherent anatomical boundary strength E_coh(x) in [0, 1]
    """

    def __init__(
        self,
        cv_ksize: int = 7,
        cv_sigma: float = 1.75,
        pre_ksize: int = 3,
        pre_sigma: float = 0.8,
        tensor_ksize: int = 9,
        tensor_sigma: float = 2.0,
        coh_eps: float = 1e-4,
    ):
        super().__init__()
        self.cv_pad = cv_ksize // 2
        self.pre_pad = pre_ksize // 2
        self.tensor_pad = tensor_ksize // 2
        self.coh_eps = float(coh_eps)

        self.register_buffer("cv_kernel", _make_gaussian_kernel_2d(cv_ksize, cv_sigma))
        self.register_buffer("pre_kernel", _make_gaussian_kernel_2d(pre_ksize, pre_sigma))
        self.register_buffer("tensor_kernel", _make_gaussian_kernel_2d(tensor_ksize, tensor_sigma))

        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 8.0
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 8.0
        self.register_buffer("sobel_y", sobel_y)
        self.register_buffer("sobel_x", sobel_x)

    def _conv_rep(self, x: torch.Tensor, kernel: torch.Tensor, pad: int) -> torch.Tensor:
        if pad > 0:
            x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
        return F.conv2d(x, kernel)

    def _extract_single(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = img.float()
        cv_k = self.cv_kernel.to(device=x.device, dtype=torch.float32)
        pre_k = self.pre_kernel.to(device=x.device, dtype=torch.float32)
        st_k = self.tensor_kernel.to(device=x.device, dtype=torch.float32)
        sy = self.sobel_y.to(device=x.device, dtype=torch.float32)
        sx = self.sobel_x.to(device=x.device, dtype=torch.float32)

        mu = self._conv_rep(x, cv_k, self.cv_pad)
        ex2 = self._conv_rep(x * x, cv_k, self.cv_pad)
        var = (ex2 - mu * mu).clamp_min(0.0)
        std = torch.sqrt(var + 1e-8)
        sector_soft = torch.clamp(mu * 20.0, 0.0, 1.0)
        cv = torch.tanh((std / (mu + 0.05)) * sector_soft)

        x_smooth = self._conv_rep(x, pre_k, self.pre_pad)
        gy = self._conv_rep(x_smooth, sy, 1)
        gx = self._conv_rep(x_smooth, sx, 1)

        jyy = self._conv_rep(gy * gy, st_k, self.tensor_pad)
        jxx = self._conv_rep(gx * gx, st_k, self.tensor_pad)
        jxy = self._conv_rep(gy * gx, st_k, self.tensor_pad)

        trace = jxx + jyy
        diff = jxx - jyy
        aniso_sq = diff * diff + 4.0 * jxy * jxy
        coh = (aniso_sq / ((trace + self.coh_eps) ** 2)).clamp(0.0, 1.0)
        coh_edge = torch.tanh(15.0 * torch.sqrt(trace + 1e-8)) * coh
        return cv, coh, coh_edge

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=moving.device.type, enabled=False):
            cv_m, coh_m, edge_m = self._extract_single(moving)
            cv_f, coh_f, edge_f = self._extract_single(fixed)
            desc = torch.cat([cv_m, cv_f, coh_m, coh_f, edge_m, edge_f], dim=1)
            return {
                "desc": desc,
                "cv_mean": 0.5 * (cv_m + cv_f),
                "coh_mean": 0.5 * (coh_m + coh_f),
                "edge_mean": 0.5 * (edge_m + edge_f),
            }


# =========================================================
# Lightweight Conv / Residual Blocks & Siamese Swin Encoder
# =========================================================
def _init_near_zero_conv(conv: nn.Conv2d, std: float = 1e-5):
    conv.weight = nn.Parameter(Normal(0.0, std).sample(conv.weight.shape))
    if conv.bias is not None:
        conv.bias = nn.Parameter(torch.zeros_like(conv.bias))


class _ConvINAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, dilation: int = 1):
        pad = (k // 2) * dilation
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=pad, dilation=dilation, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )


class _ResDecoderBlock(nn.Module):
    """Compact multi-receptive-field residual conv decoder for each pyramid correlation level."""

    def __init__(self, in_ch: int, hidden_ch: int, use_dilation: bool = True):
        super().__init__()
        self.proj = _ConvINAct(in_ch, hidden_ch, k=3, dilation=1)
        self.conv1 = _ConvINAct(hidden_ch, hidden_ch, k=3, dilation=1)
        self.conv2 = _ConvINAct(hidden_ch, hidden_ch, k=3, dilation=(2 if use_dilation else 1))
        self.head = nn.Conv2d(hidden_ch, 2, kernel_size=3, padding=1)
        _init_near_zero_conv(self.head, std=1e-4)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.proj(x)
        h = h + self.conv2(self.conv1(h))
        vel = self.head(h)
        return vel, h


class SiameseSwinEncoder(nn.Module):
    """
    Shared Siamese Hybrid Conv + Swin Transformer Multi-Scale Feature Encoder.
    Uses ONLY InstanceNorm2d / LayerNorm (zero BatchNorm) so encoding an image A
    individually is strictly identical in pair and triplet passes.

    Outputs multi-scale feature pyramid `(F_0, F_1, F_2, F_3)`:
      - F_0: [B, c0, H,   W  ]  (1/1)
      - F_1: [B, c1, H/2, W/2]  (1/2)
      - F_2: [B, c2, H/4, W/4]  (1/4, Swin + FPN global context)
      - F_3: [B, c3, H/8, W/8]  (1/8, Swin + FPN whole-heart context)
    """

    def __init__(self, cfg, c0: int = 16, c1: int = 32, c2: int = 64, c3: int = 96):
        super().__init__()
        embed_dim = int(cfg.embed_dim)
        self.dims = (c0, c1, c2, c3)

        # Shared Swin Transformer backbone on single-channel ultrasound frame
        self.transformer = SwinTransformer(
            patch_size=cfg.patch_size,
            in_chans=1,
            embed_dim=embed_dim,
            depths=cfg.depths,
            num_heads=cfg.num_heads,
            window_size=cfg.window_size,
            mlp_ratio=cfg.mlp_ratio,
            qkv_bias=cfg.qkv_bias,
            drop_rate=cfg.drop_rate,
            drop_path_rate=cfg.drop_path_rate,
            ape=cfg.ape,
            spe=cfg.spe,
            rpe=cfg.rpe,
            patch_norm=cfg.patch_norm,
            use_checkpoint=cfg.use_checkpoint,
            out_indices=cfg.out_indices,
            pat_merg_rf=cfg.pat_merg_rf,
        )

        # Lightweight FPN top-down fusion injecting global 1/32 & 1/16 context into 1/8 & 1/4
        self.lat_s3 = nn.Conv2d(embed_dim * 8, c3, kernel_size=1, bias=False)
        self.lat_s2 = nn.Conv2d(embed_dim * 4, c3, kernel_size=1, bias=False)
        self.lat_s1 = nn.Conv2d(embed_dim * 2, c3, kernel_size=1, bias=False)
        self.lat_s0 = nn.Conv2d(embed_dim, c2, kernel_size=1, bias=False)

        self.fpn_p2 = _ConvINAct(c3, c3, k=3)
        self.fpn_l3 = _ConvINAct(c3, c3, k=3)
        self.fpn_l2 = _ConvINAct(c2 + c3, c2, k=3)

        # Lightweight Conv stems for 1/1 and 1/2 (fused top-down from Swin FPN)
        self.stem0 = nn.Sequential(_ConvINAct(1, c0, k=3), _ConvINAct(c0, c0, k=3))
        self.stem1 = nn.Sequential(_ConvINAct(c0, c1, k=3), _ConvINAct(c1, c1, k=3))
        self.fpn_l1 = _ConvINAct(c1 + c2, c1, k=3)
        self.fpn_l0 = _ConvINAct(c0 + c1, c0, k=3)

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        H, W = img.shape[2], img.shape[3]
        s0, s1, s2, s3 = self.transformer(img)  # 1/4, 1/8, 1/16, 1/32

        # Top-down global Swin FPN
        p3 = self.lat_s3(s3)
        p2 = self.fpn_p2(self.lat_s2(s2) + F.interpolate(p3, size=s2.shape[2:], mode="bilinear", align_corners=False))
        f3 = self.fpn_l3(self.lat_s1(s1) + F.interpolate(p2, size=s1.shape[2:], mode="bilinear", align_corners=False))
        f2 = self.fpn_l2(torch.cat([self.lat_s0(s0), F.interpolate(f3, size=s0.shape[2:], mode="bilinear", align_corners=False)], dim=1))

        # High-res Conv stems enriched with top-down Swin semantics
        c0_feat = self.stem0(img)
        c1_raw = self.stem1(F.avg_pool2d(c0_feat, kernel_size=2, stride=2))
        f1 = self.fpn_l1(torch.cat([c1_raw, F.interpolate(f2, size=c1_raw.shape[2:], mode="bilinear", align_corners=False)], dim=1))
        f0 = self.fpn_l0(torch.cat([c0_feat, F.interpolate(f1, size=(H, W), mode="bilinear", align_corners=False)], dim=1))
        return f0, f1, f2, f3


# =========================================================
# Dual-Band Frequency-Gated Speckle-Aware Velocity Head
# =========================================================
class DualBandSpeckleGate(nn.Module):
    """
    Physics-guided Spatial Speckle-Confidence Gate alpha(x) in (0, 1) modulating
    a band-limited smooth fine boundary velocity residual v_high(x):

        v_high(x) = max_fine * tanh( Smooth_{sigma_f}( Head_high(F_fine) ) / max_fine )
        alpha(x)  = sigmoid( GateNet(F_fine, Up(F_{1/2}), cues, D_speckle)
                             + w_coh * E_coh(x) - w_cv * CV(x) )
        v_fine(x) = alpha(x) * v_high(x)

    Note: Using mild Gaussian smoothing `fine_smooth_sigma` (instead of raw high-pass
    subtraction `I - G_2`) prevents 1-2px speckle-frequency contour oscillation while
    preserving crisp 3-5px endocardial/epicardial boundary alignment!
    """

    def __init__(
        self,
        half_channels: int,
        full_channels: int,
        low_band_sigma: float = 1.5,
        fine_smooth_sigma: float = 1.25,
        high_pass_sigma: float = 0.0,
        orthogonal_high_band: bool = False,
        max_fine_disp: float = 3.0,
        use_speckle_descriptor: bool = True,
        constant_gate_alpha: Optional[float] = None,
        gate_hidden: int = 16,
        extra_fine_channels: int = 0,
    ):
        super().__init__()
        self.orthogonal_high_band = bool(orthogonal_high_band)
        self.use_speckle_descriptor = bool(use_speckle_descriptor)
        self.constant_gate_alpha = float(constant_gate_alpha) if constant_gate_alpha is not None else None
        self.extra_fine_channels = int(extra_fine_channels)
        self.max_fine_disp = float(max_fine_disp)

        # Single-scale low-frequency head (used when use_multiscale_pyramid=False)
        self.head_low = nn.Conv2d(half_channels, 2, kernel_size=3, padding=1)
        _init_near_zero_conv(self.head_low, std=1e-5)
        self.low_smoother = GaussianSmoothing2d(sigma=low_band_sigma) if low_band_sigma > 0 else None

        # Fine boundary refinement feature fusion & velocity head
        fine_in_ch = full_channels + self.extra_fine_channels
        if self.extra_fine_channels > 0:
            self.fine_fuse = nn.Sequential(
                _ConvINAct(fine_in_ch, full_channels, k=3),
                _ConvINAct(full_channels, full_channels, k=3),
            )
        else:
            self.fine_fuse = None

        self.head_high = nn.Conv2d(full_channels, 2, kernel_size=3, padding=1)
        _init_near_zero_conv(self.head_high, std=1e-5)
        self.fine_smoother = GaussianSmoothing2d(sigma=fine_smooth_sigma) if fine_smooth_sigma > 0 else None
        self.high_lpf = (
            GaussianSmoothing2d(sigma=high_pass_sigma)
            if (self.orthogonal_high_band and high_pass_sigma > 0)
            else None
        )

        # Physics descriptor & spatial speckle-confidence gate
        self.descriptor = UltrasoundSpeckleDescriptor()
        gate_in_ch = full_channels + half_channels + (6 if self.use_speckle_descriptor else 0) + self.extra_fine_channels
        self.gate_net = nn.Sequential(
            _ConvINAct(gate_in_ch, gate_hidden, k=3),
            nn.Conv2d(gate_hidden, 1, kernel_size=3, padding=1, bias=True),
        )
        nn.init.normal_(self.gate_net[-1].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.gate_net[-1].bias, -0.5)

        if self.use_speckle_descriptor:
            self.prior_w_coh = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
            self.prior_w_cv = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
        else:
            self.register_parameter("prior_w_coh", None)
            self.register_parameter("prior_w_cv", None)

    def forward_fine_residual(
        self,
        feat_half: torch.Tensor,
        feat_full: torch.Tensor,
        warped_coarse: torch.Tensor,
        fixed: torch.Tensor,
        extra_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        H, W = fixed.shape[2], fixed.shape[3]
        sp = self.descriptor(warped_coarse, fixed)
        feat_half_up = F.interpolate(feat_half, size=(H, W), mode="bilinear", align_corners=True)

        if self.extra_fine_channels > 0:
            cues_list = [
                warped_coarse.to(feat_full.dtype),
                fixed.to(feat_full.dtype),
                (warped_coarse - fixed).to(feat_full.dtype),
            ]
            if extra_feats is not None:
                cues_list.append(extra_feats.to(feat_full.dtype))
            res_cues = torch.cat(cues_list, dim=1)
            f_fine = self.fine_fuse(torch.cat([feat_full, res_cues], dim=1))
            gate_parts = [f_fine, feat_half_up, res_cues]
        else:
            f_fine = feat_full
            gate_parts = [f_fine, feat_half_up]

        if self.use_speckle_descriptor:
            gate_parts.append(sp["desc"].to(dtype=feat_full.dtype))

        gate_logits_net = self.gate_net(torch.cat(gate_parts, dim=1))
        v_high_raw = self.head_high(f_fine)

        with torch.amp.autocast(device_type=fixed.device.type, enabled=False):
            v_high_f = v_high_raw.float()
            if self.fine_smoother is not None:
                v_high_f = self.fine_smoother(v_high_f)
            if self.high_lpf is not None:
                v_high_f = v_high_f - self.high_lpf(v_high_f)
            if self.max_fine_disp > 0:
                v_high = self.max_fine_disp * torch.tanh(v_high_f / self.max_fine_disp)
            else:
                v_high = v_high_f

            if self.constant_gate_alpha is not None:
                gate_map = torch.full(
                    (fixed.size(0), 1, H, W),
                    self.constant_gate_alpha,
                    device=fixed.device,
                    dtype=torch.float32,
                )
            else:
                gate_logits = gate_logits_net.float()
                if self.use_speckle_descriptor:
                    gate_logits = gate_logits + self.prior_w_coh * sp["edge_mean"] - self.prior_w_cv * sp["cv_mean"]
                gate_map = torch.sigmoid(gate_logits)

            v_fine = gate_map * v_high

        return {
            "v_fine": v_fine,
            "v_high": v_high,
            "gate_map": gate_map,
            "speckle_coh": sp["coh_mean"],
            "speckle_cv": sp["cv_mean"],
            "speckle_edge": sp["edge_mean"],
        }

    def forward(
        self,
        feat_half: torch.Tensor,
        feat_full: torch.Tensor,
        moving: torch.Tensor,
        fixed: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Single-scale dual-band velocity prediction `vel = v_low + alpha * v_high`."""
        H, W = moving.shape[2], moving.shape[3]
        fine = self.forward_fine_residual(feat_half, feat_full, moving, fixed)
        v_low_half_raw = self.head_low(feat_half)

        with torch.amp.autocast(device_type=moving.device.type, enabled=False):
            v_low_half = v_low_half_raw.float()
            if self.low_smoother is not None:
                v_low_half = self.low_smoother(v_low_half)
            v_low = F.interpolate(v_low_half, size=(H, W), mode="bilinear", align_corners=True)
            vel = v_low + fine["v_fine"]

        return {
            "vel": vel,
            "v_low": v_low,
            "v_high": fine["v_high"],
            "gate_map": fine["gate_map"],
            "speckle_coh": fine["speckle_coh"],
            "speckle_cv": fine["speckle_cv"],
            "speckle_edge": fine["speckle_edge"],
        }


# =========================================================
# Full SpeckleCycleDiff v3 Registration Network
# =========================================================
class SpeckleCycleDiff(nn.Module):
    """
    Siamese Multi-Scale Correlation-SVF Pyramid + Physics-Guided DualBandSpeckleGate.

    Every component is cleanly toggleable for Table 3 controlled ablations:
      - `use_corr_volume`        : Explicit L2-normalized 2D local correlation volume + soft hint
      - `use_multiscale_pyramid` : 4-level coarse-to-fine pyramid (1/8->1/4->1/2->1/1) vs single-scale
      - `use_dual_band_gate`     : Physics-guided DualBandSpeckleGate at Level 0 vs ungated
      - `use_speckle_descriptor` : Ultrasound Rayleigh CV + structure-tensor coherence prior
      - `constant_gate_alpha`    : Fix alpha(x) to constant (e.g. 0.5) for gate ablation
      - `use_diffeomorphic_svf`  : FP32 scaling-and-squaring SVF at every level + exact
                                   analytical 4-level group inverse
      - `fixed_smooth_sigma`     : Uniform Gaussian flow smoothing (for ablation)
      - `half_res_only`          : Skip Level-0 refinement (when dual-band disabled)
    """

    def __init__(
        self,
        img_size: Tuple[int, int] = (256, 256),
        backbone_key: str = "TransMorph-Small",
        use_corr_volume: bool = True,
        use_multiscale_pyramid: bool = True,
        use_dual_band_gate: bool = True,
        use_speckle_descriptor: bool = True,
        constant_gate_alpha: Optional[float] = None,
        use_diffeomorphic_svf: bool = True,
        svf_steps: int = 7,
        low_band_sigma: float = 1.0,
        fine_smooth_sigma: float = 1.25,
        high_pass_sigma: float = 0.0,
        orthogonal_high_band: bool = False,
        max_fine_disp: float = 3.0,
        fixed_smooth_sigma: float = 0.0,
        post_smooth_disp: bool = True,
        compute_fallback_descriptor: bool = False,
        half_res_only: bool = False,
        use_conv_skip: bool = True,
        use_trans_skip: bool = True,
        drop_path_rate: Optional[float] = None,
    ):
        super().__init__()
        if backbone_key not in TM_CONFIGS:
            raise KeyError(f"Unknown backbone_key={backbone_key}. Available: {list(TM_CONFIGS.keys())}")

        cfg = copy.deepcopy(TM_CONFIGS[backbone_key])
        cfg.img_size = tuple(img_size)
        cfg.if_convskip = bool(use_conv_skip)
        cfg.if_transskip = bool(use_trans_skip)
        if drop_path_rate is not None:
            cfg.drop_path_rate = float(drop_path_rate)

        self.config = cfg
        self.img_size = tuple(img_size)
        self.backbone_key = str(backbone_key)
        self.use_corr_volume = bool(use_corr_volume)
        self.use_multiscale_pyramid = bool(use_multiscale_pyramid)
        self.use_dual_band_gate = bool(use_dual_band_gate)
        self.use_speckle_descriptor = bool(use_speckle_descriptor)
        self.constant_gate_alpha = float(constant_gate_alpha) if constant_gate_alpha is not None else None
        self.use_diffeomorphic_svf = bool(use_diffeomorphic_svf)
        self.svf_steps = int(svf_steps)
        self.low_band_sigma = float(low_band_sigma)
        self.fine_smooth_sigma = float(fine_smooth_sigma)
        self.high_pass_sigma = float(high_pass_sigma)
        self.orthogonal_high_band = bool(orthogonal_high_band)
        self.max_fine_disp = float(max_fine_disp)
        self.fixed_smooth_sigma = float(fixed_smooth_sigma)
        self.post_smooth_disp = bool(post_smooth_disp)
        self.compute_fallback_descriptor = bool(compute_fallback_descriptor)
        self.half_res_only = bool(half_res_only)

        # Compact channel pyramid scaled cleanly for Small vs Tiny backbones
        if int(cfg.embed_dim) <= 16:
            c0, c1, c2, c3 = 8, 16, 24, 32
        else:
            c0, c1, c2, c3 = 16, 32, 64, 96
        self.pyr_dims = (c0, c1, c2, c3)

        self.encoder = SiameseSwinEncoder(cfg, c0=c0, c1=c1, c2=c2, c3=c3)

        # 4-Level Coarse-to-Fine Correlation-SVF Decoders (1/8, 1/4, 1/2)
        if self.use_multiscale_pyramid:
            if self.use_corr_volume:
                self.corr_l3 = LocalCorrelation2d(radius=4, init_temp=10.0)  # 81 ch, +/-32px at 256
                self.corr_l2 = LocalCorrelation2d(radius=3, init_temp=10.0)  # 49 ch, +/-12px at 256
                self.corr_l1 = LocalCorrelation2d(radius=2, init_temp=10.0)  # 25 ch, +/-4px at 256
                c3_corr = self.corr_l3.out_channels + 2
                c2_corr = self.corr_l2.out_channels + 2
                c1_corr = self.corr_l1.out_channels + 2
            else:
                self.corr_l3 = self.corr_l2 = self.corr_l1 = None
                c3_corr = c2_corr = c1_corr = 0

            # Level 3 (1/8): [corr?, hint?, Ff3, Fm3, m3, f3]
            self.dec_l3 = _ResDecoderBlock(c3_corr + 2 * c3 + 2, c3, use_dilation=False)
            self.smooth_l3 = GaussianSmoothing2d(sigma=max(0.7, self.low_band_sigma * 0.7)) if self.low_band_sigma > 0 else None

            # Level 2 (1/4): [corr?, hint?, Ff2, Fm2_w, m2_w, f2, diff2, norm_phi3]
            self.dec_l2 = _ResDecoderBlock(c2_corr + 2 * c2 + 5, c2, use_dilation=True)
            self.smooth_l2 = GaussianSmoothing2d(sigma=max(0.8, self.low_band_sigma * 0.85)) if self.low_band_sigma > 0 else None

            # Level 1 (1/2): [corr?, hint?, Ff1, Fm1_w, m1_w, f1, diff1, norm_phi2]
            self.dec_l1 = _ResDecoderBlock(c1_corr + 2 * c1 + 5, c1, use_dilation=True)
            self.smooth_l1 = GaussianSmoothing2d(sigma=self.low_band_sigma) if self.low_band_sigma > 0 else None
        else:
            self.corr_l3 = self.corr_l2 = self.corr_l1 = None
            self.dec_l3 = self.dec_l2 = self.dec_l1 = None
            self.smooth_l3 = self.smooth_l2 = self.smooth_l1 = None
            # Single-scale Siamese feature fusion blocks
            self.single_fuse_half = _ConvINAct(2 * c1, c1, k=3)
            self.single_fuse_full = _ConvINAct(2 * c0, c0, k=3)

        # Level-0 Fine Head (Physics-Guided DualBandSpeckleGate vs Ungated Ablation)
        # In pyramid mode, extra_fine_channels = 3 (m0_w, f0, m0_w - f0) + c0 (Fm0_w)
        extra_cues = (3 + c0) if self.use_multiscale_pyramid else 0
        if self.use_dual_band_gate:
            self.dual_band_head = DualBandSpeckleGate(
                half_channels=c1,
                full_channels=c0,
                low_band_sigma=max(self.low_band_sigma, 1.0),
                fine_smooth_sigma=self.fine_smooth_sigma,
                high_pass_sigma=self.high_pass_sigma,
                orthogonal_high_band=self.orthogonal_high_band,
                max_fine_disp=self.max_fine_disp,
                use_speckle_descriptor=self.use_speckle_descriptor,
                constant_gate_alpha=self.constant_gate_alpha,
                extra_fine_channels=extra_cues,
            )
            self.single_head = None
            self.single_refine_l0 = None
            self.fallback_descriptor = None
        else:
            self.dual_band_head = None
            if self.use_multiscale_pyramid and not self.half_res_only:
                self.single_refine_l0 = _ConvINAct(c0 + extra_cues, c0, k=3)
                self.single_head = nn.Conv2d(c0, 2, kernel_size=3, padding=1)
            else:
                self.single_refine_l0 = None
                in_ch = c1 if self.half_res_only else c0
                self.single_head = nn.Conv2d(in_ch, 2, kernel_size=3, padding=1)
            _init_near_zero_conv(self.single_head, std=1e-5)
            self.fallback_descriptor = UltrasoundSpeckleDescriptor()

        self.fixed_smoother = (
            GaussianSmoothing2d(sigma=self.fixed_smooth_sigma)
            if self.fixed_smooth_sigma > 0
            else None
        )
        self.vec_int = VecInt2d(nsteps=self.svf_steps, padding_mode="border") if self.use_diffeomorphic_svf else None

    @staticmethod
    def _norm_disp_input(disp: torch.Tensor) -> torch.Tensor:
        h, w = disp.shape[2], disp.shape[3]
        return torch.stack(
            [disp[:, 0] / max(float(h) * 0.5, 1.0), disp[:, 1] / max(float(w) * 0.5, 1.0)],
            dim=1,
        )

    @staticmethod
    def _build_img_pyramid(
        img: torch.Tensor, sizes: Tuple[Tuple[int, int], ...]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Anti-aliased 4-level image pyramid (1/1, 1/2, 1/4, 1/8) in FP32."""
        with torch.amp.autocast(device_type=img.device.type, enabled=False):
            i0 = img.float()
            i1 = F.avg_pool2d(i0, kernel_size=2, stride=2)
            if i1.shape[2:] != sizes[1]:
                i1 = F.interpolate(i1, size=sizes[1], mode="area")
            i2 = F.avg_pool2d(i1, kernel_size=2, stride=2)
            if i2.shape[2:] != sizes[2]:
                i2 = F.interpolate(i2, size=sizes[2], mode="area")
            i3 = F.avg_pool2d(i2, kernel_size=2, stride=2)
            if i3.shape[2:] != sizes[3]:
                i3 = F.interpolate(i3, size=sizes[3], mode="area")
            return i0, i1, i2, i3

    def encode_image(self, img: torch.Tensor) -> Dict[str, Any]:
        """
        Encode one ultrasound image ONCE via shared SiameseSwinEncoder.
        Reuse across bidirectional pairs (A->B, B->A) and triplets (A->B, B->C, A->C)!
        """
        feats = self.encoder(img)
        sizes = tuple(f.shape[2:] for f in feats)
        imgs = self._build_img_pyramid(img, sizes)
        return {"feats": feats, "imgs": imgs}

    def _integrate(self, vel: torch.Tensor) -> torch.Tensor:
        if self.use_diffeomorphic_svf and self.vec_int is not None:
            return self.vec_int(vel)
        return vel.float()

    def _decode_pyramid(
        self,
        enc_m: Dict[str, Any],
        enc_f: Dict[str, Any],
        return_inverse: bool,
        return_pyramid: bool,
    ) -> Dict[str, torch.Tensor]:
        fm0, fm1, fm2, fm3 = enc_m["feats"]
        ff0, ff1, ff2, ff3 = enc_f["feats"]
        m0, m1, m2, m3 = enc_m["imgs"]
        f0, f1, f2, f3 = enc_f["imgs"]
        dev_type = f0.device.type
        feat_dtype = ff3.dtype
        H0, W0 = m0.shape[2:]
        H1, W1 = m1.shape[2:]
        H2, W2 = m2.shape[2:]

        # ---- Level 3 (1/8 resolution: 32x32, search +/-32px at 256) ----
        l3_parts = []
        if self.use_corr_volume and self.corr_l3 is not None:
            corr3, hint3 = self.corr_l3(ff3, fm3)
            l3_parts.extend([corr3.to(feat_dtype), hint3.to(feat_dtype)])
        l3_parts.extend([ff3, fm3, m3.to(feat_dtype), f3.to(feat_dtype)])
        v3_raw, _ = self.dec_l3(torch.cat(l3_parts, dim=1))

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            v3 = v3_raw.float()
            if self.smooth_l3 is not None:
                v3 = self.smooth_l3(v3)
            # Soft physiological velocity bound (<= 35% of grid size, ~11px at 32 -> ~88px at 256)
            max_v3 = max(0.35 * float(v3.shape[2]), 4.0)
            v3 = max_v3 * torch.tanh(v3 / max_v3)
            phi_3 = self._integrate(v3)
            phi_3_inv = self._integrate(-v3) if return_inverse else None
            warped_l3 = warp_with_pixel_flow(m3, phi_3, mode="bilinear", padding_mode="border") if return_pyramid else None

            phi_3_up2 = upsample_pixel_flow(phi_3, (H2, W2))
            fm2_w = warp_with_pixel_flow(fm2, phi_3_up2, mode="bilinear", padding_mode="border")
            m2_w = warp_with_pixel_flow(m2, phi_3_up2, mode="bilinear", padding_mode="border")
            phi3_norm = self._norm_disp_input(phi_3_up2)

        # ---- Level 2 (1/4 resolution: 64x64, search +/-12px at 256) ----
        l2_parts = []
        if self.use_corr_volume and self.corr_l2 is not None:
            corr2, hint2 = self.corr_l2(ff2, fm2_w)
            l2_parts.extend([corr2.to(ff2.dtype), hint2.to(ff2.dtype)])
        l2_parts.extend([
            ff2, fm2_w.to(ff2.dtype),
            m2_w.to(ff2.dtype), f2.to(ff2.dtype), (m2_w - f2).to(ff2.dtype),
            phi3_norm.to(ff2.dtype),
        ])
        v2_raw, _ = self.dec_l2(torch.cat(l2_parts, dim=1))

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            v2 = v2_raw.float()
            if self.smooth_l2 is not None:
                v2 = self.smooth_l2(v2)
            max_v2 = max(0.25 * float(H2), 4.0)
            v2 = max_v2 * torch.tanh(v2 / max_v2)
            dphi_2 = self._integrate(v2)
            phi_2 = compose_flows(phi_3_up2, dphi_2)

            if return_inverse and phi_3_inv is not None:
                dphi_2_inv = self._integrate(-v2)
                phi_3_inv_up2 = upsample_pixel_flow(phi_3_inv, (H2, W2))
                phi_2_inv = compose_flows(dphi_2_inv, phi_3_inv_up2)
            else:
                phi_2_inv = None

            warped_l2 = warp_with_pixel_flow(m2, phi_2, mode="bilinear", padding_mode="border") if return_pyramid else None
            phi_2_up1 = upsample_pixel_flow(phi_2, (H1, W1))
            fm1_w = warp_with_pixel_flow(fm1, phi_2_up1, mode="bilinear", padding_mode="border")
            m1_w = warp_with_pixel_flow(m1, phi_2_up1, mode="bilinear", padding_mode="border")
            phi2_norm = self._norm_disp_input(phi_2_up1)

        # ---- Level 1 (1/2 resolution: 128x128, search +/-4px at 256) ----
        l1_parts = []
        if self.use_corr_volume and self.corr_l1 is not None:
            corr1, hint1 = self.corr_l1(ff1, fm1_w)
            l1_parts.extend([corr1.to(ff1.dtype), hint1.to(ff1.dtype)])
        l1_parts.extend([
            ff1, fm1_w.to(ff1.dtype),
            m1_w.to(ff1.dtype), f1.to(ff1.dtype), (m1_w - f1).to(ff1.dtype),
            phi2_norm.to(ff1.dtype),
        ])
        v1_raw, _ = self.dec_l1(torch.cat(l1_parts, dim=1))

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            v1 = v1_raw.float()
            if self.smooth_l1 is not None:
                v1 = self.smooth_l1(v1)
            max_v1 = max(0.15 * float(H1), 3.0)
            v1 = max_v1 * torch.tanh(v1 / max_v1)
            dphi_1 = self._integrate(v1)
            phi_1 = compose_flows(phi_2_up1, dphi_1)

            if return_inverse and phi_2_inv is not None:
                dphi_1_inv = self._integrate(-v1)
                phi_2_inv_up1 = upsample_pixel_flow(phi_2_inv, (H1, W1))
                phi_1_inv = compose_flows(dphi_1_inv, phi_2_inv_up1)
            else:
                phi_1_inv = None

            warped_l1 = warp_with_pixel_flow(m1, phi_1, mode="bilinear", padding_mode="border") if return_pyramid else None
            phi_1_up0 = upsample_pixel_flow(phi_1, (H0, W0))
            m0_w = warp_with_pixel_flow(m0, phi_1_up0, mode="bilinear", padding_mode="border")
            fm0_w = warp_with_pixel_flow(fm0, phi_1_up0, mode="bilinear", padding_mode="border")

        # ---- Level 0 (1/1 resolution: 256x256, Physics-Guided Speckle-Confidence Gate) ----
        if self.use_dual_band_gate:
            fine = self.dual_band_head.forward_fine_residual(
                feat_half=ff1,
                feat_full=ff0,
                warped_coarse=m0_w,
                fixed=f0,
                extra_feats=fm0_w,
            )
            v0_eff = fine["v_fine"]
            v_high = fine["v_high"]
            gate_map = fine["gate_map"]
            speckle_coh = fine["speckle_coh"]
            speckle_cv = fine["speckle_cv"]
        else:
            if self.half_res_only:
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    v0_eff = torch.zeros((f0.size(0), 2, H0, W0), device=f0.device, dtype=torch.float32)
                    v_high = v0_eff
            else:
                res0 = torch.cat(
                    [ff0, m0_w.to(ff0.dtype), f0.to(ff0.dtype), (m0_w - f0).to(ff0.dtype), fm0_w.to(ff0.dtype)],
                    dim=1,
                )
                v0_eff = self.single_head(self.single_refine_l0(res0)).float()
                v_high = v0_eff
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                gate_map = torch.ones((f0.size(0), 1, H0, W0), device=f0.device, dtype=torch.float32)
                if self.compute_fallback_descriptor and self.fallback_descriptor is not None:
                    sp = self.fallback_descriptor(m0_w, f0)
                    speckle_coh = sp["coh_mean"]
                    speckle_cv = sp["cv_mean"]
                else:
                    speckle_coh = None
                    speckle_cv = None

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            if self.fixed_smoother is not None:
                v0_eff = self.fixed_smoother(v0_eff)

            if self.half_res_only and not self.use_dual_band_gate:
                disp_px = phi_1_up0
                if self.fixed_smoother is not None and self.post_smooth_disp:
                    disp_px = self.fixed_smoother(disp_px)
                disp_inv_px = upsample_pixel_flow(phi_1_inv, (H0, W0)) if (return_inverse and phi_1_inv is not None) else None
            else:
                dphi_0 = self._integrate(v0_eff)
                disp_px = compose_flows(phi_1_up0, dphi_0)
                if self.fixed_smoother is not None and self.post_smooth_disp:
                    disp_px = self.fixed_smoother(disp_px)
                if return_inverse and phi_1_inv is not None:
                    dphi_0_inv = self._integrate(-v0_eff)
                    phi_1_inv_up0 = upsample_pixel_flow(phi_1_inv, (H0, W0))
                    disp_inv_px = compose_flows(dphi_0_inv, phi_1_inv_up0)
                else:
                    disp_inv_px = None

            warped = warp_with_pixel_flow(m0, disp_px, mode="bilinear", padding_mode="border")
            warped_inv = (
                warp_with_pixel_flow(f0, disp_inv_px, mode="bilinear", padding_mode="border")
                if (return_inverse and disp_inv_px is not None)
                else None
            )

        out: Dict[str, torch.Tensor] = {
            "warped": warped,
            "disp_px": disp_px,
            "vel": v0_eff,
            "v_low": phi_1_up0,
            "v_high": v_high,
            "v_l3": v3,
            "v_l2": v2,
            "v_l1": v1,
            "v_l0": v0_eff,
            "gate_map": gate_map,
            "speckle_coh": speckle_coh,
            "speckle_cv": speckle_cv,
            "warped_low": m0_w,
            "disp_low_px": phi_1_up0,
        }
        if disp_inv_px is not None:
            out["disp_inv_px"] = disp_inv_px
        if warped_inv is not None:
            out["warped_inv"] = warped_inv
        if return_pyramid:
            out["warped_l3"] = warped_l3
            out["fixed_l3"] = f3
            out["disp_l3"] = phi_3
            out["warped_l2"] = warped_l2
            out["fixed_l2"] = f2
            out["disp_l2"] = phi_2
            out["warped_l1"] = warped_l1
            out["fixed_l1"] = f1
            out["disp_l1"] = phi_1
        return out

    def _decode_single_scale(
        self,
        enc_m: Dict[str, Any],
        enc_f: Dict[str, Any],
        return_inverse: bool,
        return_coarse_warped: bool,
    ) -> Dict[str, torch.Tensor]:
        fm0, fm1, _, _ = enc_m["feats"]
        ff0, ff1, _, _ = enc_f["feats"]
        m0 = enc_m["imgs"][0]
        f0 = enc_f["imgs"][0]
        H, W = m0.shape[2:]

        feat_half = self.single_fuse_half(torch.cat([fm1, ff1], dim=1))
        feat_full = self.single_fuse_full(torch.cat([fm0, ff0], dim=1))

        if self.use_dual_band_gate:
            head_out = self.dual_band_head(feat_half, feat_full, m0, f0)
            vel = head_out["vel"]
            v_low = head_out["v_low"]
            v_high = head_out["v_high"]
            gate_map = head_out["gate_map"]
            speckle_coh = head_out["speckle_coh"]
            speckle_cv = head_out["speckle_cv"]
        else:
            raw_feat = feat_half if self.half_res_only else feat_full
            raw_vel = self.single_head(raw_feat)
            with torch.amp.autocast(device_type=m0.device.type, enabled=False):
                vel = raw_vel.float()
                if vel.shape[2:] != (H, W):
                    vel = upsample_pixel_flow(vel, (H, W))
                v_low = vel
                v_high = torch.zeros_like(vel)
                gate_map = torch.ones((m0.size(0), 1, H, W), device=m0.device, dtype=torch.float32)
                if self.compute_fallback_descriptor and self.fallback_descriptor is not None:
                    sp = self.fallback_descriptor(m0, f0)
                    speckle_coh = sp["coh_mean"]
                    speckle_cv = sp["cv_mean"]
                else:
                    speckle_coh = None
                    speckle_cv = None

        with torch.amp.autocast(device_type=m0.device.type, enabled=False):
            if self.fixed_smoother is not None:
                vel = self.fixed_smoother(vel)

            disp_px = self._integrate(vel)
            disp_inv_px = self._integrate(-vel) if return_inverse else None
            warped = warp_with_pixel_flow(m0, disp_px, mode="bilinear", padding_mode="border")
            warped_inv = (
                warp_with_pixel_flow(f0, disp_inv_px, mode="bilinear", padding_mode="border")
                if (return_inverse and disp_inv_px is not None)
                else None
            )

            disp_low_px = None
            warped_low = None
            if return_coarse_warped and self.use_dual_band_gate:
                disp_low_px = self._integrate(v_low)
                warped_low = warp_with_pixel_flow(m0, disp_low_px, mode="bilinear", padding_mode="border")

        out: Dict[str, torch.Tensor] = {
            "warped": warped,
            "disp_px": disp_px,
            "vel": vel,
            "v_low": v_low,
            "v_high": v_high,
            "gate_map": gate_map,
            "speckle_coh": speckle_coh,
            "speckle_cv": speckle_cv,
        }
        if disp_inv_px is not None:
            out["disp_inv_px"] = disp_inv_px
        if warped_inv is not None:
            out["warped_inv"] = warped_inv
        if disp_low_px is not None:
            out["disp_low_px"] = disp_low_px
            out["warped_low"] = warped_low
        return out

    def decode_pair(
        self,
        enc_m: Dict[str, Any],
        enc_f: Dict[str, Any],
        return_inverse: bool = True,
        return_coarse_warped: bool = False,
        return_pyramid: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Decode registration from pre-encoded Siamese image pyramids."""
        if self.use_multiscale_pyramid:
            return self._decode_pyramid(
                enc_m=enc_m,
                enc_f=enc_f,
                return_inverse=return_inverse,
                return_pyramid=(return_pyramid or return_coarse_warped),
            )
        return self._decode_single_scale(
            enc_m=enc_m,
            enc_f=enc_f,
            return_inverse=return_inverse,
            return_coarse_warped=return_coarse_warped,
        )

    def forward(
        self,
        moving: torch.Tensor,
        fixed: torch.Tensor,
        return_inverse: bool = True,
        return_coarse_warped: bool = False,
        return_pyramid: bool = False,
    ) -> Dict[str, torch.Tensor]:
        enc_m = self.encode_image(moving)
        enc_f = self.encode_image(fixed)
        return self.decode_pair(
            enc_m=enc_m,
            enc_f=enc_f,
            return_inverse=return_inverse,
            return_coarse_warped=return_coarse_warped,
            return_pyramid=return_pyramid,
        )


# =========================================================
# Unified Adapter Compatible with tm2d.engine & clinical_eval
# =========================================================
class ProposedRegistrationAdapter(RegistrationAdapter):
    """Wraps `SpeckleCycleDiff` behind `tm2d.registry.RegistrationAdapter`."""

    def __init__(
        self,
        model: SpeckleCycleDiff,
        reg_bilinear: SpatialTransformer2d,
        reg_nearest: SpatialTransformer2d,
        return_inverse: bool = False,
    ):
        super().__init__(
            model=model,
            config=model.config,
            backbone="basic",
            reg_bilinear=reg_bilinear,
            reg_nearest=reg_nearest,
        )
        self.return_inverse = bool(return_inverse)
        self.last_disp_inv_px: Optional[torch.Tensor] = None

    def _pack_output(self, out: Dict[str, Any]) -> RegistrationOutput:
        self.last_disp_inv_px = out.get("disp_inv_px")
        return RegistrationOutput(
            warped=out["warped"],
            warp_field=out["disp_px"],
            disp_px=out["disp_px"],
            aux={
                "vel": out["vel"],
                "v_low": out["v_low"],
                "v_high": out["v_high"],
                "gate_map": out["gate_map"],
                "speckle_coh": out["speckle_coh"],
                "speckle_cv": out["speckle_cv"],
                "disp_inv_px": out.get("disp_inv_px"),
                "warped_inv": out.get("warped_inv"),
            },
        )

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor) -> RegistrationOutput:
        out = self.model(
            moving,
            fixed,
            return_inverse=self.return_inverse,
            return_coarse_warped=False,
            return_pyramid=False,
        )
        return self._pack_output(out)

    def forward_with_inverse(self, moving: torch.Tensor, fixed: torch.Tensor) -> RegistrationOutput:
        """Run forward pass guaranteeing FP32 analytical inverse `disp_inv_px` and `last_disp_inv_px`."""
        out = self.model(
            moving,
            fixed,
            return_inverse=True,
            return_coarse_warped=False,
            return_pyramid=False,
        )
        return self._pack_output(out)


def build_proposed_adapter(
    img_size: Tuple[int, int] = (256, 256),
    device: Optional[torch.device] = None,
    return_inverse: bool = False,
    post_smooth_disp: bool = True,
    **model_kwargs: Any,
) -> ProposedRegistrationAdapter:
    """Factory creating `SpeckleCycleDiff` + FP32 warpers wrapped in `ProposedRegistrationAdapter`."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpeckleCycleDiff(
        img_size=tuple(img_size),
        post_smooth_disp=post_smooth_disp,
        **model_kwargs,
    ).to(device)
    reg_bilinear = SpatialTransformer2d(tuple(img_size), mode="bilinear", padding_mode="border").to(device)
    reg_nearest = SpatialTransformer2d(tuple(img_size), mode="nearest", padding_mode="border").to(device)
    return ProposedRegistrationAdapter(model, reg_bilinear, reg_nearest, return_inverse=return_inverse)
