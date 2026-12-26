"""Faithful 2D VoxelMorph and Probabilistic Diffeomorphic VoxelMorph-Diff baselines.

References:
  - Balakrishnan, G., Zhao, A., Sabuncu, M. R., Guttag, J., & Dalca, A. V. (2019).
    VoxelMorph: A Learning Framework for Deformable Medical Image Registration.
    IEEE Transactions on Medical Imaging (TMI), 38(8), 1788-1800.
  - Dalca, A. V., Balakrishnan, G., Guttag, J., & Sabuncu, M. R. (2019).
    Unsupervised Learning of Probabilistic Diffeomorphic Registration for Images
    and Surfaces. Medical Image Analysis (MedIA), 57, 226-236.

Coordinate convention (matching `tm2d.coords.SpatialTransformer2d`):
  disp_px[:, 0] = dH (vertical row offset in pixels)
  disp_px[:, 1] = dW (horizontal col offset in pixels)
  warped[h, w]  = moving[h + dH(h, w), w + dW(h, w)]
All spatial transformers, SVF integration, and displacement resizing run in strict FP32
inside `torch.amp.autocast(..., enabled=False)` so BF16 training never suffers sub-pixel
coordinate quantization.
"""

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tm2d.coords import SpatialTransformer2d


def resize_disp_2d(disp: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
    """Resize a 2D pixel displacement field [B, 2, H0, W0] -> [B, 2, H1, W1] in FP32
    with exact corner-to-corner pixel scaling (align_corners=True)."""
    with torch.amp.autocast(device_type=disp.device.type, enabled=False):
        d = disp.float()
        h0, w0 = d.shape[2], d.shape[3]
        h1, w1 = int(target_size[0]), int(target_size[1])
        if (h0, w0) == (h1, w1):
            return d
        up = F.interpolate(d, size=(h1, w1), mode="bilinear", align_corners=True)
        scale_h = float(max(h1 - 1, 1)) / float(max(h0 - 1, 1))
        scale_w = float(max(w1 - 1, 1)) / float(max(w0 - 1, 1))
        out = torch.empty_like(up)
        out[:, 0] = up[:, 0] * scale_h
        out[:, 1] = up[:, 1] * scale_w
        return out


class VecInt2d(nn.Module):
    """FP32 scaling-and-squaring integrator for 2D stationary velocity fields (SVF)."""

    def __init__(self, size: Tuple[int, int], nsteps: int = 7):
        super().__init__()
        if nsteps < 0:
            raise ValueError(f"nsteps must be >= 0, got {nsteps}")
        self.nsteps = int(nsteps)
        self.scale = 1.0 / float(2 ** self.nsteps)
        self.transformer = SpatialTransformer2d(tuple(size), mode="bilinear", padding_mode="border")

    def forward(self, vel: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=vel.device.type, enabled=False):
            flow = vel.float() * self.scale
            for _ in range(self.nsteps):
                flow = flow + self.transformer(flow, flow)
            return flow


class _GaussianFlowSmoother2d(nn.Module):
    """Fixed differentiable FP32 2D Gaussian low-pass filter for optional flow smoothing."""

    def __init__(self, sigma: float):
        super().__init__()
        self.sigma = float(sigma)
        radius = max(1, int(round(2.5 * self.sigma)))
        ksize = 2 * radius + 1
        coords = torch.arange(ksize, dtype=torch.float32) - radius
        g1d = torch.exp(-(coords ** 2) / (2.0 * self.sigma * self.sigma))
        g1d = g1d / g1d.sum()
        g2d = (g1d[:, None] * g1d[None, :]).unsqueeze(0).unsqueeze(0)
        self.padding = radius
        self.register_buffer("kernel", g2d)

    def forward(self, flow: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=flow.device.type, enabled=False):
            f = flow.float()
            c = f.shape[1]
            k = self.kernel.to(device=f.device, dtype=torch.float32).expand(c, 1, -1, -1)
            f_pad = F.pad(f, (self.padding, self.padding, self.padding, self.padding), mode="replicate")
            return F.conv2d(f_pad, k, groups=c)


class _ConvBlock2d(nn.Module):
    """Standard VoxelMorph 2D convolution block: Conv3x3 (+ optional InstanceNorm) + LeakyReLU(0.2)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        use_instancenorm: bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=not use_instancenorm,
        )
        self.norm = nn.InstanceNorm2d(out_channels, affine=True) if use_instancenorm else None
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        return self.act(x)


class _VoxelMorphUNet2d(nn.Module):
    """Configurable 2D U-Net encoder-decoder following Balakrishnan et al. (IEEE TMI 2019)."""

    def __init__(
        self,
        in_channels: int = 2,
        enc_channels: Sequence[int] = (32, 64, 128, 256, 256),
        dec_channels: Sequence[int] = (256, 128, 64, 32, 32, 16),
        half_res: bool = False,
        use_instancenorm: bool = False,
    ):
        super().__init__()
        if len(enc_channels) < 2:
            raise ValueError("enc_channels must have at least 2 stages.")
        self.half_res = bool(half_res)
        self.num_enc = len(enc_channels)
        # Number of upsampling stages: full-res uses (num_enc - 1), half-res stops one level earlier
        self.num_up = (self.num_enc - 2) if self.half_res else (self.num_enc - 1)
        if len(dec_channels) < self.num_up:
            raise ValueError(f"dec_channels must have at least {self.num_up} entries.")

        # Encoder: stage 0 at full-res (stride=1), stages 1..N-1 downsampling (stride=2)
        self.encoder = nn.ModuleList()
        prev_ch = in_channels
        for idx, ch in enumerate(enc_channels):
            stride = 1 if idx == 0 else 2
            self.encoder.append(_ConvBlock2d(prev_ch, ch, stride=stride, use_instancenorm=use_instancenorm))
            prev_ch = ch

        # Decoder upsampling stages with skip connections
        self.decoder = nn.ModuleList()
        for idx in range(self.num_up):
            skip_ch = enc_channels[self.num_enc - 2 - idx]
            out_ch = dec_channels[idx]
            self.decoder.append(_ConvBlock2d(prev_ch + skip_ch, out_ch, stride=1, use_instancenorm=use_instancenorm))
            prev_ch = out_ch

        # Remaining refinement convolutions at output resolution
        self.remaining = nn.ModuleList()
        for out_ch in dec_channels[self.num_up:]:
            self.remaining.append(_ConvBlock2d(prev_ch, out_ch, stride=1, use_instancenorm=use_instancenorm))
            prev_ch = out_ch

        self.out_channels = prev_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc_feats = []
        h = x
        for block in self.encoder:
            h = block(h)
            enc_feats.append(h)

        for idx, block in enumerate(self.decoder):
            skip = enc_feats[self.num_enc - 2 - idx]
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            h = block(h)

        for block in self.remaining:
            h = block(h)
        return h


def _init_flow_conv(conv: nn.Conv2d, weight_std: float = 1e-5, bias_val: float = 0.0) -> None:
    nn.init.normal_(conv.weight, mean=0.0, std=weight_std)
    if conv.bias is not None:
        nn.init.constant_(conv.bias, bias_val)


class VoxelMorph2D(nn.Module):
    """2D VoxelMorph registration network (Balakrishnan et al., IEEE TMI 2019).

    Default channels `(32, 64, 128, 256, 256)` / `(256, 128, 64, 32, 32, 16)` give ~2.75M
    parameters for competitive 256x256 echocardiography registration (use `enc_channels=(16,32,32,32,32)`
    and `dec_channels=(32,32,32,32,16,16)` for the lightweight ~0.11M variant).
    """

    def __init__(
        self,
        img_size: Tuple[int, int] = (256, 256),
        enc_channels: Sequence[int] = (32, 64, 128, 256, 256),
        dec_channels: Sequence[int] = (256, 128, 64, 32, 32, 16),
        use_instancenorm: bool = False,
        flow_smooth_sigma: float = 0.0,
    ):
        super().__init__()
        self.img_size = tuple(int(s) for s in img_size)
        self.unet = _VoxelMorphUNet2d(
            in_channels=2,
            enc_channels=enc_channels,
            dec_channels=dec_channels,
            half_res=False,
            use_instancenorm=use_instancenorm,
        )
        self.flow_head = nn.Conv2d(self.unet.out_channels, 2, kernel_size=3, padding=1)
        _init_flow_conv(self.flow_head, weight_std=1e-5, bias_val=0.0)

        self.flow_smooth_sigma = float(flow_smooth_sigma)
        self.flow_smoother = (
            _GaussianFlowSmoother2d(self.flow_smooth_sigma) if self.flow_smooth_sigma > 0.0 else None
        )
        self.spatial_trans = SpatialTransformer2d(self.img_size, mode="bilinear", padding_mode="border")

    def forward(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(x, (tuple, list)):
            moving, fixed = x
            x_in = torch.cat((moving, fixed), dim=1)
        else:
            x_in = x
            moving = x_in[:, 0:1, :, :]

        feat = self.unet(x_in)
        flow = self.flow_head(feat).float()
        if self.flow_smoother is not None:
            flow = self.flow_smoother(flow)
        warped = self.spatial_trans(moving, flow)
        return warped, flow


class VoxelMorphDiff2D(nn.Module):
    """Probabilistic Diffeomorphic 2D VoxelMorph-Diff (Dalca et al., MedIA 2019).

    Predicts a Gaussian posterior over a half-resolution stationary velocity field (SVF),
    integrates it via FP32 scaling-and-squaring (`int_steps=7`), upsamples with exact
    corner-aligned pixel scaling, and exposes the Dalca et al. KL divergence prior loss
    (`kl_loss()` / `scale_reg_loss()`) compatible with `tm2d.engine.train_one_epoch`.
    """

    def __init__(
        self,
        img_size: Tuple[int, int] = (256, 256),
        enc_channels: Sequence[int] = (32, 64, 128, 256, 256),
        dec_channels: Sequence[int] = (256, 128, 64, 32, 32, 16),
        int_steps: int = 7,
        int_downsize: int = 2,
        prior_lambda: float = 40.0,
        prior_lambda_mean: float = 40.0,
        probabilistic: bool = True,
        use_instancenorm: bool = False,
    ):
        super().__init__()
        if int_downsize not in (1, 2):
            raise ValueError(f"int_downsize must be 1 or 2, got {int_downsize}")
        self.img_size = tuple(int(s) for s in img_size)
        self.int_steps = int(int_steps)
        self.int_downsize = int(int_downsize)
        self.prior_lambda = float(prior_lambda)
        self.prior_lambda_mean = float(prior_lambda_mean)
        self.probabilistic = bool(probabilistic)

        self.vel_size = (
            max(1, self.img_size[0] // self.int_downsize),
            max(1, self.img_size[1] // self.int_downsize),
        )

        # If half-res integration, drop one decoder upsample stage to keep parameter count balanced
        use_half = self.int_downsize == 2
        eff_dec = list(dec_channels[:-1]) if (use_half and len(dec_channels) > len(enc_channels) - 2) else list(dec_channels)
        self.unet = _VoxelMorphUNet2d(
            in_channels=2,
            enc_channels=enc_channels,
            dec_channels=eff_dec,
            half_res=use_half,
            use_instancenorm=use_instancenorm,
        )

        self.flow_mean = nn.Conv2d(self.unet.out_channels, 2, kernel_size=3, padding=1)
        self.flow_log_sigma = nn.Conv2d(self.unet.out_channels, 2, kernel_size=3, padding=1)
        _init_flow_conv(self.flow_mean, weight_std=1e-5, bias_val=0.0)
        _init_flow_conv(self.flow_log_sigma, weight_std=1e-10, bias_val=-10.0)

        self.vec_int = VecInt2d(self.vel_size, nsteps=self.int_steps)
        self.spatial_trans = SpatialTransformer2d(self.img_size, mode="bilinear", padding_mode="border")

        self.register_buffer("degree_matrix", self._build_degree_matrix(self.vel_size))
        self._last_vel_mean: Optional[torch.Tensor] = None
        self._last_vel_log_sigma: Optional[torch.Tensor] = None

    @staticmethod
    def _build_degree_matrix(vol_shape: Tuple[int, int]) -> torch.Tensor:
        """2D graph Laplacian degree matrix D (4 interior, 3 edge, 2 corner)."""
        h, w = int(vol_shape[0]), int(vol_shape[1])
        filt_inner = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        filt = np.zeros((2, 2, 3, 3), dtype=np.float32)
        filt[0, 0] = filt_inner
        filt[1, 1] = filt_inner
        ones = torch.ones((1, 2, h, w), dtype=torch.float32)
        return F.conv2d(ones, torch.from_numpy(filt), padding=1, stride=1)

    @staticmethod
    def _prec_loss(vel_mean: torch.Tensor) -> torch.Tensor:
        """Full 2D spatial smoothness precision term (normal + shear finite differences)."""
        v = vel_mean.float()
        du_dh = v[:, 0, 1:, :] - v[:, 0, :-1, :]
        du_dw = v[:, 0, :, 1:] - v[:, 0, :, :-1]
        dv_dh = v[:, 1, 1:, :] - v[:, 1, :-1, :]
        dv_dw = v[:, 1, :, 1:] - v[:, 1, :, :-1]
        grad_h = 0.5 * (du_dh.pow(2).mean() + dv_dh.pow(2).mean())
        grad_w = 0.5 * (du_dw.pow(2).mean() + dv_dw.pow(2).mean())
        return grad_h + grad_w

    def compute_kl_loss(self, vel_mean: torch.Tensor, vel_log_sigma: torch.Tensor) -> torch.Tensor:
        """Dalca et al. (MedIA 2019) KL(q(v|M,F) || p(v)) in FP32."""
        with torch.amp.autocast(device_type=vel_mean.device.type, enabled=False):
            vm = vel_mean.float()
            ls = vel_log_sigma.float()
            deg = self.degree_matrix.to(device=ls.device, dtype=torch.float32)
            if deg.shape[-2:] != ls.shape[-2:]:
                deg = self._build_degree_matrix((ls.shape[2], ls.shape[3])).to(device=ls.device, dtype=torch.float32)
            sigma_term = (self.prior_lambda * deg * torch.exp(ls) - ls).mean()
            prec_term = self.prior_lambda_mean * self._prec_loss(vm)
            return sigma_term + prec_term

    def kl_loss(self) -> torch.Tensor:
        if self._last_vel_mean is None or self._last_vel_log_sigma is None:
            raise RuntimeError("kl_loss() called before forward().")
        return self.compute_kl_loss(self._last_vel_mean, self._last_vel_log_sigma)

    def scale_reg_loss(self) -> torch.Tensor:
        return self.kl_loss()

    def forward_with_aux(
        self,
        moving: torch.Tensor,
        fixed: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        x_in = torch.cat((moving, fixed), dim=1)
        feat = self.unet(x_in)
        vel_mean = self.flow_mean(feat)
        vel_log_sigma = self.flow_log_sigma(feat)

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            vel_mean_f = vel_mean.float()
            vel_log_sigma_f = vel_log_sigma.float().clamp(-12.0, 2.0)

            if self.training and self.probabilistic:
                vel = vel_mean_f + torch.exp(0.5 * vel_log_sigma_f) * torch.randn_like(vel_mean_f)
            else:
                vel = vel_mean_f

            disp_low = self.vec_int(vel)
            disp_px = resize_disp_2d(disp_low, self.img_size)
            warped = self.spatial_trans(moving.float(), disp_px)
            reg_loss = self.compute_kl_loss(vel_mean_f, vel_log_sigma_f)

        self._last_vel_mean = vel_mean_f
        self._last_vel_log_sigma = vel_log_sigma_f
        aux = {
            "vel_mean": vel_mean_f,
            "vel_log_sigma": vel_log_sigma_f,
            "reg_loss": reg_loss,
        }
        return warped, disp_px, aux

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
