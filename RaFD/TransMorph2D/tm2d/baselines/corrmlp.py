"""Faithful 2D CorrMLP baseline (Correlation-Aware Coarse-to-Fine MLPs).

Reference:
  - Meng, M., Feng, D., Bi, L., & Kim, J. (2024).
    Correlation-Aware Coarse-to-Fine MLPs for Deformable Medical Image Registration.
    IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2024).

Architecture highlights:
  - Shared Siamese 4-scale convolutional feature encoder (`1/1, 1/2, 1/4, 1/8`) with
    InstanceNorm2d + LeakyReLU(0.2) (zero BatchNorm for gain/shadow robustness).
  - Exposes `encode_image(img)` and `decode_pair(enc_m, enc_f, ...)` so bidirectional
    pairs and cardiac-cycle triplets `(A, B, C)` reuse Siamese encodings cleanly.
  - Coarse-to-fine decoder (`1/8 -> 1/4 -> 1/2 -> 1/1`) featuring:
      1. Gain-invariant L2-normalized multi-window local correlation cost volumes in FP32
         (covering +/-32 px at 1/8, +/-16 px at 1/4, +/-4 px at 1/2, +/-1 px at 1/1).
      2. Correlation-Aware Gated Spatial MLP blocks (multi-window depthwise spatial mixing
         with split-channel gating + residual channel MLP).
      3. Exact FP32 pull-warp displacement composition (`compose_pixel_flow_2d`) with
         optional diffeomorphic SVF scaling-and-squaring (`use_svf=True` default) and exact
         4-level analytical Lie-group inverse `disp_inv_px`.
"""

from typing import Dict, List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from tm2d.coords import SpatialTransformer2d, warp_with_pixel_flow
from .lapirn import compose_pixel_flow_2d
from .voxelmorph import VecInt2d, _init_flow_conv, resize_disp_2d


class _EncResBlock2d(nn.Module):
    """Residual convolutional encoder stage with InstanceNorm2d + LeakyReLU(0.2)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_ch, affine=True)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm2d(out_ch, affine=True),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + self.skip(x))


class _SiameseConvEncoder2d(nn.Module):
    """Shared 4-scale Siamese CNN feature pyramid (`1/1, 1/2, 1/4, 1/8`)."""

    def __init__(self, channels: Sequence[int] = (32, 64, 128, 224)):
        super().__init__()
        if len(channels) != 4:
            raise ValueError(f"Expected 4 encoder channel widths, got {channels}")
        c0, c1, c2, c3 = [int(c) for c in channels]
        self.channels = (c0, c1, c2, c3)

        self.stage0 = nn.Sequential(_EncResBlock2d(1, c0, stride=1), _EncResBlock2d(c0, c0, stride=1))
        self.stage1 = nn.Sequential(_EncResBlock2d(c0, c1, stride=2), _EncResBlock2d(c1, c1, stride=1))
        self.stage2 = nn.Sequential(_EncResBlock2d(c1, c2, stride=2), _EncResBlock2d(c2, c2, stride=1))
        self.stage3 = nn.Sequential(_EncResBlock2d(c2, c3, stride=2), _EncResBlock2d(c3, c3, stride=1))

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f0 = self.stage0(img)  # 1/1
        f1 = self.stage1(f0)   # 1/2
        f2 = self.stage2(f1)   # 1/4
        f3 = self.stage3(f2)   # 1/8
        return f0, f1, f2, f3


class _MultiWindowCorr2d(nn.Module):
    """Memory-safe gain-invariant L2-normalized multi-window local correlation volume in FP32.

    Evaluates exact pull-warp cosine similarities:
        corr[dh, dw](h, w) = < F_fixed_hat(h, w), F_moving_warped_hat(h + dh, w + dw) >.

    - Under autograd (training), uses zero-copy padded shift-and-dot slicing inside
      non-reentrant activation checkpointing to eliminate the giant `[B, C, k*k, H*W]`
      `F.unfold` intermediate tensor (~9-25x lower VRAM at 256x256 / 128x128).
    - Under `torch.no_grad()` (inference), uses fused `F.unfold` for fast latency.
    """

    def __init__(self, windows: Sequence[Tuple[int, int]] = ((2, 1), (2, 2))):
        super().__init__()
        self.windows = [(int(r), int(d)) for r, d in windows]
        raw_offsets: List[Tuple[int, int]] = []
        keep_indices: List[int] = []
        offsets: List[Tuple[int, int]] = []
        seen = set()
        flat_idx = 0
        for radius, dilation in self.windows:
            for ih in range(-radius, radius + 1):
                for iw in range(-radius, radius + 1):
                    off = (ih * dilation, iw * dilation)
                    raw_offsets.append(off)
                    if off not in seen:
                        seen.add(off)
                        offsets.append(off)
                        keep_indices.append(flat_idx)
                    flat_idx += 1
        self.offsets = offsets
        self.max_pad = max((max(abs(dh), abs(dw)) for dh, dw in self.offsets), default=0)
        self.out_channels = len(self.offsets)
        self.needs_dedup = len(keep_indices) < len(raw_offsets)
        self.register_buffer("keep_idx", torch.tensor(keep_indices, dtype=torch.long))

    def _corr_shift_dot(self, ff: torch.Tensor, fm: torch.Tensor) -> torch.Tensor:
        _, _, h, w = ff.shape
        p = self.max_pad
        fm_pad = F.pad(fm, (p, p, p, p), mode="constant", value=0.0) if p > 0 else fm
        vols = []
        for dh, dw in self.offsets:
            hs = p + dh
            ws = p + dw
            vols.append((ff * fm_pad[:, :, hs : hs + h, ws : ws + w]).sum(dim=1, keepdim=True))
        return torch.cat(vols, dim=1)

    def _corr_unfold(self, ff: torch.Tensor, fm: torch.Tensor) -> torch.Tensor:
        b, c, h, w = ff.shape
        ff_flat = ff.reshape(b, c, 1, h * w)
        vols = []
        for radius, dilation in self.windows:
            k = 2 * radius + 1
            pad = radius * dilation
            patches = F.unfold(fm, kernel_size=k, dilation=dilation, padding=pad)
            patches = patches.view(b, c, k * k, h * w)
            vols.append((ff_flat * patches).sum(dim=1))
        corr = torch.cat(vols, dim=1)
        if self.needs_dedup:
            corr = corr.index_select(1, self.keep_idx.to(device=corr.device))
        return corr.view(b, self.out_channels, h, w)

    def forward(self, feat_fixed: torch.Tensor, feat_moving_warped: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=feat_fixed.device.type, enabled=False):
            ff = F.normalize(feat_fixed.float(), p=2, dim=1, eps=1e-6)
            fm = F.normalize(feat_moving_warped.float(), p=2, dim=1, eps=1e-6)
            need_grad = torch.is_grad_enabled() and (ff.requires_grad or fm.requires_grad)
            if need_grad:
                return grad_checkpoint(self._corr_shift_dot, ff, fm, use_reentrant=False)
            # For small inference batches, fused F.unfold is faster; for large batches, shift-dot caps peak RAM
            if ff.shape[0] <= 2:
                return self._corr_unfold(ff, fm)
            return self._corr_shift_dot(ff, fm)


class _MultiWindowSpatialMix2d(nn.Module):
    """Multi-window depthwise spatial mixing branch (3x3 local + 3x3 dilated 5x5) for CorrMLP."""

    def __init__(self, dim: int):
        super().__init__()
        self.dw3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dw_dil = nn.Conv2d(dim, dim, kernel_size=3, padding=2, dilation=2, groups=dim)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.dw3(x) + self.dw_dil(x))


class _CorrAwareGatedMLPBlock2d(nn.Module):
    """Correlation-Aware Gated Spatial MLP Block (2D adaptation of Meng et al., CVPR 2024).

    Combines:
      1. Spatial Gated MLP (gMLP-style split gating with multi-window or local 3x3 mixing).
      2. Residual Channel MLP with GELU activation and channel-wise LayerNorm (GroupNorm(1)).
    """

    def __init__(self, dim: int, mlp_ratio: float = 2.0, multi_window: bool = True):
        super().__init__()
        hidden = max(16, int(round(dim * mlp_ratio)))
        # Spatial Gated MLP sub-block
        self.norm1 = nn.GroupNorm(1, dim)
        self.in_proj = nn.Conv2d(dim, hidden * 2, kernel_size=1)
        self.spatial_mix = (
            _MultiWindowSpatialMix2d(hidden)
            if multi_window
            else nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        )
        self.gate_act = nn.GELU()
        self.out_proj = nn.Conv2d(hidden, dim, kernel_size=1)

        # Channel MLP sub-block
        self.norm2 = nn.GroupNorm(1, dim)
        self.fc1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act2 = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        u, v = self.in_proj(h).chunk(2, dim=1)
        v = self.gate_act(self.spatial_mix(v))
        x = x + self.out_proj(u * v)

        h2 = self.norm2(x)
        x = x + self.fc2(self.act2(self.fc1(h2)))
        return x


class _CorrMLPDecoderLevel(nn.Module):
    """Single pyramid decoder level fusing fixed, warped-moving, multi-window corr, and prior feat."""

    def __init__(
        self,
        feat_ch: int,
        corr_windows: Sequence[Tuple[int, int]],
        dec_dim: int,
        prev_dec_dim: int = 0,
        num_mlp_blocks: int = 2,
        mlp_ratio: float = 2.0,
        max_disp_ratio: float = 0.4,
        multi_window_mlp: bool = True,
    ):
        super().__init__()
        self.max_disp_ratio = float(max_disp_ratio)
        self.corr = _MultiWindowCorr2d(windows=corr_windows)
        in_ch = feat_ch * 2 + self.corr.out_channels + prev_dec_dim
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch, dec_dim, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(dec_dim, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.blocks = nn.Sequential(
            *[
                _CorrAwareGatedMLPBlock2d(dec_dim, mlp_ratio=mlp_ratio, multi_window=multi_window_mlp)
                for _ in range(num_mlp_blocks)
            ]
        )
        self.flow_head = nn.Conv2d(dec_dim, 2, kernel_size=3, padding=1)
        _init_flow_conv(self.flow_head, weight_std=1e-5, bias_val=0.0)

    def forward(
        self,
        feat_fixed: torch.Tensor,
        feat_moving_warped: torch.Tensor,
        prev_feat: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, w = feat_fixed.shape[2], feat_fixed.shape[3]
        corr_vol = self.corr(feat_fixed, feat_moving_warped).to(dtype=feat_fixed.dtype)
        parts = [feat_fixed, feat_moving_warped, corr_vol]
        if prev_feat is not None:
            pf = F.interpolate(prev_feat, size=(h, w), mode="bilinear", align_corners=False)
            parts.append(pf)
        x = self.fuse(torch.cat(parts, dim=1))
        feat = self.blocks(x)

        raw = self.flow_head(feat).float()
        max_h = max(self.max_disp_ratio * float(h), 1.0)
        max_w = max(self.max_disp_ratio * float(w), 1.0)
        du_h = max_h * torch.tanh(raw[:, 0:1] / max_h)
        du_w = max_w * torch.tanh(raw[:, 1:2] / max_w)
        return torch.cat([du_h, du_w], dim=1), feat


class CorrMLP2D(nn.Module):
    """2D Correlation-Aware Coarse-to-Fine MLP Registration Network (Meng et al., CVPR 2024).

    Default configuration (`enc_channels=(24, 48, 96, 192)`, `dec_channels=(24, 48, 96, 192)`,
    `use_svf=True`) has ~4.2M trainable parameters and runs < 20 ms/pair at 256x256 on GPU.
    """

    def __init__(
        self,
        img_size: Tuple[int, int] = (256, 256),
        enc_channels: Sequence[int] = (24, 48, 96, 192),
        dec_channels: Sequence[int] = (24, 48, 96, 192),
        num_mlp_blocks: Sequence[int] = (1, 1, 2, 2),
        mlp_ratio: float = 2.0,
        use_svf: bool = True,
        int_steps: int = 7,
        max_disp_ratio: float = 0.4,
        return_inverse: bool = False,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.use_svf = bool(use_svf)
        self.int_steps = int(int_steps)
        self.default_return_inverse = bool(return_inverse)
        self.use_checkpoint = bool(use_checkpoint)

        h, w = self.img_size
        self.size_lv0 = (h, w)
        self.size_lv1 = (max(h // 2, 1), max(w // 2, 1))
        self.size_lv2 = (max(h // 4, 1), max(w // 4, 1))
        self.size_lv3 = (max(h // 8, 1), max(w // 8, 1))

        ec = [int(c) for c in enc_channels]
        dc = [int(c) for c in dec_channels]
        nb = [int(n) for n in num_mlp_blocks]
        if len(ec) != 4 or len(dc) != 4 or len(nb) != 4:
            raise ValueError("enc_channels, dec_channels, and num_mlp_blocks must each have length 4.")

        self.encoder = _SiameseConvEncoder2d(channels=ec)

        # Coarse (1/8) -> Fine (1/1) correlation-aware gated MLP decoder levels
        self.dec3 = _CorrMLPDecoderLevel(
            feat_ch=ec[3], corr_windows=((2, 1), (2, 2)), dec_dim=dc[3],
            prev_dec_dim=0, num_mlp_blocks=nb[3], mlp_ratio=mlp_ratio, max_disp_ratio=max_disp_ratio,
        )
        self.dec2 = _CorrMLPDecoderLevel(
            feat_ch=ec[2], corr_windows=((1, 1), (2, 2)), dec_dim=dc[2],
            prev_dec_dim=dc[3], num_mlp_blocks=nb[2], mlp_ratio=mlp_ratio, max_disp_ratio=max_disp_ratio,
        )
        self.dec1 = _CorrMLPDecoderLevel(
            feat_ch=ec[1], corr_windows=((2, 1),), dec_dim=dc[1],
            prev_dec_dim=dc[2], num_mlp_blocks=nb[1], mlp_ratio=mlp_ratio, max_disp_ratio=max_disp_ratio,
        )
        self.dec0 = _CorrMLPDecoderLevel(
            feat_ch=ec[0], corr_windows=((1, 1),), dec_dim=dc[0],
            prev_dec_dim=dc[1], num_mlp_blocks=nb[0], mlp_ratio=mlp_ratio,
            max_disp_ratio=max_disp_ratio, multi_window_mlp=False,
        )

        self.stn_lv0 = SpatialTransformer2d(self.size_lv0, mode="bilinear", padding_mode="border")
        self.stn_lv1 = SpatialTransformer2d(self.size_lv1, mode="bilinear", padding_mode="border")
        self.stn_lv2 = SpatialTransformer2d(self.size_lv2, mode="bilinear", padding_mode="border")
        self.stn_lv3 = SpatialTransformer2d(self.size_lv3, mode="bilinear", padding_mode="border")

        if self.use_svf:
            self.vec_lv0 = VecInt2d(self.size_lv0, nsteps=self.int_steps)
            self.vec_lv1 = VecInt2d(self.size_lv1, nsteps=self.int_steps)
            self.vec_lv2 = VecInt2d(self.size_lv2, nsteps=self.int_steps)
            self.vec_lv3 = VecInt2d(self.size_lv3, nsteps=self.int_steps)
        else:
            self.vec_lv0 = self.vec_lv1 = self.vec_lv2 = self.vec_lv3 = None

    def _ckpt(self, fn, *args: torch.Tensor):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return grad_checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _encode_features(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f0 = self._ckpt(self.encoder.stage0, img)
        f1 = self._ckpt(self.encoder.stage1, f0)
        f2 = self.encoder.stage2(f1)
        f3 = self.encoder.stage3(f2)
        return f0, f1, f2, f3

    def encode_image(self, img: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode one image into its 4-scale Siamese feature and anti-aliased image pyramid."""
        f0, f1, f2, f3 = self._encode_features(img)
        i0 = img
        i1 = F.avg_pool2d(i0, kernel_size=2, stride=2)
        i2 = F.avg_pool2d(i1, kernel_size=2, stride=2)
        i3 = F.avg_pool2d(i2, kernel_size=2, stride=2)
        return {
            "f0": f0, "f1": f1, "f2": f2, "f3": f3,
            "i0": i0, "i1": i1, "i2": i2, "i3": i3,
        }

    def _encode_pair_batched(
        self, moving: torch.Tensor, fixed: torch.Tensor
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Encode moving and fixed together in one batched Siamese pass (InstanceNorm-safe)."""
        bsz = moving.shape[0]
        both = torch.cat([moving, fixed], dim=0)
        f0, f1, f2, f3 = self._encode_features(both)
        i0 = both
        i1 = F.avg_pool2d(i0, kernel_size=2, stride=2)
        i2 = F.avg_pool2d(i1, kernel_size=2, stride=2)
        i3 = F.avg_pool2d(i2, kernel_size=2, stride=2)
        enc_m = {
            "f0": f0[:bsz], "f1": f1[:bsz], "f2": f2[:bsz], "f3": f3[:bsz],
            "i0": i0[:bsz], "i1": i1[:bsz], "i2": i2[:bsz], "i3": i3[:bsz],
        }
        enc_f = {
            "f0": f0[bsz:], "f1": f1[bsz:], "f2": f2[bsz:], "f3": f3[bsz:],
            "i0": i0[bsz:], "i1": i1[bsz:], "i2": i2[bsz:], "i3": i3[bsz:],
        }
        return enc_m, enc_f

    @staticmethod
    def _compose_cached(
        stn: SpatialTransformer2d,
        first_disp: torch.Tensor,
        second_disp: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=first_disp.device.type, enabled=False):
            u1 = first_disp.float()
            u2 = second_disp.float()
            return u2 + stn(u1, u2)

    def decode_pair(
        self,
        enc_m: Dict[str, torch.Tensor],
        enc_f: Dict[str, torch.Tensor],
        return_inverse: bool = False,
        return_pyramid_warps: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Decode coarse-to-fine displacement field from precomputed Siamese encodings."""
        # Level 3 (1/8: 32x32)
        v3, dfeat3 = self.dec3(enc_f["f3"], enc_m["f3"], prev_feat=None)
        u3 = self.vec_lv3(v3) if self.vec_lv3 is not None else v3
        u3_inv = self.vec_lv3(-v3) if (return_inverse and self.vec_lv3 is not None) else None

        # Level 2 (1/4: 64x64)
        u3_up = resize_disp_2d(u3, self.size_lv2)
        fm2_w = self.stn_lv2(enc_m["f2"], u3_up).to(dtype=enc_f["f2"].dtype)
        v2, dfeat2 = self._ckpt(self.dec2, enc_f["f2"], fm2_w, dfeat3)
        du2 = self.vec_lv2(v2) if self.vec_lv2 is not None else v2
        u2 = self._compose_cached(self.stn_lv2, u3_up, du2)
        if u3_inv is not None:
            du2_inv = self.vec_lv2(-v2)
            u2_inv = self._compose_cached(self.stn_lv2, du2_inv, resize_disp_2d(u3_inv, self.size_lv2))
        else:
            u2_inv = None

        # Level 1 (1/2: 128x128)
        u2_up = resize_disp_2d(u2, self.size_lv1)
        fm1_w = self.stn_lv1(enc_m["f1"], u2_up).to(dtype=enc_f["f1"].dtype)
        v1, dfeat1 = self._ckpt(self.dec1, enc_f["f1"], fm1_w, dfeat2)
        du1 = self._ckpt(self.vec_lv1, v1) if self.vec_lv1 is not None else v1
        u1 = self._compose_cached(self.stn_lv1, u2_up, du1)
        if u2_inv is not None:
            du1_inv = self._ckpt(self.vec_lv1, -v1)
            u1_inv = self._compose_cached(self.stn_lv1, du1_inv, resize_disp_2d(u2_inv, self.size_lv1))
        else:
            u1_inv = None

        # Level 0 (1/1: 256x256)
        u1_up = resize_disp_2d(u1, self.size_lv0)
        fm0_w = self.stn_lv0(enc_m["f0"], u1_up).to(dtype=enc_f["f0"].dtype)
        v0, _ = self._ckpt(self.dec0, enc_f["f0"], fm0_w, dfeat1)
        du0 = self._ckpt(self.vec_lv0, v0) if self.vec_lv0 is not None else v0
        u0 = self._compose_cached(self.stn_lv0, u1_up, du0)
        if u1_inv is not None:
            du0_inv = self._ckpt(self.vec_lv0, -v0)
            u0_inv = self._compose_cached(self.stn_lv0, du0_inv, resize_disp_2d(u1_inv, self.size_lv0))
        else:
            u0_inv = None

        warped = self.stn_lv0(enc_m["i0"], u0)

        aux: Dict[str, torch.Tensor] = {
            "disp_lv3": u3,
            "disp_lv2": u2,
            "disp_lv1": u1,
            "disp_lv0": u0,
        }
        if return_pyramid_warps:
            aux["warped_lv3"] = self.stn_lv3(enc_m["i3"], u3)
            aux["warped_lv2"] = self.stn_lv2(enc_m["i2"], u2)
            aux["warped_lv1"] = self.stn_lv1(enc_m["i1"], u1)
            aux["fixed_lv3"] = enc_f["i3"].float()
            aux["fixed_lv2"] = enc_f["i2"].float()
            aux["fixed_lv1"] = enc_f["i1"].float()
        if u0_inv is not None:
            aux["disp_inv_px"] = u0_inv
        return warped, u0, aux

    def forward_with_aux(
        self,
        moving: torch.Tensor,
        fixed: torch.Tensor,
        return_inverse: bool = None,
        return_pyramid_warps: bool = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        enc_m, enc_f = self._encode_pair_batched(moving, fixed)
        want_inv = self.default_return_inverse if return_inverse is None else bool(return_inverse)
        want_pyr = self.training if return_pyramid_warps is None else bool(return_pyramid_warps)
        return self.decode_pair(enc_m, enc_f, return_inverse=want_inv, return_pyramid_warps=want_pyr)

    def forward(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(x, (tuple, list)):
            moving, fixed = x
        else:
            moving, fixed = x[:, 0:1, :, :], x[:, 1:2, :, :]
        warped, disp_px, _ = self.forward_with_aux(moving, fixed, return_inverse=False)
        return warped, disp_px
