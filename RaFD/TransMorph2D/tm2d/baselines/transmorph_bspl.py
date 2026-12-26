"""2D TransMorph-BSpl baseline (Swin Transformer + Cubic B-Spline FFD Head).

Reference:
  - Chen, J., Frey, E. C., He, Y., Segars, W. P., Li, Y., & Du, Y. (2022).
    TransMorph: Transformer for Unsupervised Medical Image Registration.
    Medical Image Analysis (MedIA), 82, 102615 (Section 2.3 TransMorph-BSpl).
  - Qiu, H., Qin, C., Schuh, A., Hammernik, K., & Rueckert, D. (2021).
    Learning Diffeomorphic and Modality-Invariant Registration using B-splines (MIDIR).
    MIDL 2021.

Design highlights:
  - Reuses the existing `models.TransMorph.SwinTransformer` and `DecoderBlock` cleanly
    (parameter-matched to `TransMorph-Small`, embed_dim=48) without modifying `models/*.py`.
  - Predicts a coarse 2D control-point displacement grid (default spacing `cps=(4, 4)`,
    giving a 64x64 control lattice on 256x256 images — matching Chen et al. 2022 relative
    grid density with an inherent cubic B-spline low-pass bandwidth sigma ≈ 2.31 px that
    naturally suppresses high-frequency ultrasound speckle).
  - Evaluates exact C^2-continuous separable cubic B-spline basis functions in FP32 with
    symmetric boundary knot replication (exact partition of unity at every pixel).
  - Optional diffeomorphic SVF integration (`use_svf=True`) via FP32 scaling-and-squaring.
"""

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.TransMorph import Conv2dReLU, DecoderBlock, RegistrationHead, SwinTransformer
from tm2d.coords import SpatialTransformer2d
from .voxelmorph import VecInt2d


def _cubic_bspline_basis_1d(num_pixels: int, num_ctrl: int) -> torch.Tensor:
    """Build exact 1D uniform cubic B-spline evaluation matrix [num_pixels, num_ctrl + 2].

    Uses symmetric 1-knot boundary replication so the matrix satisfies:
      - Exact partition of unity: sum_j M[p, j] == 1.0 for every pixel p.
      - Exact C^2 continuity across interior knots.
      - Symmetric boundary behavior at p=0 and p=num_pixels-1.
    """
    if num_ctrl < 2:
        raise ValueError(f"num_ctrl must be >= 2, got {num_ctrl}")
    mat = torch.zeros((num_pixels, num_ctrl + 2), dtype=torch.float32)
    denom = float(max(num_pixels - 1, 1))

    for p in range(num_pixels):
        t = (float(p) * float(num_ctrl - 1)) / denom
        i = int(t)
        if i >= num_ctrl - 1:
            i = num_ctrl - 2
            u = 1.0
        else:
            u = t - float(i)

        b0 = ((1.0 - u) ** 3) / 6.0
        b1 = (3.0 * (u ** 3) - 6.0 * (u ** 2) + 4.0) / 6.0
        b2 = (-3.0 * (u ** 3) + 3.0 * (u ** 2) + 3.0 * u + 1.0) / 6.0
        b3 = (u ** 3) / 6.0

        mat[p, i] = b0
        mat[p, i + 1] = b1
        mat[p, i + 2] = b2
        mat[p, i + 3] = b3
    return mat


class CubicBSplineInterpolator2d(nn.Module):
    """Exact separable FP32 2D cubic B-spline upsampler from control grid to dense displacement."""

    def __init__(self, img_size: Tuple[int, int] = (256, 256), cps: Tuple[int, int] = (4, 4)):
        super().__init__()
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.cps = (int(cps[0]), int(cps[1]))
        self.ctrl_size = (
            max(2, self.img_size[0] // self.cps[0]),
            max(2, self.img_size[1] // self.cps[1]),
        )
        basis_h = _cubic_bspline_basis_1d(self.img_size[0], self.ctrl_size[0])  # [H, Hc+2]
        basis_w = _cubic_bspline_basis_1d(self.img_size[1], self.ctrl_size[1])  # [W, Wc+2]
        self.register_buffer("basis_h", basis_h)
        self.register_buffer("basis_w_t", basis_w.transpose(0, 1).contiguous())  # [Wc+2, W]

    def forward(self, ctrl_grid: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=ctrl_grid.device.type, enabled=False):
            c = ctrl_grid.float()
            if c.shape[2:] != self.ctrl_size:
                c = F.interpolate(c, size=self.ctrl_size, mode="bilinear", align_corners=True)
            c_pad = F.pad(c, (1, 1, 1, 1), mode="replicate")  # [B, 2, Hc+2, Wc+2]
            bh = self.basis_h.to(device=c_pad.device, dtype=torch.float32)
            bw_t = self.basis_w_t.to(device=c_pad.device, dtype=torch.float32)
            tmp = torch.matmul(c_pad, bw_t)  # [B, 2, Hc+2, W]
            return torch.matmul(bh, tmp)     # [B, 2, H, W]


class TransMorphBSpl2D(nn.Module):
    """2D TransMorph-BSpl: Swin Transformer encoder-decoder with cubic B-spline FFD head.

    Default backbone matches `TransMorph-Small` (`embed_dim=48`, `depths=(2,2,4,2)`,
    `num_heads=(4,4,4,4)`, `window_size=(8,8)`), ~7.65M parameters.
    """

    def __init__(
        self,
        img_size: Tuple[int, int] = (256, 256),
        cps: Tuple[int, int] = (4, 4),
        embed_dim: int = 48,
        depths: Tuple[int, ...] = (2, 2, 4, 2),
        num_heads: Tuple[int, ...] = (4, 4, 4, 4),
        window_size: Tuple[int, int] = (8, 8),
        reg_head_chan: int = 16,
        drop_path_rate: float = 0.3,
        if_transskip: bool = True,
        use_svf: bool = False,
        int_steps: int = 7,
    ):
        super().__init__()
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.cps = (int(cps[0]), int(cps[1]))
        self.if_transskip = bool(if_transskip)
        self.use_svf = bool(use_svf)

        self.transformer = SwinTransformer(
            patch_size=4,
            in_chans=2,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=4.0,
            qkv_bias=False,
            drop_rate=0.0,
            drop_path_rate=drop_path_rate,
            ape=False,
            spe=False,
            rpe=True,
            patch_norm=True,
            use_checkpoint=False,
            out_indices=(0, 1, 2, 3),
            pat_merg_rf=4,
        )

        self.up0 = DecoderBlock(embed_dim * 8, embed_dim * 4, skip_channels=embed_dim * 4 if if_transskip else 0, use_batchnorm=False)
        self.up1 = DecoderBlock(embed_dim * 4, embed_dim * 2, skip_channels=embed_dim * 2 if if_transskip else 0, use_batchnorm=False)
        self.up2 = DecoderBlock(embed_dim * 2, embed_dim, skip_channels=embed_dim if if_transskip else 0, use_batchnorm=False)
        self.ctrl_refine = Conv2dReLU(embed_dim, reg_head_chan, kernel_size=3, padding=1, use_batchnorm=False)
        self.ctrl_head = RegistrationHead(in_channels=reg_head_chan, out_channels=2, kernel_size=3)

        self.bspline = CubicBSplineInterpolator2d(img_size=self.img_size, cps=self.cps)
        self.vec_int = VecInt2d(self.img_size, nsteps=int_steps) if self.use_svf else None
        self.spatial_trans = SpatialTransformer2d(self.img_size, mode="bilinear", padding_mode="border")

    def forward_with_aux(
        self,
        moving: torch.Tensor,
        fixed: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        x_in = torch.cat((moving, fixed), dim=1)
        out_feats = self.transformer(x_in)

        if self.if_transskip:
            f1, f2, f3 = out_feats[-2], out_feats[-3], out_feats[-4]
        else:
            f1 = f2 = f3 = None

        x = self.up0(out_feats[-1], f1)
        x = self.up1(x, f2)
        x = self.up2(x, f3)
        x = self.ctrl_refine(x)

        if x.shape[2:] != self.bspline.ctrl_size:
            x = F.interpolate(x, size=self.bspline.ctrl_size, mode="bilinear", align_corners=False)

        ctrl_disp = self.ctrl_head(x).float()
        disp_px = self.bspline(ctrl_disp)
        if self.vec_int is not None:
            disp_px = self.vec_int(disp_px)

        warped = self.spatial_trans(moving, disp_px)
        aux = {"ctrl_disp": ctrl_disp}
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
