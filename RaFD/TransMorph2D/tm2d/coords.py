"""Coordinate conventions and FP32-safe 2D spatial warping utilities."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialTransformer2d(nn.Module):
    """
    2D Spatial Transformer with FP32 coordinate arithmetic (prevents BF16/FP16
    sub-pixel quantization while allowing BF16 backbone acceleration).

    Convention:
      flow[:, 0] = dH (vertical row offset in pixels)
      flow[:, 1] = dW (horizontal col offset in pixels)
    """

    def __init__(self, size: Tuple[int, int], mode: str = "bilinear", padding_mode: str = "border"):
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode

        vectors = [torch.arange(0, s, dtype=torch.float32) for s in size]
        grids = torch.meshgrid(vectors, indexing="ij")
        grid = torch.stack(grids, dim=0).unsqueeze(0)  # [1, 2, H, W]
        self.register_buffer("grid", grid)

    def forward(self, src: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=flow.device.type, enabled=False):
            src_f = src.float()
            flow_f = flow.float()
            grid = self.grid.to(device=flow_f.device, dtype=torch.float32)
            new_locs = grid + flow_f
            H, W = flow_f.shape[2], flow_f.shape[3]

            norm_h = 2.0 * (new_locs[:, 0] / max(H - 1, 1) - 0.5)
            norm_w = 2.0 * (new_locs[:, 1] / max(W - 1, 1) - 0.5)
            sample_grid = torch.stack([norm_w, norm_h], dim=-1)  # [B, H, W, 2] in (x, y)
            return F.grid_sample(
                src_f,
                sample_grid,
                mode=self.mode,
                padding_mode=self.padding_mode,
                align_corners=True,
            )


def warp_with_pixel_flow(
    src: torch.Tensor,
    disp_px: torch.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> torch.Tensor:
    """Stateless 2D warp using a pixel-unit displacement field [B, 2, H, W] (ch0=dH, ch1=dW)."""
    with torch.amp.autocast(device_type=disp_px.device.type, enabled=False):
        src_f = src.float()
        disp_f = disp_px.float()
        _, _, H, W = src_f.shape
        device = src_f.device

        gh, gw = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij",
        )
        base = torch.stack([gh, gw], dim=0).unsqueeze(0)
        new_locs = base + disp_f

        norm_h = 2.0 * (new_locs[:, 0] / max(H - 1, 1) - 0.5)
        norm_w = 2.0 * (new_locs[:, 1] / max(W - 1, 1) - 0.5)
        grid = torch.stack([norm_w, norm_h], dim=-1)
        return F.grid_sample(src_f, grid, mode=mode, padding_mode=padding_mode, align_corners=True)


def to_pixel_displacement(flow_or_disp: torch.Tensor, backbone: str = "basic") -> torch.Tensor:
    """
    Convert backbone displacement output to true pixel displacement [B, 2, H, W]
    where channel 0 is dH (px) and channel 1 is dW (px).

    - basic: model outputs pixel displacement directly.
    - diff : model's disp_field is normalized by 2 / (size - 1) to [-2, 2].
    """
    if backbone == "basic":
        return flow_or_disp.float()
    if backbone == "diff":
        disp_f = flow_or_disp.float()
        H, W = disp_f.shape[2], disp_f.shape[3]
        disp_px = torch.empty_like(disp_f)
        disp_px[:, 0] = disp_f[:, 0] * ((H - 1.0) / 2.0)
        disp_px[:, 1] = disp_f[:, 1] * ((W - 1.0) / 2.0)
        return disp_px
    raise ValueError(f"Unsupported backbone: {backbone}")


def seg_to_onehot(seg: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Convert integer segmentation map [B, 1, H, W] or [B, H, W] -> one-hot [B, C, H, W]."""
    if seg.dim() == 4 and seg.shape[1] == 1:
        seg = seg[:, 0]
    elif seg.dim() != 3:
        raise ValueError(f"Unsupported seg shape: {tuple(seg.shape)}")
    seg = seg.long().clamp(0, num_classes - 1)
    return F.one_hot(seg, num_classes=num_classes).permute(0, 3, 1, 2).float()
