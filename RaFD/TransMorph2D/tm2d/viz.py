"""Diagnostic 3x4 registration visualization (correct xy quiver, warped grid, contours)."""

import os
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .coords import warp_with_pixel_flow


def _to_np_2d(x) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().float().numpy()
    x = np.asarray(x)
    while x.ndim > 2:
        x = x[0]
    return x


def _make_grid_image(h: int, w: int, step: int = 16) -> torch.Tensor:
    grid = torch.zeros((1, 1, h, w), dtype=torch.float32)
    grid[:, :, ::step, :] = 1.0
    grid[:, :, :, ::step] = 1.0
    return grid


def save_registration_figure(
    save_path: str,
    moving: torch.Tensor,
    fixed: torch.Tensor,
    warped: torch.Tensor,
    moving_gt: Optional[torch.Tensor],
    fixed_gt: Optional[torch.Tensor],
    warped_gt: Optional[torch.Tensor],
    disp_px: torch.Tensor,
    case_name: str,
    subtitle: str = "",
):
    """
    Render a 3x4 diagnostic cardiac registration figure:
      Row 1: Moving | Fixed | Warped Moving | |Moving - Fixed|
      Row 2: |Warped - Fixed| | |u| (px) | Quiver (U=dW, V=dH) | Warped Coordinate Grid
      Row 3: Moving Seg | Fixed Seg | Warped Seg | Contours (Fixed=lime, Moving=red, Warped=cyan)
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    moving_np = _to_np_2d(moving)
    fixed_np = _to_np_2d(fixed)
    warped_np = _to_np_2d(warped)

    disp_np = disp_px[0].detach().cpu().float().numpy()  # [2, H, W], ch0=dH(y), ch1=dW(x)
    disp_mag = np.sqrt(disp_np[0] ** 2 + disp_np[1] ** 2 + 1e-8)

    h, w = fixed_np.shape
    grid_img = _make_grid_image(h, w, step=max(12, min(h, w) // 16)).to(disp_px.device)
    warped_grid = warp_with_pixel_flow(grid_img, disp_px[:1], mode="bilinear", padding_mode="zeros")
    warped_grid_np = _to_np_2d(warped_grid)

    diff_before = np.abs(moving_np - fixed_np)
    diff_after = np.abs(warped_np - fixed_np)
    vmax_diff = max(float(np.percentile(diff_before, 99.5)), 1e-3)
    vmax_disp = max(float(np.percentile(disp_mag, 99.5)), 1.0)

    yy, xx = np.mgrid[0:h, 0:w]
    step = max(8, min(h, w) // 20)

    fig, axes = plt.subplots(3, 4, figsize=(19, 13.5))
    axes = axes.flatten()

    # Row 1
    axes[0].imshow(moving_np, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Moving")

    axes[1].imshow(fixed_np, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Fixed")

    axes[2].imshow(warped_np, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Warped Moving")

    im3 = axes[3].imshow(diff_before, cmap="inferno", vmin=0, vmax=vmax_diff)
    axes[3].set_title("|Moving - Fixed|")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    # Row 2
    im4 = axes[4].imshow(diff_after, cmap="inferno", vmin=0, vmax=vmax_diff)
    axes[4].set_title("|Warped - Fixed|")
    plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04)

    axes[5].imshow(fixed_np, cmap="gray", vmin=0, vmax=1)
    im5 = axes[5].imshow(disp_mag, cmap="jet", alpha=0.55, vmin=0.0, vmax=vmax_disp)
    axes[5].set_title("Displacement |u| (px)")
    plt.colorbar(im5, ax=axes[5], fraction=0.046, pad=0.04)

    # imshow already places y=0 at top; with angles='xy', U=dW (ch1) and V=dH (ch0)
    axes[6].imshow(fixed_np, cmap="gray", vmin=0, vmax=1)
    axes[6].quiver(
        xx[::step, ::step],
        yy[::step, ::step],
        disp_np[1, ::step, ::step],
        disp_np[0, ::step, ::step],
        color="yellow",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.0025,
    )
    axes[6].set_title("Displacement Quiver (px)")

    axes[7].imshow(fixed_np, cmap="gray", vmin=0, vmax=1)
    axes[7].imshow(
        np.ma.masked_where(warped_grid_np < 0.05, warped_grid_np),
        cmap="spring",
        alpha=0.85,
        vmin=0.0,
        vmax=1.0,
    )
    axes[7].set_title("Warped Coordinate Grid")

    # Row 3
    if moving_gt is not None and fixed_gt is not None and warped_gt is not None:
        m_gt = _to_np_2d(moving_gt)
        f_gt = _to_np_2d(fixed_gt)
        w_gt = _to_np_2d(warped_gt)

        axes[8].imshow(moving_np, cmap="gray", vmin=0, vmax=1)
        axes[8].imshow(np.ma.masked_where(m_gt == 0, m_gt), cmap="tab10", alpha=0.5, vmin=0, vmax=4)
        axes[8].set_title("Moving Seg")

        axes[9].imshow(fixed_np, cmap="gray", vmin=0, vmax=1)
        axes[9].imshow(np.ma.masked_where(f_gt == 0, f_gt), cmap="tab10", alpha=0.5, vmin=0, vmax=4)
        axes[9].set_title("Fixed Seg")

        axes[10].imshow(warped_np, cmap="gray", vmin=0, vmax=1)
        axes[10].imshow(np.ma.masked_where(w_gt == 0, w_gt), cmap="tab10", alpha=0.5, vmin=0, vmax=4)
        axes[10].set_title("Warped Seg")

        axes[11].imshow(fixed_np, cmap="gray", vmin=0, vmax=1)
        for cls_id, ls in [(1, "-"), (2, "--")]:
            if (f_gt == cls_id).any():
                axes[11].contour((f_gt == cls_id).astype(float), levels=[0.5], colors="lime", linewidths=1.5, linestyles=ls)
            if (m_gt == cls_id).any():
                axes[11].contour((m_gt == cls_id).astype(float), levels=[0.5], colors="red", linewidths=1.1, linestyles=ls, alpha=0.75)
            if (w_gt == cls_id).any():
                axes[11].contour((w_gt == cls_id).astype(float), levels=[0.5], colors="cyan", linewidths=1.5, linestyles=ls)
        axes[11].set_title("Contours: Fixed(lime) Moving(red) Warped(cyan)")
    else:
        for i in range(8, 12):
            axes[i].imshow(np.zeros_like(fixed_np), cmap="gray")
            axes[i].set_title("No GT Seg")

    for ax in axes:
        ax.axis("off")

    title = f"{case_name}\n{subtitle}" if subtitle else case_name
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
