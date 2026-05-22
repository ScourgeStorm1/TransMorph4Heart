import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


# =========================
# 1) 通用：flow warp
# =========================
def warp_tensor_2d(src, flow, mode="bilinear", padding_mode="border", align_corners=True):
    """
    src:  [B, C, H, W]
    flow: [B, 2, H, W], displacement in PIXELS

    Assumption:
        flow[:, 0, ...] = dx  (x / width direction)
        flow[:, 1, ...] = dy  (y / height direction)

    If your network uses [dy, dx], swap channels before calling.
    """
    B, C, H, W = src.shape
    device = src.device
    dtype = src.dtype

    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij"
    )

    xx = xx.unsqueeze(0).expand(B, -1, -1)
    yy = yy.unsqueeze(0).expand(B, -1, -1)

    dx = flow[:, 0, :, :]
    dy = flow[:, 1, :, :]

    x_new = xx + dx
    y_new = yy + dy

    # normalize to [-1, 1]
    x_norm = 2.0 * (x_new / max(W - 1, 1)) - 1.0
    y_norm = 2.0 * (y_new / max(H - 1, 1)) - 1.0

    grid = torch.stack([x_norm, y_norm], dim=-1)  # [B, H, W, 2]

    warped = F.grid_sample(
        src, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners
    )
    return warped


# =========================
# 2) segmentation one-hot
# =========================
def seg_to_onehot(seg, num_classes):
    """
    seg:
        [B, 1, H, W] with integer labels
        or [B, H, W]
    return:
        [B, C, H, W]
    """
    if seg.ndim == 4 and seg.shape[1] == 1:
        seg = seg[:, 0]
    elif seg.ndim != 3:
        raise ValueError(f"seg shape invalid: {seg.shape}")

    seg = seg.long()
    onehot = F.one_hot(seg, num_classes=num_classes)  # [B, H, W, C]
    onehot = onehot.permute(0, 3, 1, 2).float()      # [B, C, H, W]
    return onehot


# =========================
# 3) soft dice
# =========================
def soft_dice_score(pred, target, eps=1e-6, exclude_background=False):
    """
    pred, target: [B, C, H, W], soft probabilities / one-hot
    return: scalar
    """
    if exclude_background and pred.shape[1] > 1:
        pred = pred[:, 1:]
        target = target[:, 1:]

    dims = (0, 2, 3)
    inter = (pred * target).sum(dims)
    denom = pred.sum(dims) + target.sum(dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return dice.mean()


def soft_dice_loss(pred, target, eps=1e-6, exclude_background=False):
    return 1.0 - soft_dice_score(pred, target, eps=eps, exclude_background=exclude_background)


# =========================
# 4) grad regularization
# =========================
def grad_loss(flow, penalty="l2"):
    """
    flow: [B, 2, H, W]
    """
    dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    dx = flow[:, :, :, 1:] - flow[:, :, :, :-1]

    if penalty == "l1":
        dy = dy.abs()
        dx = dx.abs()
    else:
        dy = dy * dy
        dx = dx * dx

    return 0.5 * (dx.mean() + dy.mean())


# =========================
# 5) flow magnitude
# =========================
def flow_magnitude(flow):
    """
    flow: [B, 2, H, W]
    return: [B, 1, H, W]
    """
    return torch.sqrt((flow ** 2).sum(dim=1, keepdim=True) + 1e-8)


def region_mean(x, mask, eps=1e-6):
    """
    x:    [B, 1, H, W]
    mask: [B, 1, H, W]
    """
    num = (x * mask).sum(dim=(1, 2, 3))
    den = mask.sum(dim=(1, 2, 3)).clamp_min(eps)
    return (num / den).mean()


def get_heart_bg_masks(seg):
    """
    seg can be:
        [B, 1, H, W] label map
        [B, C, H, W] one-hot
    return:
        heart_mask [B,1,H,W], bg_mask [B,1,H,W]
    """
    if seg.ndim != 4:
        raise ValueError(f"seg shape invalid: {seg.shape}")

    if seg.shape[1] == 1:
        heart = (seg > 0).float()
    else:
        # assume channel 0 is background
        if seg.shape[1] > 1:
            heart = seg[:, 1:].sum(dim=1, keepdim=True).clamp(0, 1)
        else:
            heart = (seg > 0).float()

    bg = 1.0 - heart
    return heart, bg


# =========================
# 6) visualization helpers
# =========================
def tensor_to_np_img(x):
    """
    x: [1,H,W] or [H,W] torch tensor / numpy
    return: [H,W]
    """
    if torch.is_tensor(x):
        x = x.detach().cpu().float().numpy()
    x = np.asarray(x)
    if x.ndim == 3:
        x = x[0]
    return x


def save_abs_comparison(moving, fixed, warped, save_path, title="abs comparison"):
    """
    Save:
      moving, fixed, warped, |moving-fixed|, |warped-fixed|
    """
    moving = tensor_to_np_img(moving)
    fixed = tensor_to_np_img(fixed)
    warped = tensor_to_np_img(warped)

    abs_before = np.abs(moving - fixed)
    abs_after = np.abs(warped - fixed)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].imshow(moving, cmap="gray")
    axes[0].set_title("moving")
    axes[1].imshow(fixed, cmap="gray")
    axes[1].set_title("fixed")
    axes[2].imshow(warped, cmap="gray")
    axes[2].set_title("warped")
    axes[3].imshow(abs_before, cmap="hot")
    axes[3].set_title("|moving-fixed|")
    axes[4].imshow(abs_after, cmap="hot")
    axes[4].set_title("|warped-fixed|")

    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_flow_visualization(flow, save_path, bg_img=None, step=12, title="flow"):
    """
    Save magnitude heatmap + quiver
    flow: [2,H,W] or [1,2,H,W]
    bg_img: [H,W] optional
    """
    if torch.is_tensor(flow):
        flow = flow.detach().cpu().float().numpy()
    flow = np.asarray(flow)

    if flow.ndim == 4:
        flow = flow[0]
    assert flow.shape[0] == 2, f"flow shape should be [2,H,W], got {flow.shape}"

    dx = flow[0]
    dy = flow[1]
    mag = np.sqrt(dx ** 2 + dy ** 2)

    H, W = mag.shape
    yy, xx = np.mgrid[0:H, 0:W]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # magnitude
    if bg_img is not None:
        bg_img = tensor_to_np_img(bg_img)
        axes[0].imshow(bg_img, cmap="gray")
        im = axes[0].imshow(mag, cmap="jet", alpha=0.6)
    else:
        im = axes[0].imshow(mag, cmap="jet")
    axes[0].set_title("flow magnitude")
    axes[0].axis("off")
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # quiver
    if bg_img is not None:
        axes[1].imshow(bg_img, cmap="gray")
    axes[1].quiver(
        xx[::step, ::step], yy[::step, ::step],
        dx[::step, ::step], dy[::step, ::step],
        color="yellow", angles="xy", scale_units="xy", scale=1.0, width=0.002
    )
    axes[1].set_title("flow quiver")
    axes[1].invert_yaxis()
    axes[1].axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_seg_contours(moving, fixed, warped_seg, moving_seg, fixed_seg, save_path, title="seg contours"):
    """
    Save contour comparison:
      fixed image as background
      fixed_seg contour, moving_seg contour, warped_seg contour
    """
    moving = tensor_to_np_img(moving)
    fixed = tensor_to_np_img(fixed)
    warped_seg = tensor_to_np_img(warped_seg)
    moving_seg = tensor_to_np_img(moving_seg)
    fixed_seg = tensor_to_np_img(fixed_seg)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(fixed, cmap="gray")
    axes[0].contour(fixed_seg > 0, levels=[0.5], colors="lime", linewidths=1.5)
    axes[0].contour(moving_seg > 0, levels=[0.5], colors="red", linewidths=1.5)
    axes[0].set_title("fixed(green) vs moving(red)")
    axes[0].axis("off")

    axes[1].imshow(fixed, cmap="gray")
    axes[1].contour(fixed_seg > 0, levels=[0.5], colors="lime", linewidths=1.5)
    axes[1].contour(warped_seg > 0, levels=[0.5], colors="cyan", linewidths=1.5)
    axes[1].set_title("fixed(green) vs warped(cyan)")
    axes[1].axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
