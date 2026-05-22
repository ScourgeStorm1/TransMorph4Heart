import os
import sys
import csv
import glob
import json
import random
import argparse
from typing import Dict, Any, Optional

import numpy as np
import matplotlib.pyplot as plt
from natsort import natsorted

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

try:
    from pytorch_msssim import SSIM
except ImportError:
    SSIM = None

try:
    from scipy.ndimage import binary_erosion, distance_transform_edt
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

import utils
from data.datasets import CAMUSInferDataset

# =========================================================
# ROI / masked similarity helpers
# =========================================================
def binary_dilate_mask(mask: torch.Tensor, kernel_size: int = 31) -> torch.Tensor:
    """
    mask: [B,1,H,W], 0/1
    return dilated mask [B,1,H,W]
    """
    if kernel_size <= 1:
        return (mask > 0).float()
    pad = kernel_size // 2
    return (F.max_pool2d((mask > 0).float(), kernel_size=kernel_size, stride=1, padding=pad) > 0).float()

def multi_scale_smoothness(flow, grad_loss_fn, scales=(1.0, 0.5), weights=(1.0, 0.5)):
    """
    flow: [B, 2, H, W]
    grad_loss_fn: e.g. Grad2dLoss
    scales: resolution scales
    weights: per-scale weight
    """
    assert len(scales) == len(weights)

    total = 0.0
    for s, w in zip(scales, weights):
        if s == 1.0:
            f = flow
        else:
            f = torch.nn.functional.interpolate(
                flow, scale_factor=s, mode="bilinear", align_corners=True
            ) * s  # scale displacement

        total += w * grad_loss_fn(f)

    return total


def get_sector_mask_from_img(img: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    img: [B,1,H,W]
    return:
        sector mask [B,1,H,W]
    assumption:
        ultrasound fan outside is close to 0
    """
    return (img.abs() > eps).float()


def build_sim_roi_mask(
    target_img: torch.Tensor,
    target_seg: torch.Tensor,
    roi_mode: str = "heart_dilate",
    dilate_kernel: int = 31,
) -> torch.Tensor:
    """
    target_img: [B,1,H,W]
    target_seg: [B,1,H,W] or [B,H,W]

    roi_mode:
        - none
        - sector
        - heart
        - heart_dilate
        - heart_sector
        - heart_dilate_sector
    """
    if target_seg.dim() == 3:
        target_seg = target_seg.unsqueeze(1)
    elif target_seg.dim() != 4:
        raise ValueError(f"Unsupported target_seg shape: {tuple(target_seg.shape)}")

    sector_mask = get_sector_mask_from_img(target_img)
    heart_mask = (target_seg > 0).float()
    heart_dilate_mask = binary_dilate_mask(heart_mask, kernel_size=dilate_kernel)

    roi_mode = roi_mode.lower()

    if roi_mode == "none":
        return torch.ones_like(sector_mask)
    elif roi_mode == "sector":
        return sector_mask
    elif roi_mode == "heart":
        return heart_mask
    elif roi_mode == "heart_dilate":
        return heart_dilate_mask
    elif roi_mode == "heart_sector":
        return heart_mask * sector_mask
    elif roi_mode == "heart_dilate_sector":
        return heart_dilate_mask * sector_mask
    else:
        raise ValueError(f"Unsupported roi_mode: {roi_mode}")


def bbox_from_mask_2d(mask_2d: torch.Tensor):
    """
    mask_2d: [H,W] bool/float tensor
    return:
        y0, y1, x0, x1 (inclusive bounds converted to python slice style end-exclusive)
        if empty -> None
    """
    idx = torch.nonzero(mask_2d > 0, as_tuple=False)
    if idx.numel() == 0:
        return None
    y0 = int(idx[:, 0].min().item())
    y1 = int(idx[:, 0].max().item()) + 1
    x0 = int(idx[:, 1].min().item())
    x1 = int(idx[:, 1].max().item()) + 1
    return y0, y1, x0, x1


def expand_bbox(y0, y1, x0, x1, H, W, min_size: int = 64, pad: int = 8):
    """
    expand bbox with minimum spatial size for stable SSIM / NCC
    """
    y0 = max(0, y0 - pad)
    y1 = min(H, y1 + pad)
    x0 = max(0, x0 - pad)
    x1 = min(W, x1 + pad)

    h = y1 - y0
    w = x1 - x0

    if h < min_size:
        extra = min_size - h
        top = extra // 2
        bot = extra - top
        y0 = max(0, y0 - top)
        y1 = min(H, y1 + bot)

    if w < min_size:
        extra = min_size - w
        left = extra // 2
        right = extra - left
        x0 = max(0, x0 - left)
        x1 = min(W, x1 + right)

    # if still not enough because touching boundary
    if (y1 - y0) < min_size:
        y0 = max(0, min(H - min_size, y0))
        y1 = min(H, y0 + min_size)
    if (x1 - x0) < min_size:
        x0 = max(0, min(W - min_size, x0))
        x1 = min(W, x0 + min_size)

    return y0, y1, x0, x1


def compute_roi_similarity_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_mask: torch.Tensor,
    criterion_img,
    fallback_to_full: bool = True,
    min_crop_size: int = 64,
    pad: int = 8,
):
    """
    pred, target, roi_mask: [B,1,H,W]
    compute similarity only inside ROI bounding box (sample-wise), then average.
    This works with SSIM / NCC / MSE without rewriting the criterion itself.
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred / target shape mismatch: {pred.shape} vs {target.shape}")
    if roi_mask.shape != pred.shape:
        raise ValueError(f"roi_mask shape mismatch: {roi_mask.shape} vs {pred.shape}")

    B, C, H, W = pred.shape
    losses = []

    for b in range(B):
        bbox = bbox_from_mask_2d(roi_mask[b, 0])
        if bbox is None:
            if fallback_to_full:
                losses.append(criterion_img(pred[b:b+1], target[b:b+1]))
            continue

        y0, y1, x0, x1 = expand_bbox(*bbox, H=H, W=W, min_size=min_crop_size, pad=pad)

        pred_crop = pred[b:b+1, :, y0:y1, x0:x1]
        target_crop = target[b:b+1, :, y0:y1, x0:x1]

        losses.append(criterion_img(pred_crop, target_crop))

    if len(losses) == 0:
        return criterion_img(pred, target)

    return torch.stack(losses).mean()


def compute_train_sim_loss(
    warped: torch.Tensor,
    target_img: torch.Tensor,
    target_seg: torch.Tensor,
    criterion_img,
    roi_mode: str = "heart_dilate_sector",
    roi_sim_alpha: float = 0.8,
    roi_dilate_kernel: int = 31,
    min_crop_size: int = 64,
    crop_pad: int = 8,
):
    """
    blended similarity:
        sim = (1-alpha) * full_image_loss + alpha * roi_loss

    Why:
      - full image term keeps global consistency
      - ROI term prevents background-dominated collapse
    """
    full_loss = criterion_img(warped, target_img)

    if roi_mode == "none" or roi_sim_alpha <= 0:
        return full_loss

    roi_mask = build_sim_roi_mask(
        target_img=target_img,
        target_seg=target_seg,
        roi_mode=roi_mode,
        dilate_kernel=roi_dilate_kernel,
    )

    roi_loss = compute_roi_similarity_loss(
        pred=warped,
        target=target_img,
        roi_mask=roi_mask,
        criterion_img=criterion_img,
        fallback_to_full=True,
        min_crop_size=min_crop_size,
        pad=crop_pad,
    )

    alpha = float(np.clip(roi_sim_alpha, 0.0, 1.0))
    return (1.0 - alpha) * full_loss + alpha * roi_loss


# =========================================================
# Logger
# =========================================================
class Logger:
    """同时输出到终端和日志文件。"""

    def __init__(self, save_dir: str):
        self.terminal = sys.stdout
        os.makedirs(save_dir, exist_ok=True)
        self.log = open(os.path.join(save_dir, "logfile.log"), "a", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        try:
            self.log.close()
        except Exception:
            pass


# =========================================================
# Basic utils
# =========================================================
class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, val: float, n: int = 1):
        self.val = float(val)
        self.sum += float(val) * int(n)
        self.count += int(n)
        self.avg = self.sum / max(self.count, 1)


def set_seed(seed: int = 42, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        cudnn.deterministic = True
        cudnn.benchmark = False
    else:
        cudnn.deterministic = False
        cudnn.benchmark = True


def adjust_learning_rate(optimizer, epoch, max_epochs, init_lr, power=0.6):
    lr = init_lr * np.power(1 - epoch / max_epochs, power)
    lr = max(lr, 1e-8)
    for param_group in optimizer.param_groups:
        param_group["lr"] = round(float(lr), 8)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def meta_first(meta_dict, key, default="unknown"):
    if meta_dict is None:
        return default
    if key not in meta_dict:
        return default
    value = meta_dict[key]
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return default
        return value[0]
    return value


# =========================================================
# CSV logger
# =========================================================
def init_csv_logger(csv_path: str):
    ensure_dir(os.path.dirname(csv_path))
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",

                "train_loss",
                "train_sim_loss",
                "train_dice_loss",
                "train_grad_loss",
                "train_smooth_loss",
                "train_flow_abs_mean",
                "train_flow_heart_mean",
                "train_flow_bg_mean",
                "train_flow_heart_bg_ratio",

                "val_dice_before",
                "val_dice_after",
                "val_dice_gain",

                "val_hd95_before",
                "val_hd95_after",
                "val_assd_before",
                "val_assd_after",

                "val_ssim_before",
                "val_ssim_after",
                "val_ssim_gain",

                "val_mse_before",
                "val_mse_after",
                "val_mse_gain",

                "val_ncc_before",
                "val_ncc_after",
                "val_ncc_gain",

                "val_abs_before",
                "val_abs_after",
                "val_abs_gain",

                "val_flow_mean",
                "val_flow_abs_mean",
                "val_flow_max",
                "val_flow_heart_mean",
                "val_flow_bg_mean",
                "val_flow_heart_bg_ratio",

                "val_fold_ratio",
                "val_jac_mean",
                "val_jac_std",

                "lr",
            ])


def append_csv_logger(csv_path: str, row):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def build_epoch_log_row(epoch, train_stats, val_stats, current_lr):
    """
    每个 epoch 统一输出一整行：
    - train 字段始终有值
    - val 字段如果这一轮没做验证，则写 np.nan
    """
    val_stats = val_stats or {}

    return [
        int(epoch),

        float(train_stats.get("loss", np.nan)),
        float(train_stats.get("sim_loss", np.nan)),
        float(train_stats.get("dice_loss", np.nan)),
        float(train_stats.get("grad_loss", np.nan)),
        float(train_stats.get("smooth_loss", np.nan)),
        float(train_stats.get("flow_abs_mean", np.nan)),
        float(train_stats.get("flow_heart_mean", np.nan)),
        float(train_stats.get("flow_bg_mean", np.nan)),
        float(train_stats.get("flow_heart_bg_ratio", np.nan)),

        float(val_stats.get("dice_before", np.nan)),
        float(val_stats.get("dice_after", np.nan)),
        float(val_stats.get("dice_gain", np.nan)),

        float(val_stats.get("hd95_before", np.nan)),
        float(val_stats.get("hd95_after", np.nan)),
        float(val_stats.get("assd_before", np.nan)),
        float(val_stats.get("assd_after", np.nan)),

        float(val_stats.get("ssim_before", np.nan)),
        float(val_stats.get("ssim_after", np.nan)),
        float(val_stats.get("ssim_gain", np.nan)),

        float(val_stats.get("mse_before", np.nan)),
        float(val_stats.get("mse_after", np.nan)),
        float(val_stats.get("mse_gain", np.nan)),

        float(val_stats.get("ncc_before", np.nan)),
        float(val_stats.get("ncc_after", np.nan)),
        float(val_stats.get("ncc_gain", np.nan)),

        float(val_stats.get("abs_before", np.nan)),
        float(val_stats.get("abs_after", np.nan)),
        float(val_stats.get("abs_gain", np.nan)),

        float(val_stats.get("flow_mean", np.nan)),
        float(val_stats.get("flow_abs_mean", np.nan)),
        float(val_stats.get("flow_max", np.nan)),
        float(val_stats.get("flow_heart_mean", np.nan)),
        float(val_stats.get("flow_bg_mean", np.nan)),
        float(val_stats.get("flow_heart_bg_ratio", np.nan)),

        float(val_stats.get("fold_ratio", np.nan)),
        float(val_stats.get("jac_mean", np.nan)),
        float(val_stats.get("jac_std", np.nan)),

        float(current_lr),
    ]


# =========================================================
# Pair-type CSV logger
# =========================================================
def init_pair_type_csv_logger(csv_path: str):
    ensure_dir(os.path.dirname(csv_path))
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "pair_type",

                "dice_before",
                "dice_after",
                "dice_gain",

                "hd95_before",
                "hd95_after",
                "assd_before",
                "assd_after",

                "ssim_before",
                "ssim_after",
                "ssim_gain",

                "mse_before",
                "mse_after",
                "mse_gain",

                "ncc_before",
                "ncc_after",
                "ncc_gain",

                "abs_before",
                "abs_after",
                "abs_gain",

                "flow_mean",
                "flow_abs_mean",
                "flow_max",
                "flow_heart_mean",
                "flow_bg_mean",
                "flow_heart_bg_ratio",

                "fold_ratio",
                "jac_mean",
                "jac_std",
            ])


def append_pair_type_csv_logger(csv_path: str, epoch: int, pair_type: str, stats: Dict[str, float]):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            int(epoch),
            str(pair_type),

            float(stats.get("dice_before", np.nan)),
            float(stats.get("dice_after", np.nan)),
            float(stats.get("dice_gain", np.nan)),

            float(stats.get("hd95_before", np.nan)),
            float(stats.get("hd95_after", np.nan)),
            float(stats.get("assd_before", np.nan)),
            float(stats.get("assd_after", np.nan)),

            float(stats.get("ssim_before", np.nan)),
            float(stats.get("ssim_after", np.nan)),
            float(stats.get("ssim_gain", np.nan)),

            float(stats.get("mse_before", np.nan)),
            float(stats.get("mse_after", np.nan)),
            float(stats.get("mse_gain", np.nan)),

            float(stats.get("ncc_before", np.nan)),
            float(stats.get("ncc_after", np.nan)),
            float(stats.get("ncc_gain", np.nan)),

            float(stats.get("abs_before", np.nan)),
            float(stats.get("abs_after", np.nan)),
            float(stats.get("abs_gain", np.nan)),

            float(stats.get("flow_mean", np.nan)),
            float(stats.get("flow_abs_mean", np.nan)),
            float(stats.get("flow_max", np.nan)),
            float(stats.get("flow_heart_mean", np.nan)),
            float(stats.get("flow_bg_mean", np.nan)),
            float(stats.get("flow_heart_bg_ratio", np.nan)),

            float(stats.get("fold_ratio", np.nan)),
            float(stats.get("jac_mean", np.nan)),
            float(stats.get("jac_std", np.nan)),
        ])


# =========================================================
# Losses
# =========================================================
class Grad2dLoss(nn.Module):
    def __init__(self, penalty: str = "l2"):
        super().__init__()
        if penalty not in ["l1", "l2"]:
            raise ValueError(f"Unsupported penalty: {penalty}")
        self.penalty = penalty

    def forward(self, flow):
        dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]
        dx = flow[:, :, :, 1:] - flow[:, :, :, :-1]

        if self.penalty == "l1":
            dx = dx.abs()
            dy = dy.abs()
        else:
            dx = dx.pow(2)
            dy = dy.pow(2)

        return 0.5 * (dx.mean() + dy.mean())


def build_similarity_loss(name: str, device: torch.device):
    """
    return:
        metric_module_or_none, loss_fn
    """
    name = name.lower()
    if name == "ssim":
        if SSIM is None:
            raise ImportError(
                "pytorch_msssim is required when --sim_loss ssim. "
                "Please install pytorch_msssim."
            )
        ssim_metric = SSIM(data_range=1.0, size_average=True, channel=1).to(device)

        def sim_loss(x, y):
            return 1.0 - ssim_metric(x, y)

        return ssim_metric, sim_loss

    elif name == "mse":
        def sim_loss(x, y):
            return torch.mean((x - y) ** 2)

        return None, sim_loss

    elif name == "ncc":
        def sim_loss(x, y):
            return 1.0 - ncc_metric(x, y)

        return None, sim_loss

    else:
        raise ValueError(f"Unsupported sim loss: {name}")


# =========================================================
# Seg / Dice helpers
# =========================================================
def seg_to_onehot(seg: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    seg:
        [B,1,H,W] or [B,H,W]
    return:
        [B,C,H,W]
    """
    if seg.dim() == 4 and seg.shape[1] == 1:
        seg = seg[:, 0]
    elif seg.dim() != 3:
        raise ValueError(f"Unsupported seg shape: {tuple(seg.shape)}")

    seg = seg.long()
    onehot = F.one_hot(seg, num_classes=num_classes)   # [B,H,W,C]
    onehot = onehot.permute(0, 3, 1, 2).float()        # [B,C,H,W]
    return onehot


def soft_dice_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    exclude_background: bool = True,
) -> torch.Tensor:
    """
    pred, target: [B,C,H,W]
    """
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape}, target {target.shape}")

    if exclude_background and pred.shape[1] > 1:
        pred = pred[:, 1:]
        target = target[:, 1:]

    dims = (0, 2, 3)
    inter = (pred * target).sum(dim=dims)
    denom = pred.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return dice.mean()


def soft_dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    exclude_background: bool = True,
) -> torch.Tensor:
    return 1.0 - soft_dice_score(pred, target, eps=eps, exclude_background=exclude_background)


def dice_mean(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: Optional[int] = None,
    exclude_background: bool = True,
    eps: float = 1e-6,
) -> float:
    """
    pred:   [B,1,H,W] or [B,H,W]
    target: [B,1,H,W] or [B,H,W]
    """
    if pred.dim() == 4 and pred.shape[1] == 1:
        pred = pred[:, 0]
    if target.dim() == 4 and target.shape[1] == 1:
        target = target[:, 0]

    pred = pred.long()
    target = target.long()

    if num_classes is None:
        num_classes = int(max(pred.max().item(), target.max().item()) + 1)

    start_cls = 1 if exclude_background else 0
    dices = []

    for c in range(start_cls, num_classes):
        p = (pred == c).float()
        t = (target == c).float()
        inter = (p * t).sum(dim=(1, 2))
        denom = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
        d = (2.0 * inter + eps) / (denom + eps)
        dices.append(d)

    if len(dices) == 0:
        return 1.0

    dices = torch.stack(dices, dim=0)  # [C,B]
    return float(dices.mean().item())


# =========================================================
# Image / registration metrics
# =========================================================
def mse_metric(x, y):
    return torch.mean((x - y) ** 2)


def ncc_metric(x, y, eps=1e-6):
    """
    x, y: [B,1,H,W]
    """
    x = x - x.mean(dim=(2, 3), keepdim=True)
    y = y - y.mean(dim=(2, 3), keepdim=True)

    num = (x * y).mean(dim=(2, 3))
    den = torch.sqrt((x ** 2).mean(dim=(2, 3)) * (y ** 2).mean(dim=(2, 3)) + eps)
    ncc = num / (den + eps)
    return ncc.mean()


def jacobian_determinant_2d(flow):
    """
    flow: [B,2,H,W]
    return: [B,H-1,W-1]

    NOTE:
    We use discrete forward differences on the first/second spatial dimensions.
    """
    u = flow[:, 0]
    v = flow[:, 1]

    du_dh = u[:, 1:, :-1] - u[:, :-1, :-1]
    du_dw = u[:, :-1, 1:] - u[:, :-1, :-1]

    dv_dh = v[:, 1:, :-1] - v[:, :-1, :-1]
    dv_dw = v[:, :-1, 1:] - v[:, :-1, :-1]

    jac_det = (1.0 + du_dh) * (1.0 + dv_dw) - du_dw * dv_dh
    return jac_det


def jacobian_stats(flow):
    jac_det = jacobian_determinant_2d(flow)
    fold_ratio = (jac_det <= 0).float().mean().item()
    jac_mean = jac_det.mean().item()
    jac_std = jac_det.std().item()
    return fold_ratio, jac_mean, jac_std


def flow_magnitude(flow):
    """
    flow: [B,2,H,W]
    return: [B,1,H,W]
    """
    return torch.sqrt((flow ** 2).sum(dim=1, keepdim=True) + 1e-8)


def get_heart_bg_masks(seg):
    """
    seg:
        [B,1,H,W] label map
        or [B,C,H,W] one-hot
    return:
        heart_mask [B,1,H,W]
        bg_mask    [B,1,H,W]
    """
    if seg.dim() != 4:
        raise ValueError(f"Unsupported seg shape: {tuple(seg.shape)}")

    if seg.shape[1] == 1:
        heart = (seg > 0).float()
    else:
        # assume ch0 is background
        heart = seg[:, 1:].sum(dim=1, keepdim=True).clamp(0, 1)

    bg = 1.0 - heart
    return heart, bg


def region_mean(x, mask, eps=1e-6):
    """
    x, mask: [B,1,H,W]
    """
    num = (x * mask).sum(dim=(1, 2, 3))
    den = mask.sum(dim=(1, 2, 3)).clamp_min(eps)
    return (num / den).mean()


# =========================================================
# Surface metrics
# =========================================================
def _surface_distances(mask1, mask2):
    """
    mask1, mask2: numpy bool arrays [H,W]
    """
    if not SCIPY_AVAILABLE:
        return None, None

    s1 = mask1.astype(bool)
    s2 = mask2.astype(bool)

    if s1.sum() == 0 and s2.sum() == 0:
        return np.array([0.0]), np.array([0.0])

    if s1.sum() == 0 or s2.sum() == 0:
        return None, None

    surf1 = np.logical_xor(s1, binary_erosion(s1))
    surf2 = np.logical_xor(s2, binary_erosion(s2))

    dt1 = distance_transform_edt(~surf1)
    dt2 = distance_transform_edt(~surf2)

    d12 = dt2[surf1]
    d21 = dt1[surf2]
    return d12, d21


def hd95_assd_binary(pred, target):
    """
    pred, target: numpy bool arrays [H,W]
    """
    if not SCIPY_AVAILABLE:
        return np.nan, np.nan

    d12, d21 = _surface_distances(pred, target)
    if d12 is None or d21 is None:
        return np.nan, np.nan

    all_d = np.concatenate([d12, d21])
    hd95 = float(np.percentile(all_d, 95))
    assd = float(all_d.mean())
    return hd95, assd


def seg_metrics_multiclass(pred, target, num_classes=None, exclude_background=True):
    """
    pred, target:
        torch tensor [B,1,H,W] or [B,H,W]
    return batch mean:
        dice, hd95, assd
    """
    if pred.dim() == 4 and pred.shape[1] == 1:
        pred = pred[:, 0]
    if target.dim() == 4 and target.shape[1] == 1:
        target = target[:, 0]

    pred = pred.detach().cpu().numpy().astype(np.int32)
    target = target.detach().cpu().numpy().astype(np.int32)

    if num_classes is None:
        num_classes = int(max(pred.max(), target.max()) + 1)

    dices = []
    hd95s = []
    assds = []

    start_cls = 1 if exclude_background else 0

    for b in range(pred.shape[0]):
        case_dice = []
        case_hd95 = []
        case_assd = []

        for c in range(start_cls, num_classes):
            pb = pred[b] == c
            tb = target[b] == c

            inter = (pb & tb).sum()
            denom = pb.sum() + tb.sum()
            d = float((2.0 * inter + 1e-6) / (denom + 1e-6))
            case_dice.append(d)

            hd95, assd = hd95_assd_binary(pb, tb)
            case_hd95.append(hd95)
            case_assd.append(assd)

        dices.append(np.nanmean(case_dice) if len(case_dice) > 0 else np.nan)
        hd95s.append(np.nanmean(case_hd95) if len(case_hd95) > 0 else np.nan)
        assds.append(np.nanmean(case_assd) if len(case_assd) > 0 else np.nan)

    return float(np.nanmean(dices)), float(np.nanmean(hd95s)), float(np.nanmean(assds))


# =========================================================
# Validation metric helpers
# =========================================================
VAL_METRIC_KEYS = [
    "dice_before",
    "dice_after",
    "hd95_before",
    "hd95_after",
    "assd_before",
    "assd_after",
    "ssim_before",
    "ssim_after",
    "mse_before",
    "mse_after",
    "ncc_before",
    "ncc_after",
    "abs_before",
    "abs_after",
    "flow_mean",
    "flow_abs_mean",
    "flow_max",
    "flow_heart_mean",
    "flow_bg_mean",
    "flow_heart_bg_ratio",
    "fold_ratio",
    "jac_mean",
    "jac_std",
]


def make_val_meters():
    return {k: AverageMeter() for k in VAL_METRIC_KEYS}


def update_val_meters(meters, values: Dict[str, float], n: int):
    for k in VAL_METRIC_KEYS:
        if k in values:
            meters[k].update(values[k], n)


def finalize_val_meters(meters):
    results = {k: v.avg for k, v in meters.items()}
    results["dice_gain"] = results["dice_after"] - results["dice_before"]
    results["ssim_gain"] = results["ssim_after"] - results["ssim_before"]
    results["mse_gain"] = results["mse_before"] - results["mse_after"]
    results["ncc_gain"] = results["ncc_after"] - results["ncc_before"]
    results["abs_gain"] = results["abs_before"] - results["abs_after"]
    return results


# =========================================================
# Visualization
# =========================================================
def to_np_img(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().float().numpy()
    x = np.asarray(x)
    if x.ndim == 3:
        x = x[0]
    return x


def save_validation_figure(
    save_path: str,
    moving: torch.Tensor,
    fixed: torch.Tensor,
    warped: torch.Tensor,
    moving_gt: torch.Tensor,
    fixed_gt: torch.Tensor,
    warped_gt: torch.Tensor,
    flow: torch.Tensor,
    case_name: str,
    disp_field: Optional[torch.Tensor] = None,
):
    """
    保存：
    1) moving / fixed / warped
    2) abs before / after
    3) flow magnitude / quiver
    4) disp_field magnitude / quiver (optional)
    5) moving_seg / fixed_seg / warped_seg
    6) contour overlay
    """
    moving_np = to_np_img(moving[0])
    fixed_np = to_np_img(fixed[0])
    warped_np = to_np_img(warped[0])

    moving_gt_np = to_np_img(moving_gt[0])
    fixed_gt_np = to_np_img(fixed_gt[0])
    warped_gt_np = to_np_img(warped_gt[0])

    flow_np = flow[0].detach().cpu().float().numpy()  # [2,H,W]
    flow_mag_np = np.sqrt((flow_np ** 2).sum(axis=0) + 1e-8)

    if disp_field is not None:
        disp_np = disp_field[0].detach().cpu().float().numpy()
        disp_mag_np = np.sqrt((disp_np ** 2).sum(axis=0) + 1e-8)
    else:
        disp_np = None
        disp_mag_np = None

    diff_before = np.abs(moving_np - fixed_np)
    diff_after = np.abs(warped_np - fixed_np)

    h, w = flow_mag_np.shape
    yy, xx = np.mgrid[0:h, 0:w]
    step = max(8, min(h, w) // 20)

    # 4x4 figure
    fig, axes = plt.subplots(4, 4, figsize=(20, 17))
    axes = axes.flatten()

    # row 1
    axes[0].imshow(moving_np, cmap="gray")
    axes[0].set_title("Moving")

    axes[1].imshow(fixed_np, cmap="gray")
    axes[1].set_title("Fixed")

    axes[2].imshow(warped_np, cmap="gray")
    axes[2].set_title("Warped Moving")

    im3 = axes[3].imshow(diff_before, cmap="hot")
    axes[3].set_title("|Moving - Fixed|")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    # row 2
    im4 = axes[4].imshow(diff_after, cmap="hot")
    axes[4].set_title("|Warped - Fixed|")
    plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04)

    axes[5].imshow(fixed_np, cmap="gray")
    im5 = axes[5].imshow(flow_mag_np, cmap="jet", alpha=0.6)
    axes[5].set_title("Flow Magnitude")
    plt.colorbar(im5, ax=axes[5], fraction=0.046, pad=0.04)

    axes[6].imshow(fixed_np, cmap="gray")
    axes[6].quiver(
        xx[::step, ::step], yy[::step, ::step],
        flow_np[0, ::step, ::step], flow_np[1, ::step, ::step],
        color="yellow",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.002,
    )
    axes[6].invert_yaxis()
    axes[6].set_title("Flow Quiver")

    if disp_mag_np is not None:
        axes[7].imshow(fixed_np, cmap="gray")
        im7 = axes[7].imshow(disp_mag_np, cmap="jet", alpha=0.6)
        axes[7].set_title("Disp Magnitude")
        plt.colorbar(im7, ax=axes[7], fraction=0.046, pad=0.04)
    else:
        axes[7].imshow(np.zeros_like(fixed_np), cmap="gray")
        axes[7].set_title("Disp Magnitude (N/A)")

    # row 3
    if disp_np is not None:
        axes[8].imshow(fixed_np, cmap="gray")
        axes[8].quiver(
            xx[::step, ::step], yy[::step, ::step],
            disp_np[0, ::step, ::step], disp_np[1, ::step, ::step],
            color="cyan",
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.002,
        )
        axes[8].invert_yaxis()
        axes[8].set_title("Disp Quiver")
    else:
        axes[8].imshow(np.zeros_like(fixed_np), cmap="gray")
        axes[8].set_title("Disp Quiver (N/A)")

    axes[9].imshow(moving_gt_np, cmap="tab20")
    axes[9].set_title("Moving Seg")

    axes[10].imshow(fixed_gt_np, cmap="tab20")
    axes[10].set_title("Fixed Seg")

    axes[11].imshow(warped_gt_np, cmap="tab20")
    axes[11].set_title("Warped Seg")

    # row 4
    axes[12].imshow(fixed_np, cmap="gray")
    axes[12].contour(fixed_gt_np > 0, levels=[0.5], colors="lime", linewidths=1.5)
    axes[12].contour(moving_gt_np > 0, levels=[0.5], colors="red", linewidths=1.5)
    axes[12].set_title("Fixed(green) vs Moving(red)")

    axes[13].imshow(fixed_np, cmap="gray")
    axes[13].contour(fixed_gt_np > 0, levels=[0.5], colors="lime", linewidths=1.5)
    axes[13].contour(warped_gt_np > 0, levels=[0.5], colors="cyan", linewidths=1.5)
    axes[13].set_title("Fixed(green) vs Warped(cyan)")

    # extra diagnostic: ROI / background visual hint
    sector_mask = (fixed_np > 1e-6).astype(np.float32)
    heart_mask = (fixed_gt_np > 0).astype(np.float32)

    axes[14].imshow(sector_mask, cmap="gray")
    axes[14].set_title("Sector Mask")

    axes[15].imshow(heart_mask, cmap="gray")
    axes[15].set_title("Heart Mask")

    for ax in axes:
        ax.axis("off")

    plt.suptitle(case_name)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

# =========================================================
# Checkpoint
# =========================================================
def save_history_checkpoint(state, save_dir, filename, max_model_num=4):
    ensure_dir(save_dir)
    save_path = os.path.join(save_dir, filename)
    torch.save(state, save_path)

    ckpt_files = natsorted(glob.glob(os.path.join(save_dir, "ep*.pth.tar")))
    if len(ckpt_files) > max_model_num:
        for ck in ckpt_files[:-max_model_num]:
            try:
                os.remove(ck)
            except OSError:
                pass


def save_best_checkpoint(state, save_dir, filename):
    ensure_dir(save_dir)
    torch.save(state, os.path.join(save_dir, filename))


def load_latest_checkpoint_if_needed(model, optimizer, ckpt_dir, device):
    ckpt_files = natsorted(glob.glob(os.path.join(ckpt_dir, "ep*.pth.tar")))
    if len(ckpt_files) == 0:
        print("No checkpoint found, start from scratch.")
        return 0, -1e9, -1e9

    ckpt_path = ckpt_files[-1]
    print(f"Resume from latest checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)

    model.load_state_dict(ckpt["state_dict"])
    optimizer.load_state_dict(ckpt["optimizer"])

    start_epoch = int(ckpt.get("epoch", 0))
    best_ssim_after = float(ckpt.get("best_ssim_after", -1e9))
    best_dice_after = float(ckpt.get("best_dice_after", -1e9))
    return start_epoch, best_ssim_after, best_dice_after


# =========================================================
# Backbone builder / unified forward / unified warp
# =========================================================
def build_model_and_warpers(args, device):
    """
    return:
        model, config, reg_model_nearest, reg_model_bilinear, backbone_api
    backbone_api in {"basic", "diff"}
    """
    if args.backbone == "basic":
        from models.TransMorph import CONFIGS as CONFIGS_TM
        import models.TransMorph as TM

        config = CONFIGS_TM["TransMorph"]
        if hasattr(config, "img_size"):
            config.img_size = tuple(args.img_size)

        model = TM.TransMorph(config).to(device)

        reg_model_bilinear = utils.register_model(config.img_size, "bilinear").to(device)
        reg_model_nearest = utils.register_model(config.img_size, "nearest").to(device)

        backbone_api = "basic"

    elif args.backbone == "diff":
        from models.TransMorph_diff import TransMorphDiff, Bilinear
        from models.TransMorph_diff import CONFIGS as CONFIGS_TM

        config = CONFIGS_TM["TransMorphDiff"]
        if hasattr(config, "img_size"):
            config.img_size = tuple(args.img_size)

        model = TransMorphDiff(config).to(device)

        reg_model_bilinear = Bilinear(zero_boundary=True, mode="bilinear").to(device)
        reg_model_nearest = Bilinear(zero_boundary=True, mode="nearest").to(device)

        backbone_api = "diff"

    else:
        raise ValueError(f"Unsupported backbone: {args.backbone}")

    return model, config, reg_model_nearest, reg_model_bilinear, backbone_api


def forward_registration(model, moving, fixed, backbone: str, criterion_img=None, criterion_reg=None):
    """
    Unified forward wrapper.

    For basic:
        input  = cat([moving, fixed], dim=1)
        output = warped, flow
        losses = externally computed

    For diff:
        input  = (moving, fixed)
        output = warped, flow, disp_field (preferred)
        losses = model.get_sim_loss(), model.scale_reg_loss()

    return:
        warped, flow, aux
    """
    if backbone == "basic":
        x_in = torch.cat((moving, fixed), dim=1)
        out = model(x_in)
        if isinstance(out, (list, tuple)) and len(out) == 2:
            warped, flow = out
        else:
            raise ValueError("Basic TransMorph model must return (warped, flow).")
        aux = {}
        return warped, flow, aux

    elif backbone == "diff":
        out = model((moving, fixed))
        if isinstance(out, (list, tuple)):
            if len(out) == 3:
                warped, flow, disp_field = out
            elif len(out) == 2:
                warped, flow = out
                disp_field = flow
            else:
                raise ValueError("TransMorphDiff output must be length 2 or 3.")
        else:
            raise ValueError("TransMorphDiff output must be tuple/list.")

        aux = {"disp_field": disp_field}

        if hasattr(model, "get_sim_loss"):
            aux["sim_loss"] = model.get_sim_loss()
        elif criterion_img is not None:
            aux["sim_loss"] = criterion_img(warped, fixed)
        else:
            raise ValueError("Diff model has no get_sim_loss() and no criterion_img fallback is provided.")

        if hasattr(model, "scale_reg_loss"):
            aux["reg_loss"] = model.scale_reg_loss()
        elif criterion_reg is not None:
            aux["reg_loss"] = criterion_reg(flow)
        else:
            raise ValueError("Diff model has no scale_reg_loss() and no criterion_reg fallback is provided.")

        return warped, flow, aux

    else:
        raise ValueError(f"Unsupported backbone: {backbone}")


def warp_tensor(reg_model, src, flow, backbone: str):
    """
    Unify warper call:
    - basic: reg_model([src, flow])
    - diff : reg_model(src, flow)
    """
    if backbone == "basic":
        return reg_model([src, flow])
    elif backbone == "diff":
        return reg_model(src, flow)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")


# =========================================================
# Dataset sanity check
# =========================================================
def sanity_check_dataset(train_set, val_set, config):
    print("\n========== Dataset Sanity Check ==========")

    train_sample = train_set[0]
    if not isinstance(train_sample, (list, tuple)) or len(train_sample) != 4:
        raise ValueError("训练集必须返回 (moving, fixed, moving_seg, fixed_seg)")

    moving, fixed, moving_seg, fixed_seg = train_sample
    print("Train sample:")
    print("  moving     shape:", tuple(moving.shape), "dtype:", moving.dtype)
    print("  fixed      shape:", tuple(fixed.shape), "dtype:", fixed.dtype)
    print("  moving_seg shape:", tuple(moving_seg.shape), "dtype:", moving_seg.dtype)
    print("  fixed_seg  shape:", tuple(fixed_seg.shape), "dtype:", fixed_seg.dtype)

    if moving.dim() != 3 or fixed.dim() != 3 or moving_seg.dim() != 3 or fixed_seg.dim() != 3:
        raise ValueError("训练集输出必须是 [1, H, W]")

    if tuple(moving.shape[-2:]) != tuple(config.img_size):
        raise ValueError(
            f"训练集图像尺寸 {tuple(moving.shape[-2:])} 与模型 config.img_size {tuple(config.img_size)} 不一致"
        )

    val_sample = val_set[0]
    if not isinstance(val_sample, (list, tuple)) or len(val_sample) != 5:
        raise ValueError("验证集必须返回 (moving, fixed, moving_gt, fixed_gt, meta)")

    moving, fixed, moving_gt, fixed_gt, meta = val_sample
    print("Val sample:")
    print("  moving    shape:", tuple(moving.shape), "dtype:", moving.dtype)
    print("  fixed     shape:", tuple(fixed.shape), "dtype:", fixed.dtype)
    print("  moving_gt shape:", tuple(moving_gt.shape), "dtype:", moving_gt.dtype)
    print("  fixed_gt  shape:", tuple(fixed_gt.shape), "dtype:", fixed_gt.dtype)

    if tuple(moving.shape[-2:]) != tuple(config.img_size):
        raise ValueError(
            f"验证集图像尺寸 {tuple(moving.shape[-2:])} 与模型 config.img_size {tuple(config.img_size)} 不一致"
        )

    print("Dataset sanity check passed.")
    print("==========================================\n")


# =========================================================
# Training / Validation
# =========================================================
def train_one_epoch(
    model,
    train_loader,
    optimizer,
    criterion_img,
    criterion_reg,
    reg_model_bilinear,
    weights,
    num_classes,
    device,
    epoch,
    max_epoch,
    init_lr,
    backbone="basic",
    args=None,
    print_freq=50,
):
    """
    total_loss =
        lambda_img  * sim_loss
      + lambda_dice * dice_loss
      + lambda_reg  * reg_loss

    - basic: sim_loss / reg_loss use external criterion
    - diff : reg_loss uses model.scale_reg_loss() if available
    - image similarity is blended global+ROI to avoid background-dominated collapse

    训练时使用双向：
      moving -> fixed
      fixed  -> moving
    """
    model.train()
    adjust_learning_rate(optimizer, epoch, max_epoch, init_lr)

    meters = {
        "loss": AverageMeter(),
        "sim_loss": AverageMeter(),
        "dice_loss": AverageMeter(),
        "grad_loss": AverageMeter(),
        "smooth_loss": AverageMeter(),
        "flow_abs_mean": AverageMeter(),
        "flow_heart_mean": AverageMeter(),
        "flow_bg_mean": AverageMeter(),
        "flow_heart_bg_ratio": AverageMeter(),
    }

    lambda_img, lambda_dice, lambda_reg = weights

    for idx, batch in enumerate(train_loader, start=1):
        if len(batch) != 4:
            raise ValueError("训练 batch 必须为 (moving, fixed, moving_seg, fixed_seg)")

        moving, fixed, moving_seg, fixed_seg = [t.to(device, non_blocking=True) for t in batch]
        moving = moving.float()
        fixed = fixed.float()
        moving_seg = moving_seg.long()
        fixed_seg = fixed_seg.long()

        optimizer.zero_grad()

        moving_seg_oh = seg_to_onehot(moving_seg, num_classes=num_classes)
        fixed_seg_oh = seg_to_onehot(fixed_seg, num_classes=num_classes)

        # --------------------------------------------------
        # forward: moving -> fixed
        # --------------------------------------------------
        warped_moving, flow_fwd, aux_fwd = forward_registration(
            model=model,
            moving=moving,
            fixed=fixed,
            backbone=backbone,
            criterion_img=criterion_img,
            criterion_reg=criterion_reg,
        )

        warped_moving_seg_soft = warp_tensor(
            reg_model_bilinear,
            moving_seg_oh,
            flow_fwd,
            backbone=backbone,
        )

        # ROI-guided image similarity (target=fixed)
        sim_loss_fwd = compute_train_sim_loss(
            warped=warped_moving,
            target_img=fixed,
            target_seg=fixed_seg,
            criterion_img=criterion_img,
            roi_mode=args.train_sim_roi if args is not None else "heart_dilate_sector",
            roi_sim_alpha=args.roi_sim_alpha if args is not None else 0.8,
            roi_dilate_kernel=args.roi_dilate_kernel if args is not None else 31,
            min_crop_size=args.roi_min_crop_size if args is not None else 64,
            crop_pad=args.roi_crop_pad if args is not None else 8,
        )

        if backbone == "diff" and ("reg_loss" in aux_fwd):
            reg_loss_fwd = aux_fwd["reg_loss"]
        else:
            reg_loss_fwd = multi_scale_smoothness(
                flow_fwd,
                grad_loss_fn=criterion_reg,
                scales=(1.0, 0.5, 0.25),
                weights=(1.0, 0.4, 0.2),
            )

        dice_loss_fwd = soft_dice_loss(
            warped_moving_seg_soft,
            fixed_seg_oh,
            exclude_background=True,
        )

        loss_fwd = (
            lambda_img * sim_loss_fwd
            + lambda_dice * dice_loss_fwd
            + lambda_reg * reg_loss_fwd
        )

        # --------------------------------------------------
        # backward: fixed -> moving
        # --------------------------------------------------
        warped_fixed, flow_bwd, aux_bwd = forward_registration(
            model=model,
            moving=fixed,
            fixed=moving,
            backbone=backbone,
            criterion_img=criterion_img,
            criterion_reg=criterion_reg,
        )

        warped_fixed_seg_soft = warp_tensor(
            reg_model_bilinear,
            fixed_seg_oh,
            flow_bwd,
            backbone=backbone,
        )

        # ROI-guided image similarity (target=moving)
        sim_loss_bwd = compute_train_sim_loss(
            warped=warped_fixed,
            target_img=moving,
            target_seg=moving_seg,
            criterion_img=criterion_img,
            roi_mode=args.train_sim_roi if args is not None else "heart_dilate_sector",
            roi_sim_alpha=args.roi_sim_alpha if args is not None else 0.8,
            roi_dilate_kernel=args.roi_dilate_kernel if args is not None else 31,
            min_crop_size=args.roi_min_crop_size if args is not None else 64,
            crop_pad=args.roi_crop_pad if args is not None else 8,
        )

        if backbone == "diff" and ("reg_loss" in aux_bwd):
            reg_loss_bwd = aux_bwd["reg_loss"]
        else:
            reg_loss_bwd = multi_scale_smoothness(
                flow_bwd,
                grad_loss_fn=criterion_reg,
                scales=(1.0, 0.5, 0.25),
                weights=(1.0, 0.4, 0.2),
            )

        dice_loss_bwd = soft_dice_loss(
            warped_fixed_seg_soft,
            moving_seg_oh,
            exclude_background=True,
        )

        loss_bwd = (
            lambda_img * sim_loss_bwd
            + lambda_dice * dice_loss_bwd
            + lambda_reg * reg_loss_bwd
        )

        # --------------------------------------------------
        # total
        # --------------------------------------------------
        loss = 0.5 * (loss_fwd + loss_bwd)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            sim_avg = 0.5 * (sim_loss_fwd.item() + sim_loss_bwd.item())
            dice_avg = 0.5 * (dice_loss_fwd.item() + dice_loss_bwd.item())
            reg_avg = 0.5 * (reg_loss_fwd.item() + reg_loss_bwd.item())

            # 双向 flow 统计
            mag_fwd = flow_magnitude(flow_fwd)
            heart_mask_fwd, bg_mask_fwd = get_heart_bg_masks(fixed_seg.float())
            flow_heart_fwd = region_mean(mag_fwd, heart_mask_fwd).item()
            flow_bg_fwd = region_mean(mag_fwd, bg_mask_fwd).item()

            mag_bwd = flow_magnitude(flow_bwd)
            heart_mask_bwd, bg_mask_bwd = get_heart_bg_masks(moving_seg.float())
            flow_heart_bwd = region_mean(mag_bwd, heart_mask_bwd).item()
            flow_bg_bwd = region_mean(mag_bwd, bg_mask_bwd).item()

            flow_abs_mean = 0.5 * (
                flow_fwd.abs().mean().item() + flow_bwd.abs().mean().item()
            )
            flow_heart = 0.5 * (flow_heart_fwd + flow_heart_bwd)
            flow_bg = 0.5 * (flow_bg_fwd + flow_bg_bwd)
            flow_ratio = flow_heart / max(flow_bg, 1e-6)

        bsz = moving.size(0)
        meters["loss"].update(loss.item(), bsz)
        meters["sim_loss"].update(sim_avg, bsz)
        meters["dice_loss"].update(dice_avg, bsz)
        meters["grad_loss"].update(reg_avg, bsz)
        meters["smooth_loss"].update(reg_avg, bsz)
        meters["flow_abs_mean"].update(flow_abs_mean, bsz)
        meters["flow_heart_mean"].update(flow_heart, bsz)
        meters["flow_bg_mean"].update(flow_bg, bsz)
        meters["flow_heart_bg_ratio"].update(flow_ratio, bsz)

        if idx % print_freq == 0 or idx == len(train_loader):
            print(
                f"Epoch [{epoch:04d}/{max_epoch:04d}] "
                f"Iter [{idx:04d}/{len(train_loader):04d}] "
                f"loss={loss.item():.6f} "
                f"sim={sim_avg:.6f} "
                f"dice={dice_avg:.6f} "
                f"reg={reg_avg:.6f} "
                f"flowAbsMean={flow_abs_mean:.4f} "
                f"heart={flow_heart:.4f} "
                f"bg={flow_bg:.4f} "
                f"heart/bg={flow_ratio:.3f}"
            )

    return {k: v.avg for k, v in meters.items()}

@torch.no_grad()
def validate(
    model,
    val_loader,
    reg_model_nearest,
    reg_model_bilinear,
    ssim_metric,
    args,
    device,
    save_example_dir=None,
    epoch=None,
    print_example=True,
):
    model.eval()

    if args.val_by_pair_type and args.val_batch_size != 1:
        raise ValueError("When --val_by_pair_type is enabled, please use --val_batch_size 1.")

    overall_meters = make_val_meters()
    pair_type_meters = {}

    if save_example_dir is not None:
        ensure_dir(save_example_dir)

    saved_pair_type_examples = set()

    for batch_idx, batch in enumerate(val_loader, start=1):
        if len(batch) != 5:
            raise ValueError("验证 batch 必须为 (moving, fixed, moving_gt, fixed_gt, meta)")

        moving, fixed, moving_gt, fixed_gt, meta = batch
        moving = moving.to(device, non_blocking=True).float()
        fixed = fixed.to(device, non_blocking=True).float()
        moving_gt = moving_gt.to(device, non_blocking=True).long()
        fixed_gt = fixed_gt.to(device, non_blocking=True).long()

        patient_id = meta_first(meta, "patient_id", "unknown")
        pair_name = meta_first(meta, "pair_name", f"case_{batch_idx:03d}")
        pair_type = meta_first(meta, "pair_type", "unknown")

        if pair_type not in pair_type_meters:
            pair_type_meters[pair_type] = make_val_meters()

        # moving -> fixed
        warped_moving, flow, aux = forward_registration(
            model=model,
            moving=moving,
            fixed=fixed,
            backbone=args.backbone,
        )

        moving_gt_oh = seg_to_onehot(moving_gt, args.num_classes)
        warped_gt_soft = warp_tensor(
            reg_model_bilinear,
            moving_gt_oh,
            flow,
            backbone=args.backbone,
        )
        warped_gt = torch.argmax(warped_gt_soft, dim=1, keepdim=True).long()

        # segmentation metrics
        dice_before = dice_mean(
            moving_gt, fixed_gt,
            num_classes=args.num_classes,
            exclude_background=True
        )
        dice_after = dice_mean(
            warped_gt, fixed_gt,
            num_classes=args.num_classes,
            exclude_background=True
        )

        _, hd95_before, assd_before = seg_metrics_multiclass(
            moving_gt, fixed_gt,
            num_classes=args.num_classes,
            exclude_background=True
        )
        _, hd95_after, assd_after = seg_metrics_multiclass(
            warped_gt, fixed_gt,
            num_classes=args.num_classes,
            exclude_background=True
        )

        # image metrics: keep full-image stats for comparability
        if ssim_metric is not None:
            ssim_before = ssim_metric(moving, fixed).item()
            ssim_after = ssim_metric(warped_moving, fixed).item()
        else:
            ssim_before = np.nan
            ssim_after = np.nan

        mse_before = mse_metric(moving, fixed).item()
        mse_after = mse_metric(warped_moving, fixed).item()

        ncc_before = ncc_metric(moving, fixed).item()
        ncc_after = ncc_metric(warped_moving, fixed).item()

        abs_before = torch.abs(moving - fixed).mean().item()
        abs_after = torch.abs(warped_moving - fixed).mean().item()

        # flow metrics
        flow_mean = flow.mean().item()
        flow_abs_mean = flow.abs().mean().item()
        flow_max = flow.abs().max().item()

        mag = flow_magnitude(flow)
        heart_mask, bg_mask = get_heart_bg_masks(fixed_gt.float())
        flow_heart = region_mean(mag, heart_mask).item()
        flow_bg = region_mean(mag, bg_mask).item()
        flow_ratio = flow_heart / max(flow_bg, 1e-6)

        jac_source = aux.get("disp_field", flow)
        fold_ratio, jac_mean, jac_std = jacobian_stats(jac_source)

        case_metrics = {
            "dice_before": dice_before,
            "dice_after": dice_after,
            "hd95_before": hd95_before,
            "hd95_after": hd95_after,
            "assd_before": assd_before,
            "assd_after": assd_after,
            "ssim_before": ssim_before,
            "ssim_after": ssim_after,
            "mse_before": mse_before,
            "mse_after": mse_after,
            "ncc_before": ncc_before,
            "ncc_after": ncc_after,
            "abs_before": abs_before,
            "abs_after": abs_after,
            "flow_mean": flow_mean,
            "flow_abs_mean": flow_abs_mean,
            "flow_max": flow_max,
            "flow_heart_mean": flow_heart,
            "flow_bg_mean": flow_bg,
            "flow_heart_bg_ratio": flow_ratio,
            "fold_ratio": fold_ratio,
            "jac_mean": jac_mean,
            "jac_std": jac_std,
        }

        bsz = moving.size(0)
        update_val_meters(overall_meters, case_metrics, bsz)
        update_val_meters(pair_type_meters[pair_type], case_metrics, bsz)

        if print_example and (batch_idx <= 5 or batch_idx == len(val_loader)):
            print(
                f"  [Val case {batch_idx:03d}] "
                f"patient={patient_id}, pair={pair_name}, type={pair_type} | "
                f"Dice {dice_before:.4f}->{dice_after:.4f}, "
                f"HD95 {hd95_before:.3f}->{hd95_after:.3f}, "
                f"ASSD {assd_before:.3f}->{assd_after:.3f}, "
                f"SSIM {ssim_before:.4f}->{ssim_after:.4f}, "
                f"ABS {abs_before:.5f}->{abs_after:.5f}, "
                f"FlowAbsMean {flow_abs_mean:.4f}, "
                f"Heart/BG {flow_ratio:.3f}, "
                f"Fold {fold_ratio:.4f}"
            )

        if save_example_dir is not None and pair_type not in saved_pair_type_examples:
            pair_dir = os.path.join(save_example_dir, pair_type)
            ensure_dir(pair_dir)

            save_name = (
                f"epoch_{epoch:04d}_{patient_id}_{pair_name}.png"
                if epoch is not None
                else f"{patient_id}_{pair_name}.png"
            )
            save_path = os.path.join(pair_dir, save_name)

            disp_vis = aux.get("disp_field", None) if args.debug_show_disp else None

            save_validation_figure(
                save_path=save_path,
                moving=moving,
                fixed=fixed,
                warped=warped_moving,
                moving_gt=moving_gt,
                fixed_gt=fixed_gt,
                warped_gt=warped_gt,
                flow=flow,
                case_name=f"{patient_id}_{pair_name}_{pair_type}",
                disp_field=disp_vis,
            )
            saved_pair_type_examples.add(pair_type)

    overall_results = finalize_val_meters(overall_meters)
    by_pair_type_results = {
        k: finalize_val_meters(v)
        for k, v in pair_type_meters.items()
    }

    return {
        "overall": overall_results,
        "by_pair_type": by_pair_type_results,
    }


# =========================================================
# Arg parser
# =========================================================
def build_argparser():
    parser = argparse.ArgumentParser("Train TransMorph on CAMUS 2D")

    # data
    parser.add_argument("--train_dir", type=str, required=True,
                        help="Training npz folder / glob / jsonl")
    parser.add_argument("--val_dir", type=str, required=True,
                        help="Validation npz folder / glob / jsonl")
    parser.add_argument("--view", type=str, default="4CH", choices=["2CH", "4CH"])
    parser.add_argument("--img_size", type=int, nargs=2, default=[256, 256],
                        help="Input image size: H W")
    parser.add_argument("--num_classes", type=int, default=4,
                        help="Segmentation class number including background")

    # backbone / validation granularity
    parser.add_argument("--backbone", type=str, default="basic",
                        choices=["basic", "diff"],
                        help="Registration backbone: basic TransMorph or TransMorph_diff")
    parser.add_argument("--val_by_pair_type", action="store_true",
                        help="Report validation metrics by pair_type in addition to overall")
    parser.add_argument("--pair_type_order", type=str, nargs="*",
                        default=["ed_to_mid", "mid_to_es", "es_to_ed", "ed_to_es"],
                        help="Printing / logging order of pair types")

    # training
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--val_batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")

    # loss
    parser.add_argument("--sim_loss", type=str, default="ssim",
                        choices=["ssim", "mse", "ncc"])
    parser.add_argument("--lambda_img", type=float, default=1.0)
    parser.add_argument("--lambda_dice", type=float, default=0.3)
    parser.add_argument("--lambda_reg", type=float, default=0.3,
                        help="For diff backbone, start from 0.2~0.4 if you see over-smoothed collapse.")
    parser.add_argument("--grad_penalty", type=str, default="l2",
                        choices=["l1", "l2"])

    # ROI-guided image similarity
    parser.add_argument("--train_sim_roi", type=str, default="heart_dilate_sector",
                        choices=[
                            "none",
                            "sector",
                            "heart",
                            "heart_dilate",
                            "heart_sector",
                            "heart_dilate_sector",
                        ],
                        help="ROI mode for training image similarity loss")
    parser.add_argument("--roi_sim_alpha", type=float, default=0.8,
                        help="Blend factor: sim=(1-alpha)*global + alpha*roi")
    parser.add_argument("--roi_dilate_kernel", type=int, default=31,
                        help="Dilation kernel size for ROI mask")
    parser.add_argument("--roi_min_crop_size", type=int, default=64,
                        help="Minimum crop size used for ROI similarity computation")
    parser.add_argument("--roi_crop_pad", type=int, default=8,
                        help="Padding around ROI bbox")

    # visualization / debug
    parser.add_argument("--debug_show_disp", action="store_true",
                        help="If backbone=diff and disp_field exists, also visualize disp_field magnitude/quiver")

    # save / log
    parser.add_argument("--exp_name", type=str, default="camus_transmorph")
    parser.add_argument("--save_root", type=str, default="experiments")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_freq", type=int, default=10)
    parser.add_argument("--max_keep_ckpt", type=int, default=4)
    parser.add_argument("--tb", action="store_true", help="Enable tensorboard")
    parser.add_argument("--save_examples", action="store_true",
                        help="Save validation visualization images")
    parser.add_argument("--print_freq", type=int, default=50)
    parser.add_argument("--val_interval", type=int, default=10,
                        help="Run validation every N epochs")

    return parser


# =========================================================
# Main
# =========================================================
def main():
    args = build_argparser().parse_args()

    save_dir = os.path.join(args.save_root, args.exp_name)
    ckpt_dir = os.path.join(save_dir, "checkpoints")
    vis_dir = os.path.join(save_dir, "vis")
    csv_path = os.path.join(save_dir, "metrics.csv")
    pair_csv_path = os.path.join(save_dir, "metrics_pair_type.csv")
    tb_dir = os.path.join(save_dir, "tb")

    ensure_dir(save_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)

    logger = Logger(save_dir)
    sys.stdout = logger

    print(json.dumps(vars(args), indent=2, ensure_ascii=False))

    set_seed(args.seed, args.deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ------------------------------
    # Dataset / DataLoader
    # ------------------------------
    train_set = CAMUSInferDataset(
        data_path=args.train_dir,
        transforms=None,
        one_hot_seg=False,
        num_classes=args.num_classes,
        return_meta=False,
    )
    val_set = CAMUSInferDataset(
        data_path=args.val_dir,
        transforms=None,
        one_hot_seg=False,
        num_classes=args.num_classes,
        return_meta=True,
    )

    # ------------------------------
    # Model / config / warpers
    # ------------------------------
    model, config, reg_model_nearest, reg_model_bilinear, backbone_api = build_model_and_warpers(
        args=args,
        device=device,
    )

    sanity_check_dataset(train_set, val_set, config)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )

    print(f"Train set size: {len(train_set)}")
    print(f"Val set size:   {len(val_set)}")
    print(f"Backbone API:   {backbone_api}")

    # ------------------------------
    # Loss / optimizer
    # ------------------------------
    ssim_metric, criterion_img = build_similarity_loss(args.sim_loss, device)
    criterion_reg = Grad2dLoss(penalty=args.grad_penalty).to(device)
    weights = [args.lambda_img, args.lambda_dice, args.lambda_reg]

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        amsgrad=True,
    )

    # ------------------------------
    # Resume
    # ------------------------------
    start_epoch = 0
    best_ssim_after = -1e9
    best_dice_after = -1e9

    if args.resume:
        start_epoch, best_ssim_after, best_dice_after = load_latest_checkpoint_if_needed(
            model=model,
            optimizer=optimizer,
            ckpt_dir=ckpt_dir,
            device=device,
        )

    # ------------------------------
    # Logging
    # ------------------------------
    init_csv_logger(csv_path)
    init_pair_type_csv_logger(pair_csv_path)
    writer = SummaryWriter(log_dir=tb_dir) if args.tb else None

    # ------------------------------
    # Train loop
    # ------------------------------
    last_train_stats = None
    last_val_stats = None

    for epoch in range(start_epoch + 1, args.epochs + 1):
        train_stats = train_one_epoch(
                    model=model,
                    train_loader=train_loader,
                    optimizer=optimizer,
                    criterion_img=criterion_img,
                    criterion_reg=criterion_reg,
                    reg_model_bilinear=reg_model_bilinear,
                    weights=weights,
                    num_classes=args.num_classes,
                    device=device,
                    epoch=epoch,
                    max_epoch=args.epochs,
                    init_lr=args.lr,
                    backbone=args.backbone,
                    args=args,
                    print_freq=args.print_freq,
                )

        last_train_stats = train_stats
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"\n[Epoch {epoch:04d}/{args.epochs:04d}] "
            f"train_loss={train_stats['loss']:.6f} | "
            f"train(sim/dice/reg/smooth)="
            f"{train_stats['sim_loss']:.6f}/"
            f"{train_stats['dice_loss']:.6f}/"
            f"{train_stats['grad_loss']:.6f}/"
            f"{train_stats['smooth_loss']:.6f} | "
            f"flowAbsMean={train_stats['flow_abs_mean']:.4f} | "
            f"Heart/BG={train_stats['flow_heart_bg_ratio']:.3f} | "
            f"lr={current_lr:.8f}"
        )

        if writer is not None:
            for k, v in train_stats.items():
                writer.add_scalar(f"train/{k}", v, epoch)
            writer.add_scalar("train/lr", current_lr, epoch)

        val_stats = None
        do_val = (epoch % args.val_interval == 0) or (epoch == args.epochs)

        if do_val:
            example_dir = os.path.join(vis_dir, f"epoch_{epoch:04d}") if args.save_examples else None

            val_bundle = validate(
                model=model,
                val_loader=val_loader,
                reg_model_nearest=reg_model_nearest,
                reg_model_bilinear=reg_model_bilinear,
                ssim_metric=ssim_metric,
                args=args,
                device=device,
                save_example_dir=example_dir,
                epoch=epoch,
                print_example=True,
            )

            val_stats = val_bundle["overall"]
            val_stats_by_pair = val_bundle["by_pair_type"]
            last_val_stats = val_stats

            print(
                f"[Val @ Epoch {epoch:04d}] "
                f"Dice {val_stats['dice_before']:.4f}->{val_stats['dice_after']:.4f} "
                f"(Δ={val_stats['dice_gain']:.4f}) | "
                f"HD95 {val_stats['hd95_before']:.3f}->{val_stats['hd95_after']:.3f} | "
                f"ASSD {val_stats['assd_before']:.3f}->{val_stats['assd_after']:.3f} | "
                f"SSIM {val_stats['ssim_before']:.4f}->{val_stats['ssim_after']:.4f} "
                f"(Δ={val_stats['ssim_gain']:.4f}) | "
                f"ABS {val_stats['abs_before']:.6f}->{val_stats['abs_after']:.6f} "
                f"(Δ={val_stats['abs_gain']:.6f}) | "
                f"FlowAbsMean {val_stats['flow_abs_mean']:.4f} | "
                f"Heart/BG {val_stats['flow_heart_bg_ratio']:.3f} | "
                f"Fold {val_stats['fold_ratio']:.4f} | "
                f"JacMean {val_stats['jac_mean']:.6f} | "
                f"JacStd {val_stats['jac_std']:.6f}"
            )

            if args.val_by_pair_type:
                print(f"[Val by Pair Type @ Epoch {epoch:04d}]")

                # 按指定顺序先打印
                for pt in args.pair_type_order:
                    if pt not in val_stats_by_pair:
                        continue
                    s = val_stats_by_pair[pt]
                    print(
                        f"  [{pt}] "
                        f"Dice {s['dice_before']:.4f}->{s['dice_after']:.4f} "
                        f"(Δ={s['dice_gain']:.4f}) | "
                        f"HD95 {s['hd95_before']:.3f}->{s['hd95_after']:.3f} | "
                        f"ASSD {s['assd_before']:.3f}->{s['assd_after']:.3f} | "
                        f"SSIM {s['ssim_before']:.4f}->{s['ssim_after']:.4f} "
                        f"(Δ={s['ssim_gain']:.4f}) | "
                        f"ABS {s['abs_before']:.6f}->{s['abs_after']:.6f} "
                        f"(Δ={s['abs_gain']:.6f}) | "
                        f"FlowAbsMean {s['flow_abs_mean']:.4f} | "
                        f"Heart/BG {s['flow_heart_bg_ratio']:.3f} | "
                        f"Fold {s['fold_ratio']:.4f} | "
                        f"JacMean {s['jac_mean']:.6f} | "
                        f"JacStd {s['jac_std']:.6f}"
                    )

                # 再打印剩余未列出的 pair_type
                for pt, s in val_stats_by_pair.items():
                    if pt in args.pair_type_order:
                        continue
                    print(
                        f"  [{pt}] "
                        f"Dice {s['dice_before']:.4f}->{s['dice_after']:.4f} "
                        f"(Δ={s['dice_gain']:.4f}) | "
                        f"HD95 {s['hd95_before']:.3f}->{s['hd95_after']:.3f} | "
                        f"ASSD {s['assd_before']:.3f}->{s['assd_after']:.3f} | "
                        f"SSIM {s['ssim_before']:.4f}->{s['ssim_after']:.4f} "
                        f"(Δ={s['ssim_gain']:.4f}) | "
                        f"ABS {s['abs_before']:.6f}->{s['abs_after']:.6f} "
                        f"(Δ={s['abs_gain']:.6f}) | "
                        f"FlowAbsMean {s['flow_abs_mean']:.4f} | "
                        f"Heart/BG {s['flow_heart_bg_ratio']:.3f} | "
                        f"Fold {s['fold_ratio']:.4f} | "
                        f"JacMean {s['jac_mean']:.6f} | "
                        f"JacStd {s['jac_std']:.6f}"
                    )

            if writer is not None:
                for k, v in val_stats.items():
                    writer.add_scalar(f"val/{k}", v, epoch)

                if args.val_by_pair_type:
                    for pt, stats in val_stats_by_pair.items():
                        for k, v in stats.items():
                            writer.add_scalar(f"val_pair_type/{pt}/{k}", v, epoch)

            if epoch % args.save_freq == 0 or epoch == args.epochs:
                save_history_checkpoint(
                    state={
                        "epoch": epoch,
                        "state_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_ssim_after": best_ssim_after,
                        "best_dice_after": best_dice_after,
                        "args": vars(args),
                    },
                    save_dir=ckpt_dir,
                    filename=f"ep{epoch:04d}.pth.tar",
                    max_model_num=args.max_keep_ckpt,
                )

            if val_stats["ssim_after"] > best_ssim_after:
                best_ssim_after = val_stats["ssim_after"]
                save_best_checkpoint(
                    state={
                        "epoch": epoch,
                        "state_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_ssim_after": best_ssim_after,
                        "best_dice_after": best_dice_after,
                        "args": vars(args),
                    },
                    save_dir=ckpt_dir,
                    filename="best_ssim.pth.tar",
                )

            if val_stats["dice_after"] > best_dice_after:
                best_dice_after = val_stats["dice_after"]
                save_best_checkpoint(
                    state={
                        "epoch": epoch,
                        "state_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_ssim_after": best_ssim_after,
                        "best_dice_after": best_dice_after,
                        "args": vars(args),
                    },
                    save_dir=ckpt_dir,
                    filename="best_dice.pth.tar",
                )

        else:
            if epoch % args.save_freq == 0:
                save_history_checkpoint(
                    state={
                        "epoch": epoch,
                        "state_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_ssim_after": best_ssim_after,
                        "best_dice_after": best_dice_after,
                        "args": vars(args),
                    },
                    save_dir=ckpt_dir,
                    filename=f"ep{epoch:04d}.pth.tar",
                    max_model_num=args.max_keep_ckpt,
                )

        row = build_epoch_log_row(
            epoch=epoch,
            train_stats=train_stats,
            val_stats=val_stats,
            current_lr=current_lr,
        )
        append_csv_logger(csv_path, row)

        if do_val and args.val_by_pair_type:
            for pt, s in val_stats_by_pair.items():
                append_pair_type_csv_logger(pair_csv_path, epoch, pt, s)

    print("\n" + "=" * 80)
    print("Training finished. Final summary:")
    print("-" * 80)

    if last_train_stats is not None:
        print(
            f"[Final Train] "
            f"loss={last_train_stats['loss']:.6f} | "
            f"sim={last_train_stats['sim_loss']:.6f} | "
            f"dice={last_train_stats['dice_loss']:.6f} | "
            f"reg={last_train_stats['grad_loss']:.6f} | "
            f"smooth={last_train_stats['smooth_loss']:.6f} | "
            f"flowAbsMean={last_train_stats['flow_abs_mean']:.4f} | "
            f"heart={last_train_stats['flow_heart_mean']:.4f} | "
            f"bg={last_train_stats['flow_bg_mean']:.4f} | "
            f"heart/bg={last_train_stats['flow_heart_bg_ratio']:.3f}"
        )

    if last_val_stats is not None:
        print(
            f"[Final Val] "
            f"Dice {last_val_stats['dice_before']:.4f}->{last_val_stats['dice_after']:.4f} "
            f"(Δ={last_val_stats['dice_gain']:.4f}) | "
            f"HD95 {last_val_stats['hd95_before']:.3f}->{last_val_stats['hd95_after']:.3f} | "
            f"ASSD {last_val_stats['assd_before']:.3f}->{last_val_stats['assd_after']:.3f} | "
            f"SSIM {last_val_stats['ssim_before']:.4f}->{last_val_stats['ssim_after']:.4f} "
            f"(Δ={last_val_stats['ssim_gain']:.4f}) | "
            f"MSE {last_val_stats['mse_before']:.6f}->{last_val_stats['mse_after']:.6f} "
            f"(Δ={last_val_stats['mse_gain']:.6f}) | "
            f"NCC {last_val_stats['ncc_before']:.6f}->{last_val_stats['ncc_after']:.6f} "
            f"(Δ={last_val_stats['ncc_gain']:.6f}) | "
            f"ABS {last_val_stats['abs_before']:.6f}->{last_val_stats['abs_after']:.6f} "
            f"(Δ={last_val_stats['abs_gain']:.6f}) | "
            f"FlowMean {last_val_stats['flow_mean']:.6f} | "
            f"FlowAbsMean {last_val_stats['flow_abs_mean']:.6f} | "
            f"FlowMax {last_val_stats['flow_max']:.6f} | "
            f"Heart/BG {last_val_stats['flow_heart_bg_ratio']:.3f} | "
            f"Fold {last_val_stats['fold_ratio']:.6f} | "
            f"JacMean {last_val_stats['jac_mean']:.6f} | "
            f"JacStd {last_val_stats['jac_std']:.6f}"
        )
    else:
        print("[Final Val] No validation result was produced.")

    print("=" * 80)

    if writer is not None:
        writer.close()
    logger.close()


if __name__ == "__main__":
    print("Number of GPU:", torch.cuda.device_count())
    for gpu_idx in range(torch.cuda.device_count()):
        print(f"GPU {gpu_idx}: {torch.cuda.get_device_name(gpu_idx)}")
    main()