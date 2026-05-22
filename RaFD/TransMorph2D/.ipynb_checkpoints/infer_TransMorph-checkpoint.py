import os
import csv
import glob
import argparse

import numpy as np
import matplotlib.pyplot as plt
from natsort import natsorted

import torch
from torch.utils.data import DataLoader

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
from data import datasets
from models.TransMorph import CONFIGS as CONFIGS_TM
import models.TransMorph as TransMorph


# =========================================================
# Metric helpers
# =========================================================
class MetricTracker:
    def __init__(self):
        self.values = []

    def update(self, v):
        if v is None:
            return
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            return
        self.values.append(float(v))

    @property
    def avg(self):
        if len(self.values) == 0:
            return 0.0
        return float(np.mean(self.values))

    @property
    def std(self):
        if len(self.values) == 0:
            return 0.0
        return float(np.std(self.values))

    @property
    def count(self):
        return len(self.values)


def mse_metric(x, y):
    return torch.mean((x - y) ** 2)


def ncc_metric(x, y, eps=1e-6):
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
    """
    u = flow[:, 0]
    v = flow[:, 1]

    du_dx = u[:, 1:, :-1] - u[:, :-1, :-1]
    du_dy = u[:, :-1, 1:] - u[:, :-1, :-1]

    dv_dx = v[:, 1:, :-1] - v[:, :-1, :-1]
    dv_dy = v[:, :-1, 1:] - v[:, :-1, :-1]

    jac_det = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx
    return jac_det


def jacobian_stats(flow):
    jac_det = jacobian_determinant_2d(flow)
    fold_ratio = (jac_det <= 0).float().mean().item()
    jac_mean = jac_det.mean().item()
    jac_std = jac_det.std().item()
    return fold_ratio, jac_mean, jac_std


def _surface_distances(mask1, mask2):
    if not SCIPY_AVAILABLE:
        return None, None

    if mask1.sum() == 0 or mask2.sum() == 0:
        return None, None

    surf1 = mask1 ^ binary_erosion(mask1)
    surf2 = mask2 ^ binary_erosion(mask2)

    if surf1.sum() == 0:
        surf1 = mask1
    if surf2.sum() == 0:
        surf2 = mask2

    dt1 = distance_transform_edt(~surf1)
    dt2 = distance_transform_edt(~surf2)

    d12 = dt2[surf1]
    d21 = dt1[surf2]
    return d12, d21


def hd95_assd_binary(pred, target):
    if not SCIPY_AVAILABLE:
        return np.nan, np.nan

    d12, d21 = _surface_distances(pred, target)
    if d12 is None or d21 is None:
        return np.nan, np.nan

    all_d = np.concatenate([d12, d21], axis=0)
    hd95 = np.percentile(all_d, 95)
    assd = 0.5 * (d12.mean() + d21.mean())
    return float(hd95), float(assd)


def seg_metrics_multiclass(pred, target, num_classes=None, exclude_background=True):
    """
    pred, target: torch tensor [B,1,H,W] or [B,H,W]
    return: dice, hd95, assd
    """
    if pred.dim() == 4 and pred.shape[1] == 1:
        pred = pred[:, 0]
    if target.dim() == 4 and target.shape[1] == 1:
        target = target[:, 0]

    pred = pred.long()
    target = target.long()

    if num_classes is None:
        max_label = int(torch.max(torch.stack([pred.max(), target.max()])).item())
        num_classes = max_label + 1

    start_class = 1 if exclude_background else 0

    dices = []
    hd95s = []
    assds = []

    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()

    for b in range(pred.shape[0]):
        per_dices = []
        per_hd95 = []
        per_assd = []

        for c in range(start_class, num_classes):
            p = (pred[b] == c).float()
            t = (target[b] == c).float()

            inter = (p * t).sum()
            denom = p.sum() + t.sum()
            if denom.item() < 1e-6:
                continue

            dice = (2.0 * inter + 1e-6) / (denom + 1e-6)
            per_dices.append(dice.item())

            p_np = (pred_np[b] == c)
            t_np = (target_np[b] == c)
            hd95, assd = hd95_assd_binary(p_np, t_np)

            if not np.isnan(hd95):
                per_hd95.append(hd95)
            if not np.isnan(assd):
                per_assd.append(assd)

        if len(per_dices) > 0:
            dices.append(np.mean(per_dices))
        if len(per_hd95) > 0:
            hd95s.append(np.mean(per_hd95))
        if len(per_assd) > 0:
            assds.append(np.mean(per_assd))

    dice_mean_val = float(np.mean(dices)) if len(dices) > 0 else np.nan
    hd95_mean_val = float(np.mean(hd95s)) if len(hd95s) > 0 else np.nan
    assd_mean_val = float(np.mean(assds)) if len(assds) > 0 else np.nan

    return dice_mean_val, hd95_mean_val, assd_mean_val


def first_meta(meta_dict, key, default="unknown"):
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


def save_case_figure(save_path, moving, fixed, warped, moving_gt, fixed_gt, warped_gt, case_name):
    moving_np = moving[0, 0].detach().cpu().numpy()
    fixed_np = fixed[0, 0].detach().cpu().numpy()
    warped_np = warped[0, 0].detach().cpu().numpy()

    moving_gt_np = moving_gt[0, 0].detach().cpu().numpy()
    fixed_gt_np = fixed_gt[0, 0].detach().cpu().numpy()
    warped_gt_np = warped_gt[0, 0].detach().cpu().numpy()

    diff_before = np.abs(moving_np - fixed_np)
    diff_after = np.abs(warped_np - fixed_np)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))

    axes[0, 0].imshow(moving_np, cmap="gray")
    axes[0, 0].set_title("Source / Moving")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(fixed_np, cmap="gray")
    axes[0, 1].set_title("Target / Fixed")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(warped_np, cmap="gray")
    axes[0, 2].set_title("Warped Moving")
    axes[0, 2].axis("off")

    axes[0, 3].imshow(diff_before, cmap="hot")
    axes[0, 3].set_title("Abs Diff Before")
    axes[0, 3].axis("off")

    axes[1, 0].imshow(diff_after, cmap="hot")
    axes[1, 0].set_title("Abs Diff After")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(moving_gt_np, cmap="gray")
    axes[1, 1].set_title("Moving GT")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(warped_gt_np, cmap="gray")
    axes[1, 2].set_title("Warped Moving GT")
    axes[1, 2].axis("off")

    axes[1, 3].imshow(fixed_gt_np, cmap="gray")
    axes[1, 3].set_title("Fixed GT")
    axes[1, 3].axis("off")

    plt.suptitle(case_name)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# CSV helpers
# =========================================================
def init_case_csv(csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "case_name",
            "patient_id",

            "ssim_before",
            "ssim_after",
            "delta_ssim",

            "mse_before",
            "mse_after",
            "delta_mse",

            "ncc_before",
            "ncc_after",
            "delta_ncc",

            "dice_before",
            "dice_after",
            "delta_dice",

            "hd95_before",
            "hd95_after",
            "delta_hd95",

            "assd_before",
            "assd_after",
            "delta_assd",

            "flow_abs_mean",
            "flow_abs_max",

            "fold_ratio",
            "jac_mean",
            "jac_std",
        ])


def append_case_csv(csv_path, row):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def write_summary_csv(csv_path, summary_dict):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "std"])
        for k, (m, s) in summary_dict.items():
            writer.writerow([k, m, s])


# =========================================================
# Checkpoint helper
# =========================================================
def load_checkpoint(model, ckpt_dir, ckpt_name=None, device="cpu"):
    if ckpt_name is not None:
        ckpt_path = os.path.join(ckpt_dir, ckpt_name)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    else:
        candidates = []
        candidates.extend(glob.glob(os.path.join(ckpt_dir, "best_ssim.pth.tar")))
        candidates.extend(glob.glob(os.path.join(ckpt_dir, "best_dice.pth.tar")))
        candidates.extend(glob.glob(os.path.join(ckpt_dir, "ep*.pth.tar")))

        candidates = natsorted(list(set(candidates)))
        if len(candidates) == 0:
            raise FileNotFoundError(f"No checkpoint found in: {ckpt_dir}")

        if os.path.exists(os.path.join(ckpt_dir, "best_ssim.pth.tar")):
            ckpt_path = os.path.join(ckpt_dir, "best_ssim.pth.tar")
        else:
            ckpt_path = candidates[-1]

    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    print(f"Loaded checkpoint: {ckpt_path}")
    return ckpt_path


# =========================================================
# Main
# =========================================================
def build_argparser():
    parser = argparse.ArgumentParser("Inference for TransMorph on CAMUS")

    parser.add_argument("--test_dir", type=str, required=True, help="测试集目录或 test_pairs.jsonl")
    parser.add_argument("--exp_dir", type=str, required=True, help="训练得到的 experiments/xxx 目录")
    parser.add_argument("--ckpt_name", type=str, default=None, help="指定 checkpoint 文件名，如 best_ssim.pth.tar")
    parser.add_argument("--model_key", type=str, default="TransMorph", help="CONFIGS_TM 的 key，默认 TransMorph")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--num_classes", type=int, default=None, help="分割类别数；None 表示自动推断")
    parser.add_argument("--save_fig", action="store_true", help="是否保存每个 case 的可视化图")
    parser.add_argument("--max_fig", type=int, default=20, help="最多保存多少个 case 图")
    parser.add_argument("--out_dir", type=str, default="Quantitative_Results_CAMUS", help="输出结果目录")

    return parser


def main():
    args = build_argparser().parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    print("=" * 60)
    print("Start Inference")
    print(f"Device   : {device}")
    print(f"Test dir : {args.test_dir}")
    print(f"Exp dir  : {args.exp_dir}")
    print("=" * 60)

    if SSIM is None:
        raise ImportError("Please install pytorch-msssim first: pip install pytorch-msssim")

    if args.model_key not in CONFIGS_TM:
        raise KeyError(f"{args.model_key} not found in CONFIGS_TM. Available keys: {list(CONFIGS_TM.keys())}")

    config = CONFIGS_TM[args.model_key]
    config.num_classes = args.num_classes

    model = TransMorph.TransMorph(config).to(device)
    load_checkpoint(model, args.exp_dir, args.ckpt_name, device=device)
    model.eval()

    reg_model_nearest = utils.register_model(config.img_size, "nearest").to(device)
    reg_model_bilinear = utils.register_model(config.img_size, "bilinear").to(device)

    test_set = datasets.CAMUSInferDataset(args.test_dir, transforms=None, return_meta=True)
    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False
    )

    ssim_metric = SSIM(data_range=1.0, size_average=True, channel=1)

    case_csv_path = os.path.join(args.out_dir, "case_metrics.csv")
    summary_csv_path = os.path.join(args.out_dir, "summary_metrics.csv")
    fig_dir = os.path.join(args.out_dir, "figures")

    os.makedirs(args.out_dir, exist_ok=True)
    if args.save_fig:
        os.makedirs(fig_dir, exist_ok=True)

    init_case_csv(case_csv_path)

    trackers = {
        "ssim_before": MetricTracker(),
        "ssim_after": MetricTracker(),
        "delta_ssim": MetricTracker(),

        "mse_before": MetricTracker(),
        "mse_after": MetricTracker(),
        "delta_mse": MetricTracker(),

        "ncc_before": MetricTracker(),
        "ncc_after": MetricTracker(),
        "delta_ncc": MetricTracker(),

        "dice_before": MetricTracker(),
        "dice_after": MetricTracker(),
        "delta_dice": MetricTracker(),

        "hd95_before": MetricTracker(),
        "hd95_after": MetricTracker(),
        "delta_hd95": MetricTracker(),

        "assd_before": MetricTracker(),
        "assd_after": MetricTracker(),
        "delta_assd": MetricTracker(),

        "flow_abs_mean": MetricTracker(),
        "flow_abs_max": MetricTracker(),

        "fold_ratio": MetricTracker(),
        "jac_mean": MetricTracker(),
        "jac_std": MetricTracker(),
    }

    saved_fig_count = 0

    with torch.no_grad():
        for idx, data in enumerate(test_loader):
            if len(data) != 5:
                raise ValueError("CAMUSInferDataset(return_meta=True) must return 5 items")

            moving, fixed, moving_gt, fixed_gt, meta = data
            moving = moving.to(device, non_blocking=True)
            fixed = fixed.to(device, non_blocking=True)
            moving_gt = moving_gt.to(device, non_blocking=True)
            fixed_gt = fixed_gt.to(device, non_blocking=True)

            pair_name = first_meta(meta, "pair_name", f"case_{idx:04d}")
            patient_id = first_meta(meta, "patient_id", "unknown")

            # forward: moving -> fixed
            x_in = torch.cat((moving, fixed), dim=1)
            warped_moving, flow = model(x_in)

            warped_moving_gt = reg_model_nearest([moving_gt.float(), flow])

            # image metrics
            ssim_before = ssim_metric(moving, fixed).item()
            ssim_after = ssim_metric(warped_moving, fixed).item()
            delta_ssim = ssim_after - ssim_before

            mse_before = mse_metric(moving, fixed).item()
            mse_after = mse_metric(warped_moving, fixed).item()
            delta_mse = mse_before - mse_after   # improvement

            ncc_before = ncc_metric(moving, fixed).item()
            ncc_after = ncc_metric(warped_moving, fixed).item()
            delta_ncc = ncc_after - ncc_before

            # seg metrics
            has_fg_label = (moving_gt.max() > 0) or (fixed_gt.max() > 0)
            dice_before = np.nan
            dice_after = np.nan
            delta_dice = np.nan

            hd95_before = np.nan
            hd95_after = np.nan
            delta_hd95 = np.nan

            assd_before = np.nan
            assd_after = np.nan
            delta_assd = np.nan

            if has_fg_label:
                moving_gt_int = moving_gt.long()
                fixed_gt_int = fixed_gt.long()
                warped_gt_int = warped_moving_gt.round().long()

                num_classes = args.num_classes
                if num_classes is None:
                    max_label = int(torch.max(torch.stack([moving_gt_int.max(), fixed_gt_int.max()])).item())
                    num_classes = max_label + 1

                dice_before, hd95_before, assd_before = seg_metrics_multiclass(
                    moving_gt_int, fixed_gt_int, num_classes=num_classes, exclude_background=True
                )
                dice_after, hd95_after, assd_after = seg_metrics_multiclass(
                    warped_gt_int, fixed_gt_int, num_classes=num_classes, exclude_background=True
                )

                if not np.isnan(dice_before) and not np.isnan(dice_after):
                    delta_dice = dice_after - dice_before
                if not np.isnan(hd95_before) and not np.isnan(hd95_after):
                    delta_hd95 = hd95_before - hd95_after
                if not np.isnan(assd_before) and not np.isnan(assd_after):
                    delta_assd = assd_before - assd_after

            # deformation metrics
            flow_abs_mean = flow.abs().mean().item()
            flow_abs_max = flow.abs().max().item()
            fold_ratio, jac_mean, jac_std = jacobian_stats(flow)

            # update trackers
            metrics_dict = {
                "ssim_before": ssim_before,
                "ssim_after": ssim_after,
                "delta_ssim": delta_ssim,

                "mse_before": mse_before,
                "mse_after": mse_after,
                "delta_mse": delta_mse,

                "ncc_before": ncc_before,
                "ncc_after": ncc_after,
                "delta_ncc": delta_ncc,

                "dice_before": dice_before,
                "dice_after": dice_after,
                "delta_dice": delta_dice,

                "hd95_before": hd95_before,
                "hd95_after": hd95_after,
                "delta_hd95": delta_hd95,

                "assd_before": assd_before,
                "assd_after": assd_after,
                "delta_assd": delta_assd,

                "flow_abs_mean": flow_abs_mean,
                "flow_abs_max": flow_abs_max,

                "fold_ratio": fold_ratio,
                "jac_mean": jac_mean,
                "jac_std": jac_std,
            }

            for k, v in metrics_dict.items():
                trackers[k].update(v)

            append_case_csv(case_csv_path, [
                pair_name,
                patient_id,

                ssim_before,
                ssim_after,
                delta_ssim,

                mse_before,
                mse_after,
                delta_mse,

                ncc_before,
                ncc_after,
                delta_ncc,

                dice_before,
                dice_after,
                delta_dice,

                hd95_before,
                hd95_after,
                delta_hd95,

                assd_before,
                assd_after,
                delta_assd,

                flow_abs_mean,
                flow_abs_max,

                fold_ratio,
                jac_mean,
                jac_std,
            ])

            print(
                f"[{idx + 1:04d}/{len(test_loader):04d}] {pair_name} | "
                f"SSIM {ssim_before:.4f}->{ssim_after:.4f} | "
                f"MSE {mse_before:.4f}->{mse_after:.4f} | "
                f"NCC {ncc_before:.4f}->{ncc_after:.4f} | "
                f"Dice {dice_before:.4f}->{dice_after:.4f} | "
                f"HD95 {hd95_before:.4f}->{hd95_after:.4f} | "
                f"ASSD {assd_before:.4f}->{assd_after:.4f} | "
                f"Fold {fold_ratio:.6f}"
            )

            if args.save_fig and saved_fig_count < args.max_fig:
                safe_pair_name = str(pair_name).replace("/", "_").replace("\\", "_")
                fig_path = os.path.join(fig_dir, f"{safe_pair_name}.png")
                save_case_figure(
                    fig_path,
                    moving,
                    fixed,
                    warped_moving,
                    moving_gt,
                    fixed_gt,
                    warped_moving_gt,
                    safe_pair_name
                )
                saved_fig_count += 1

    summary = {
        k: (trackers[k].avg, trackers[k].std) for k in trackers
    }
    write_summary_csv(summary_csv_path, summary)

    print("\n" + "=" * 60)
    print("Inference Finished")
    print(f"Case CSV   : {case_csv_path}")
    print(f"Summary CSV: {summary_csv_path}")
    if args.save_fig:
        print(f"Figures Dir : {fig_dir}")
    print("-" * 60)

    print(f"SSIM : {trackers['ssim_before'].avg:.6f} +- {trackers['ssim_before'].std:.6f}  ->  "
          f"{trackers['ssim_after'].avg:.6f} +- {trackers['ssim_after'].std:.6f}")
    print(f"MSE  : {trackers['mse_before'].avg:.6f} +- {trackers['mse_before'].std:.6f}  ->  "
          f"{trackers['mse_after'].avg:.6f} +- {trackers['mse_after'].std:.6f}")
    print(f"NCC  : {trackers['ncc_before'].avg:.6f} +- {trackers['ncc_before'].std:.6f}  ->  "
          f"{trackers['ncc_after'].avg:.6f} +- {trackers['ncc_after'].std:.6f}")

    print(f"Dice : {trackers['dice_before'].avg:.6f} +- {trackers['dice_before'].std:.6f}  ->  "
          f"{trackers['dice_after'].avg:.6f} +- {trackers['dice_after'].std:.6f}")
    print(f"HD95 : {trackers['hd95_before'].avg:.6f} +- {trackers['hd95_before'].std:.6f}  ->  "
          f"{trackers['hd95_after'].avg:.6f} +- {trackers['hd95_after'].std:.6f}")
    print(f"ASSD : {trackers['assd_before'].avg:.6f} +- {trackers['assd_before'].std:.6f}  ->  "
          f"{trackers['assd_after'].avg:.6f} +- {trackers['assd_after'].std:.6f}")

    print(f"|flow| mean : {trackers['flow_abs_mean'].avg:.6f} +- {trackers['flow_abs_mean'].std:.6f}")
    print(f"|flow| max  : {trackers['flow_abs_max'].avg:.6f} +- {trackers['flow_abs_max'].std:.6f}")
    print(f"fold ratio  : {trackers['fold_ratio'].avg:.6f} +- {trackers['fold_ratio'].std:.6f}")
    print(f"jac mean    : {trackers['jac_mean'].avg:.6f} +- {trackers['jac_mean'].std:.6f}")
    print(f"jac std     : {trackers['jac_std'].avg:.6f} +- {trackers['jac_std'].std:.6f}")
    print("=" * 60)


if __name__ == "__main__":
    GPU_num = torch.cuda.device_count()
    print("Number of GPU:", GPU_num)
    for GPU_idx in range(GPU_num):
        print(f"GPU #{GPU_idx}: {torch.cuda.get_device_name(GPU_idx)}")

    main()