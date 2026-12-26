"""Reusable bidirectional training and evaluation engine shared by train & infer entrypoints."""

import os
import csv
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from .coords import seg_to_onehot
from .data import extract_spacing_hw, meta_first
from .io_utils import adjust_learning_rate, ensure_dir, write_json
from .losses import (
    compute_roi_blended_sim_loss,
    multi_scale_smoothness,
    soft_dice_loss,
)
from .metrics import (
    AverageMeter,
    MetricTracker,
    flow_magnitude,
    get_heart_bg_masks,
    global_ncc_metric,
    inverse_consistency_error,
    jacobian_stats,
    local_ncc_metric,
    mae_metric,
    mse_metric,
    region_mean,
    seg_metrics_multiclass,
)
from .registry import RegistrationAdapter
from .viz import save_registration_figure

try:
    from pytorch_msssim import SSIM
except ImportError:
    SSIM = None


EVAL_METRIC_KEYS = [
    "ssim_before", "ssim_after", "delta_ssim",
    "lncc_before", "lncc_after", "delta_lncc",
    "mse_before", "mse_after", "delta_mse",
    "ncc_before", "ncc_after", "delta_ncc",
    "mae_before", "mae_after", "delta_mae",
    "dice_before", "dice_after", "delta_dice",
    "dice_c1_before", "dice_c1_after",
    "dice_c2_before", "dice_c2_after",
    "hd95_px_before", "hd95_px_after", "delta_hd95_px",
    "assd_px_before", "assd_px_after", "delta_assd_px",
    "hd95_mm_before", "hd95_mm_after", "delta_hd95_mm",
    "assd_mm_before", "assd_mm_after", "delta_assd_mm",
    "disp_abs_mean_px", "disp_max_px", "disp_heart_mean_px", "disp_bg_mean_px", "disp_heart_bg_ratio",
    "fold_ratio", "fold_ratio_heart", "jac_mean", "jac_std", "log_jac_std",
    "ice_px", "ice_heart_px",
]


@dataclass
class TrainStepConfig:
    num_classes: int
    lambda_img: float = 1.0
    lambda_dice: float = 1.5
    lambda_reg: float = 1.0
    lambda_ic: float = 0.1
    lambda_jac: float = 10.0
    train_sim_roi: str = "heart_dilate_sector"
    roi_sim_alpha: float = 0.8
    roi_dilate_kernel: int = 31
    grad_clip: float = 1.0
    amp: bool = True
    lr_schedule: str = "cosine"
    print_freq: int = 50


def train_one_epoch(
    adapter: RegistrationAdapter,
    train_loader,
    optimizer,
    scaler,
    criterion_img,
    criterion_reg,
    criterion_ic,
    criterion_jac,
    cfg: TrainStepConfig,
    device: torch.device,
    epoch: int,
    max_epochs: int,
    init_lr: float,
) -> Dict[str, float]:
    """Run one bidirectional training epoch (moving->fixed and fixed->moving)."""
    adapter.model.train()
    current_lr = adjust_learning_rate(optimizer, epoch, max_epochs, init_lr, schedule=cfg.lr_schedule)

    meters = {
        k: AverageMeter()
        for k in (
            "loss", "sim_loss", "dice_loss", "reg_loss", "ic_loss", "jac_loss",
            "disp_abs_mean_px", "disp_heart_mean_px", "disp_bg_mean_px", "disp_heart_bg_ratio",
        )
    }

    use_amp = bool(cfg.amp and device.type == "cuda")
    use_bf16 = bool(use_amp and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(use_amp and not use_bf16)

    for idx, batch in enumerate(train_loader, start=1):
        moving, fixed, moving_seg, fixed_seg = [t.to(device, non_blocking=True) for t in batch]
        moving, fixed = moving.float(), fixed.float()
        moving_seg, fixed_seg = moving_seg.long(), fixed_seg.long()

        optimizer.zero_grad(set_to_none=True)
        m_oh = seg_to_onehot(moving_seg, cfg.num_classes) if cfg.lambda_dice > 0 else None
        f_oh = seg_to_onehot(fixed_seg, cfg.num_classes) if cfg.lambda_dice > 0 else None

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            # Forward (moving -> fixed)
            out_fwd = adapter.forward(moving, fixed)
            sim_fwd = compute_roi_blended_sim_loss(
                out_fwd.warped, fixed, fixed_seg, criterion_img,
                roi_mode=cfg.train_sim_roi, roi_sim_alpha=cfg.roi_sim_alpha, roi_dilate_kernel=cfg.roi_dilate_kernel,
            )
            reg_fwd = (
                out_fwd.aux["reg_loss"]
                if (adapter.backbone == "diff" and out_fwd.aux.get("reg_loss") is not None)
                else multi_scale_smoothness(out_fwd.disp_px, criterion_reg)
            )
            dice_fwd = (
                soft_dice_loss(adapter.warp_onehot(m_oh, out_fwd.warp_field), f_oh)
                if cfg.lambda_dice > 0 else torch.zeros((), device=device)
            )
            jac_fwd = criterion_jac(out_fwd.disp_px) if cfg.lambda_jac > 0 else torch.zeros((), device=device)

            # Backward (fixed -> moving)
            out_bwd = adapter.forward(fixed, moving)
            sim_bwd = compute_roi_blended_sim_loss(
                out_bwd.warped, moving, moving_seg, criterion_img,
                roi_mode=cfg.train_sim_roi, roi_sim_alpha=cfg.roi_sim_alpha, roi_dilate_kernel=cfg.roi_dilate_kernel,
            )
            reg_bwd = (
                out_bwd.aux["reg_loss"]
                if (adapter.backbone == "diff" and out_bwd.aux.get("reg_loss") is not None)
                else multi_scale_smoothness(out_bwd.disp_px, criterion_reg)
            )
            dice_bwd = (
                soft_dice_loss(adapter.warp_onehot(f_oh, out_bwd.warp_field), m_oh)
                if cfg.lambda_dice > 0 else torch.zeros((), device=device)
            )
            jac_bwd = criterion_jac(out_bwd.disp_px) if cfg.lambda_jac > 0 else torch.zeros((), device=device)

            sim_loss = 0.5 * (sim_fwd + sim_bwd)
            dice_loss = 0.5 * (dice_fwd + dice_bwd)
            reg_loss = 0.5 * (reg_fwd + reg_bwd)
            jac_loss = 0.5 * (jac_fwd + jac_bwd)
            ic_loss = criterion_ic(out_fwd.disp_px, out_bwd.disp_px) if cfg.lambda_ic > 0 else torch.zeros((), device=device)

            loss = (
                cfg.lambda_img * sim_loss
                + cfg.lambda_dice * dice_loss
                + cfg.lambda_reg * reg_loss
                + cfg.lambda_ic * ic_loss
                + cfg.lambda_jac * jac_loss
            )

        if use_scaler:
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), cfg.grad_clip)
            optimizer.step()

        with torch.no_grad():
            mag_f = flow_magnitude(out_fwd.disp_px)
            hf, bf = get_heart_bg_masks(fixed_seg.float())
            mag_b = flow_magnitude(out_bwd.disp_px)
            hb, bb = get_heart_bg_masks(moving_seg.float())

            disp_abs = 0.5 * (out_fwd.disp_px.abs().mean().item() + out_bwd.disp_px.abs().mean().item())
            disp_h = 0.5 * (region_mean(mag_f, hf).item() + region_mean(mag_b, hb).item())
            disp_bg = 0.5 * (region_mean(mag_f, bf).item() + region_mean(mag_b, bb).item())
            ratio = disp_h / max(disp_bg, 1e-6)

        bsz = moving.size(0)
        meters["loss"].update(loss.item(), bsz)
        meters["sim_loss"].update(sim_loss.item(), bsz)
        meters["dice_loss"].update(dice_loss.item(), bsz)
        meters["reg_loss"].update(reg_loss.item(), bsz)
        meters["ic_loss"].update(ic_loss.item(), bsz)
        meters["jac_loss"].update(jac_loss.item(), bsz)
        meters["disp_abs_mean_px"].update(disp_abs, bsz)
        meters["disp_heart_mean_px"].update(disp_h, bsz)
        meters["disp_bg_mean_px"].update(disp_bg, bsz)
        meters["disp_heart_bg_ratio"].update(ratio, bsz)

        if idx % cfg.print_freq == 0 or idx == len(train_loader):
            print(
                f"Epoch [{epoch:04d}/{max_epochs:04d}] Iter [{idx:04d}/{len(train_loader):04d}] "
                f"loss={loss.item():.5f} sim={sim_loss.item():.5f} dice={dice_loss.item():.5f} "
                f"reg={reg_loss.item():.5f} ic={ic_loss.item():.5f} jac={jac_loss.item():.5f} "
                f"|u|={disp_abs:.3f}px H/BG={ratio:.2f}"
            )

    stats = {k: v.avg for k, v in meters.items()}
    stats["lr"] = current_lr
    return stats


def _make_bundle() -> Dict[str, MetricTracker]:
    return {k: MetricTracker() for k in EVAL_METRIC_KEYS}


def _update_bundle(bundle: Dict[str, MetricTracker], values: Dict[str, float]):
    for k in EVAL_METRIC_KEYS:
        if k in values:
            bundle[k].update(values[k])


def _bundle_means(bundle: Dict[str, MetricTracker]) -> Dict[str, float]:
    return {k: bundle[k].avg for k in EVAL_METRIC_KEYS}


def _bundle_full_summary(bundle: Dict[str, MetricTracker]) -> Dict[str, Dict[str, float]]:
    return {k: {"mean": bundle[k].avg, "std": bundle[k].std, "count": bundle[k].count} for k in EVAL_METRIC_KEYS}


@torch.no_grad()
def evaluate_loader(
    adapter: Optional[RegistrationAdapter],
    loader,
    num_classes: int,
    device: torch.device,
    identity: bool = False,
    seg_warp: str = "bilinear_onehot",
    eval_ice: bool = False,
    save_fig_dir: Optional[str] = None,
    max_figs: int = 8,
    one_fig_per_pair_type: bool = False,
    epoch: Optional[int] = None,
    print_examples: int = 4,
) -> Dict[str, object]:
    """
    Single unified evaluator used by BOTH validation during training and final Test inference.
    Guarantees 100% identical warping, absent-class handling, mm spacing, and Jacobian computation.
    """
    if not identity and adapter is not None:
        adapter.model.eval()

    ssim_mod = SSIM(data_range=1.0, size_average=True, channel=1).to(device) if SSIM is not None else None
    overall = _make_bundle()
    by_pair_type: Dict[str, Dict[str, MetricTracker]] = {}
    by_quality: Dict[str, Dict[str, MetricTracker]] = {}
    case_rows: List[List[object]] = []

    if save_fig_dir is not None:
        ensure_dir(save_fig_dir)
    saved_figs = 0
    saved_pair_types = set()

    for idx, batch in enumerate(loader, start=1):
        moving, fixed, moving_gt, fixed_gt, meta = batch
        moving = moving.to(device, non_blocking=True).float()
        fixed = fixed.to(device, non_blocking=True).float()
        moving_gt = moving_gt.to(device, non_blocking=True).long()
        fixed_gt = fixed_gt.to(device, non_blocking=True).long()

        pair_name = str(meta_first(meta, "pair_name", f"case_{idx:04d}"))
        patient_id = str(meta_first(meta, "patient_id", "unknown"))
        pair_type = str(meta_first(meta, "pair_type", "unknown"))
        quality = str(meta_first(meta, "image_quality", "unknown"))
        spacing_hw = extract_spacing_hw(meta)

        if pair_type not in by_pair_type:
            by_pair_type[pair_type] = _make_bundle()
        if quality not in by_quality:
            by_quality[quality] = _make_bundle()

        if identity or adapter is None:
            warped_moving = moving
            warped_gt = moving_gt
            disp_px = torch.zeros((moving.size(0), 2, moving.size(2), moving.size(3)), device=device, dtype=moving.dtype)
            ice_px, ice_heart_px = 0.0, 0.0
        else:
            out = adapter.forward(moving, fixed)
            warped_moving = out.warped
            disp_px = out.disp_px
            warped_gt = adapter.warp_seg(moving_gt, out.warp_field, num_classes=num_classes, method=seg_warp)

            if eval_ice:
                out_bwd = adapter.forward(fixed, moving)
                heart_m, _ = get_heart_bg_masks(fixed_gt.float())
                ice_px, ice_heart_px = inverse_consistency_error(disp_px, out_bwd.disp_px, roi_mask=heart_m)
            else:
                ice_px, ice_heart_px = float("nan"), float("nan")

        ssim_b = ssim_mod(moving, fixed).item() if ssim_mod is not None else float("nan")
        ssim_a = ssim_mod(warped_moving, fixed).item() if ssim_mod is not None else float("nan")
        lncc_b = local_ncc_metric(moving, fixed).item()
        lncc_a = local_ncc_metric(warped_moving, fixed).item()
        mse_b = mse_metric(moving, fixed).item()
        mse_a = mse_metric(warped_moving, fixed).item()
        ncc_b = global_ncc_metric(moving, fixed).item()
        ncc_a = global_ncc_metric(warped_moving, fixed).item()
        mae_b = mae_metric(moving, fixed).item()
        mae_a = mae_metric(warped_moving, fixed).item()

        has_fg = bool((moving_gt.max() > 0) or (fixed_gt.max() > 0))
        if has_fg:
            sb = seg_metrics_multiclass(moving_gt, fixed_gt, num_classes=num_classes, spacing_hw=spacing_hw)
            sa = seg_metrics_multiclass(warped_gt, fixed_gt, num_classes=num_classes, spacing_hw=spacing_hw)
        else:
            empty = {"dice": float("nan"), "hd95_px": float("nan"), "assd_px": float("nan"), "hd95_mm": float("nan"), "assd_mm": float("nan"), "per_class_dice": {}}
            sb, sa = empty, empty

        heart_mask, bg_mask = get_heart_bg_masks(fixed_gt.float())
        mag = flow_magnitude(disp_px)
        disp_h = region_mean(mag, heart_mask).item()
        disp_bg = region_mean(mag, bg_mask).item()
        jstats = jacobian_stats(disp_px, roi_mask=heart_mask)

        vals = {
            "ssim_before": ssim_b, "ssim_after": ssim_a, "delta_ssim": ssim_a - ssim_b,
            "lncc_before": lncc_b, "lncc_after": lncc_a, "delta_lncc": lncc_a - lncc_b,
            "mse_before": mse_b, "mse_after": mse_a, "delta_mse": mse_b - mse_a,
            "ncc_before": ncc_b, "ncc_after": ncc_a, "delta_ncc": ncc_a - ncc_b,
            "mae_before": mae_b, "mae_after": mae_a, "delta_mae": mae_b - mae_a,
            "dice_before": sb["dice"], "dice_after": sa["dice"], "delta_dice": sa["dice"] - sb["dice"],
            "dice_c1_before": sb["per_class_dice"].get(1, float("nan")),
            "dice_c1_after": sa["per_class_dice"].get(1, float("nan")),
            "dice_c2_before": sb["per_class_dice"].get(2, float("nan")),
            "dice_c2_after": sa["per_class_dice"].get(2, float("nan")),
            "hd95_px_before": sb["hd95_px"], "hd95_px_after": sa["hd95_px"], "delta_hd95_px": sb["hd95_px"] - sa["hd95_px"],
            "assd_px_before": sb["assd_px"], "assd_px_after": sa["assd_px"], "delta_assd_px": sb["assd_px"] - sa["assd_px"],
            "hd95_mm_before": sb["hd95_mm"], "hd95_mm_after": sa["hd95_mm"], "delta_hd95_mm": sb["hd95_mm"] - sa["hd95_mm"],
            "assd_mm_before": sb["assd_mm"], "assd_mm_after": sa["assd_mm"], "delta_assd_mm": sb["assd_mm"] - sa["assd_mm"],
            "disp_abs_mean_px": float(disp_px.abs().mean().item()),
            "disp_max_px": float(disp_px.abs().max().item()),
            "disp_heart_mean_px": disp_h,
            "disp_bg_mean_px": disp_bg,
            "disp_heart_bg_ratio": disp_h / max(disp_bg, 1e-6),
            "fold_ratio": jstats["fold_ratio"],
            "fold_ratio_heart": jstats["fold_ratio_heart"],
            "jac_mean": jstats["jac_mean"],
            "jac_std": jstats["jac_std"],
            "log_jac_std": jstats["log_jac_std"],
            "ice_px": ice_px,
            "ice_heart_px": ice_heart_px,
        }

        _update_bundle(overall, vals)
        _update_bundle(by_pair_type[pair_type], vals)
        _update_bundle(by_quality[quality], vals)
        case_rows.append([pair_name, patient_id, pair_type, quality] + [vals[k] for k in EVAL_METRIC_KEYS])

        if print_examples > 0 and (idx <= print_examples or idx == len(loader)):
            print(
                f"  [Eval {idx:03d}] {pair_name} ({pair_type}) | "
                f"Dice {vals['dice_before']:.4f}->{vals['dice_after']:.4f} "
                f"HD95(mm) {vals['hd95_mm_before']:.2f}->{vals['hd95_mm_after']:.2f} "
                f"SSIM {ssim_b:.4f}->{ssim_a:.4f} Fold={jstats['fold_ratio']*100:.3f}%"
            )

        if save_fig_dir is not None:
            want_fig = (
                (pair_type not in saved_pair_types)
                if one_fig_per_pair_type
                else (saved_figs < max_figs)
            )
            if want_fig:
                safe_name = pair_name.replace("/", "_").replace("\\", "_")
                if one_fig_per_pair_type:
                    target_dir = os.path.join(save_fig_dir, pair_type)
                    ensure_dir(target_dir)
                    fname = f"epoch_{epoch:04d}_{safe_name}.png" if epoch is not None else f"{safe_name}.png"
                else:
                    target_dir = save_fig_dir
                    fname = f"{safe_name}.png"

                sub = (
                    f"Dice {vals['dice_before']:.4f}->{vals['dice_after']:.4f} "
                    f"(LV={vals['dice_c1_after']:.3f}, Myo={vals['dice_c2_after']:.3f}) | "
                    f"HD95(mm) {vals['hd95_mm_before']:.2f}->{vals['hd95_mm_after']:.2f} | "
                    f"SSIM {ssim_b:.4f}->{ssim_a:.4f} | Fold {jstats['fold_ratio']*100:.3f}%"
                )
                save_registration_figure(
                    save_path=os.path.join(target_dir, fname),
                    moving=moving, fixed=fixed, warped=warped_moving,
                    moving_gt=moving_gt if has_fg else None,
                    fixed_gt=fixed_gt if has_fg else None,
                    warped_gt=warped_gt if has_fg else None,
                    disp_px=disp_px,
                    case_name=f"{pair_name} [{pair_type} | {quality}]",
                    subtitle=sub,
                )
                saved_figs += 1
                saved_pair_types.add(pair_type)

    return {
        "overall": _bundle_means(overall),
        "overall_full": _bundle_full_summary(overall),
        "by_pair_type": {k: _bundle_means(v) for k, v in by_pair_type.items()},
        "by_pair_type_full": {k: _bundle_full_summary(v) for k, v in by_pair_type.items()},
        "by_quality_full": {k: _bundle_full_summary(v) for k, v in by_quality.items()},
        "case_cols": ["pair_name", "patient_id", "pair_type", "image_quality"] + EVAL_METRIC_KEYS,
        "case_rows": case_rows,
        "bundles": {"overall": overall, "by_pair_type": by_pair_type, "by_quality": by_quality},
    }


def export_eval_report(out_dir: str, eval_res: Dict[str, object], meta: Dict[str, object]):
    """Write case_metrics.csv, summary_metrics.csv, grouped CSVs, and summary.json."""
    ensure_dir(out_dir)

    with open(os.path.join(out_dir, "case_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(eval_res["case_cols"])
        w.writerows(eval_res["case_rows"])

    with open(os.path.join(out_dir, "summary_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std", "count"])
        for k, st in eval_res["overall_full"].items():
            w.writerow([k, st["mean"], st["std"], st["count"]])

    def _write_group(fname: str, group_col: str, grouped):
        cols = [
            group_col, "count",
            "dice_before", "dice_after", "delta_dice",
            "dice_c1_after", "dice_c2_after",
            "hd95_mm_before", "hd95_mm_after", "delta_hd95_mm",
            "assd_mm_before", "assd_mm_after", "delta_assd_mm",
            "ssim_before", "ssim_after", "delta_ssim",
            "lncc_before", "lncc_after", "delta_lncc",
            "disp_abs_mean_px", "disp_heart_bg_ratio",
            "fold_ratio", "fold_ratio_heart", "ice_px", "ice_heart_px",
        ]
        with open(os.path.join(out_dir, fname), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for gname in sorted(grouped.keys()):
                b = grouped[gname]
                w.writerow([gname, b["ssim_after"].count] + [b[c].avg for c in cols[2:]])

    _write_group("summary_by_pair_type.csv", "pair_type", eval_res["bundles"]["by_pair_type"])
    _write_group("summary_by_quality.csv", "image_quality", eval_res["bundles"]["by_quality"])

    payload = dict(meta)
    payload["overall"] = eval_res["overall_full"]
    payload["by_pair_type"] = eval_res["by_pair_type_full"]
    payload["by_quality"] = eval_res["by_quality_full"]
    write_json(os.path.join(out_dir, "summary.json"), payload)
