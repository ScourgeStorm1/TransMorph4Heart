"""Unified training, evaluation, and gate-map visualization engine for SpeckleCycleDiff.

Exposes:
  - Python API: `ProposedTrainConfig`, `train_proposed(cfg)`, `evaluate_proposed(...)`
  - CLI:        `python -m tm2d.proposed.trainer --mode train|eval|train_eval ...`

Key Guarantees:
  1. ZERO GT-mask leakage in Pure Unsupervised mode (`lambda_dice == 0.0`):
     `moving_seg` and `fixed_seg` are NEVER accessed in any loss when `lambda_dice == 0.0`;
     similarity ROI is strictly coerced to acoustic sector (`target_img > 1e-6`) or `none`.
  2. Strict FP32 arithmetic for coordinate grids, SVF scaling-and-squaring, flow
     composition, `grid_sample`, and losses; BF16 autocast ONLY for Swin/Conv backbone
     (NO FP16 GradScaler!).
  3. 100% identical evaluation metrics & report schema via `tm2d.engine.evaluate_loader`
     and `tm2d.engine.export_eval_report`, plus latency (ms/pair), parameter count,
     and interpretable `gate_maps/` qualitative figures.
"""

import argparse
import copy
import glob
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from natsort import natsorted
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader

from tm2d.coords import SpatialTransformer2d, seg_to_onehot, warp_with_pixel_flow
from tm2d.data import (
    CAMUSInferDataset,
    EchoAugment2D,
    build_balanced_pair_sampler,
    infer_num_classes,
    meta_first,
)
from tm2d.engine import evaluate_loader, export_eval_report
from tm2d.io_utils import (
    TeeLogger,
    adjust_learning_rate,
    append_csv_dict,
    ensure_dir,
    init_csv,
    resolve_checkpoint,
    save_best_checkpoint,
    save_history_checkpoint,
    set_seed,
    write_json,
)
from tm2d.losses import (
    BendingEnergy2d,
    Grad2d,
    InverseConsistencyLoss2d,
    JacobianDetLoss2d,
    compute_roi_blended_sim_loss,
    multi_scale_smoothness,
    soft_dice_loss,
)
from tm2d.metrics import AverageMeter, flow_magnitude, get_heart_bg_masks, region_mean
from tm2d.proposed.losses import (
    PyramidEchoSimLoss,
    SpeckleGateRegLoss,
    TransitiveCycleLoss,
    build_proposed_sim_loss,
    unsupervised_sector_sim_loss,
)
from tm2d.proposed.speckle_diff import (
    ProposedRegistrationAdapter,
    SpeckleCycleDiff,
    build_proposed_adapter,
    compose_flows,
)
from tm2d.proposed.triplet_data import (
    CardiacTripletDataset,
    EchoTripletAugment2D,
    build_balanced_triplet_sampler,
)


PROPOSED_EPOCH_CSV_FIELDS = [
    "epoch",
    "train_loss", "train_sim_loss", "train_coarse_sim_loss", "train_dice_loss",
    "train_reg_loss", "train_ic_loss", "train_jac_loss",
    "train_trans_loss", "train_trans_flow", "train_trans_img", "train_trans_svf_ic", "train_trans_loop",
    "train_gate_reg", "train_gate_mean",
    "train_disp_abs_mean_px", "train_disp_heart_mean_px", "train_disp_bg_mean_px", "train_disp_heart_bg_ratio",
    "val_dice_before", "val_dice_after", "val_delta_dice",
    "val_dice_c1_after", "val_dice_c2_after",
    "val_hd95_mm_before", "val_hd95_mm_after", "val_assd_mm_before", "val_assd_mm_after",
    "val_ssim_before", "val_ssim_after", "val_delta_ssim",
    "val_lncc_before", "val_lncc_after", "val_delta_lncc",
    "val_disp_abs_mean_px", "val_disp_max_px", "val_disp_heart_bg_ratio",
    "val_fold_ratio", "val_fold_ratio_heart", "val_jac_mean", "val_jac_std", "val_log_jac_std",
    "lr", "epoch_sec",
]

PAIR_CSV_FIELDS = [
    "epoch", "pair_type",
    "dice_before", "dice_after", "delta_dice",
    "dice_c1_after", "dice_c2_after",
    "hd95_mm_before", "hd95_mm_after", "assd_mm_before", "assd_mm_after",
    "ssim_before", "ssim_after", "delta_ssim",
    "lncc_before", "lncc_after", "delta_lncc",
    "disp_abs_mean_px", "disp_heart_bg_ratio",
    "fold_ratio", "fold_ratio_heart", "jac_std",
]


@dataclass
class ProposedTrainConfig:
    # Data
    train_dir: str = ""
    val_dir: str = ""
    test_dir: Optional[str] = None
    triplet_manifest: Optional[str] = None
    auto_mine_triplets: bool = True
    img_size: Tuple[int, int] = (256, 256)
    num_classes: int = 0
    aug: bool = True
    cache_ram: bool = True
    balance_pair_types: bool = True
    balance_triplet_types: bool = True

    # Model ablation flags
    backbone_key: str = "TransMorph-Small"
    use_corr_volume: bool = True
    use_multiscale_pyramid: bool = True
    use_dual_band_gate: bool = True
    use_speckle_descriptor: bool = True
    constant_gate_alpha: Optional[float] = None
    use_diffeomorphic_svf: bool = True
    svf_steps: int = 7
    low_band_sigma: float = 1.0
    fine_smooth_sigma: float = 1.25
    high_pass_sigma: float = 0.0
    orthogonal_high_band: bool = False
    max_fine_disp: float = 3.0
    fixed_smooth_sigma: float = 0.0
    post_smooth_disp: bool = True
    half_res_only: bool = False
    use_conv_skip: bool = True
    use_trans_skip: bool = True

    # Similarity & Loss ablation flags
    sim_loss: str = "ssim_lncc_mind"
    w_ssim: Optional[float] = None
    w_lncc: Optional[float] = None
    w_mind: Optional[float] = None
    lncc_wins: Tuple[int, ...] = (11,)
    lncc_scales: Tuple[float, ...] = (1.0, 0.5, 0.25)
    mind_radius: int = 2
    mind_scales: Tuple[float, ...] = (1.0, 0.5, 0.25)
    despeckle_sim_sigma: float = 1.0
    reg_type: str = "bending"
    grad_penalty: str = "l2"

    lambda_img: float = 0.55
    lambda_pyr_l3: float = 0.45
    lambda_pyr_l2: float = 0.50
    lambda_pyr_l1: float = 0.50
    lambda_coarse_sim: float = 0.25
    lambda_svf_inv_sim: float = 0.25
    lambda_dice: float = 0.0
    lambda_reg: float = 0.25
    lambda_ic: float = 0.08
    lambda_jac: float = 5.0
    lambda_trans: float = 0.5
    w_trans_flow: float = 0.30
    w_trans_img: float = 0.50
    w_trans_svf_ic: float = 0.10
    w_trans_loop: float = 0.10
    detach_short: bool = True
    triplet_mode: str = "transitive"  # "transitive" | "extra_pairs_only"
    ema_teacher_decay: float = 0.0  # >0 (e.g. 0.99) enables EMA shadow teacher (Xiao 2026 comparison)
    triplet_freq: int = 1
    triplet_batch_size: int = 0  # 0 => max(batch_size // 2, 1)
    lambda_gate: float = 0.015
    gate_bg_weight: float = 0.05

    # ROI similarity (strictly forced to 'sector'/'none' when lambda_dice == 0!)
    train_sim_roi: str = "sector"
    roi_sim_alpha: float = 0.85
    roi_dilate_kernel: int = 31

    # Optimization
    epochs: int = 20
    batch_size: int = 16
    val_batch_size: int = 1
    lr: float = 2e-4
    lr_schedule: str = "cosine"
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    amp: bool = True
    workers: int = 0
    seed: int = 42
    deterministic: bool = False
    gpu: int = 0

    # Logging & Checkpoints
    exp_name: str = "speckle_cycle_diff"
    save_root: str = "paper_benchmark/_tmp_ckpt"
    save_freq: int = 10
    max_keep_ckpt: int = 2
    val_interval: int = 2
    val_by_pair_type: bool = True
    print_freq: int = 50
    save_examples: bool = False

    def model_kwargs(self) -> Dict[str, Any]:
        return {
            "backbone_key": self.backbone_key,
            "use_corr_volume": self.use_corr_volume,
            "use_multiscale_pyramid": self.use_multiscale_pyramid,
            "use_dual_band_gate": self.use_dual_band_gate,
            "use_speckle_descriptor": self.use_speckle_descriptor,
            "constant_gate_alpha": self.constant_gate_alpha,
            "use_diffeomorphic_svf": self.use_diffeomorphic_svf,
            "svf_steps": self.svf_steps,
            "low_band_sigma": self.low_band_sigma,
            "fine_smooth_sigma": self.fine_smooth_sigma,
            "high_pass_sigma": self.high_pass_sigma,
            "orthogonal_high_band": self.orthogonal_high_band,
            "max_fine_disp": self.max_fine_disp,
            "fixed_smooth_sigma": self.fixed_smooth_sigma,
            "post_smooth_disp": self.post_smooth_disp,
            "half_res_only": self.half_res_only,
            "use_conv_skip": self.use_conv_skip,
            "use_trans_skip": self.use_trans_skip,
        }


def _resolve_safe_sim_roi(train_sim_roi: str, lambda_dice: float) -> str:
    """Enforce zero GT mask leakage when lambda_dice == 0."""
    roi = str(train_sim_roi).lower()
    if float(lambda_dice) <= 0.0 and roi not in ("none", "sector"):
        print(
            f"[GT-Leak Guard] lambda_dice==0.0 (Pure Unsupervised): overriding "
            f"train_sim_roi='{roi}' -> 'sector' (zero GT mask usage)."
        )
        return "sector"
    return roi


def _compute_sim_loss(
    warped: torch.Tensor,
    target_img: torch.Tensor,
    target_seg: Optional[torch.Tensor],
    criterion_img: torch.nn.Module,
    roi_mode: str,
    roi_sim_alpha: float,
    roi_dilate_kernel: int,
    lambda_dice: float,
) -> torch.Tensor:
    """Compute similarity loss with strict GT-mask isolation in unsupervised mode."""
    if float(lambda_dice) <= 0.0 or roi_mode in ("none", "sector") or target_seg is None:
        return unsupervised_sector_sim_loss(
            warped,
            target_img,
            criterion_img,
            use_sector_mask=(roi_mode == "sector"),
            sector_blend_alpha=roi_sim_alpha,
        )
    return compute_roi_blended_sim_loss(
        warped,
        target_img,
        target_seg,
        criterion_img,
        roi_mode=roi_mode,
        roi_sim_alpha=roi_sim_alpha,
        roi_dilate_kernel=roi_dilate_kernel,
    )


def _scale_aware_pyramid_reg(
    out: Dict[str, torch.Tensor],
    criterion_reg: torch.nn.Module,
    reg_type: str,
) -> torch.Tensor:
    """
    Physically scale-consistent smoothness across 4 pyramid levels (1/1, 1/2, 1/4, 1/8).
    Because BendingEnergy2d scales as 1/s^2 under downsampling by factor s,
    normalizing by s^2 (0.25, 0.0625, 0.015625) prevents choking large systolic motion.
    """
    reg = criterion_reg(out["disp_px"])
    if "disp_l1" in out and "disp_l2" in out:
        if reg_type == "bending":
            reg = reg + 0.125 * criterion_reg(out["disp_l1"]) + 0.015625 * criterion_reg(out["disp_l2"])
            if "disp_l3" in out:
                reg = reg + 0.002 * criterion_reg(out["disp_l3"])
        else:
            reg = reg + 0.25 * criterion_reg(out["disp_l1"]) + 0.10 * criterion_reg(out["disp_l2"])
            if "disp_l3" in out:
                reg = reg + 0.05 * criterion_reg(out["disp_l3"])
    else:
        reg = multi_scale_smoothness(out["disp_px"], criterion_reg)
    return reg


@torch.no_grad()
def _update_ema_model(
    ema_model: torch.nn.Module,
    student_model: torch.nn.Module,
    decay: float,
) -> None:
    """Update frozen EMA teacher shadow weights: p_ema <- decay * p_ema + (1 - decay) * p_stu."""
    d = float(decay)
    for p_ema, p_stu in zip(ema_model.parameters(), student_model.parameters()):
        p_ema.data.lerp_(p_stu.data.to(device=p_ema.device, dtype=p_ema.dtype), 1.0 - d)
    for b_ema, b_stu in zip(ema_model.buffers(), student_model.buffers()):
        b_ema.data.copy_(b_stu.data.to(device=b_ema.device, dtype=b_ema.dtype))


def train_proposed_one_epoch(
    model: SpeckleCycleDiff,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion_img: torch.nn.Module,
    criterion_reg: torch.nn.Module,
    criterion_ic: torch.nn.Module,
    criterion_jac: torch.nn.Module,
    criterion_trans: Optional[TransitiveCycleLoss],
    criterion_gate: Optional[SpeckleGateRegLoss],
    cfg: ProposedTrainConfig,
    device: torch.device,
    epoch: int,
    triplet_loader: Optional[DataLoader] = None,
    triplet_iter=None,
    criterion_pyr: Optional[PyramidEchoSimLoss] = None,
    ema_model: Optional[SpeckleCycleDiff] = None,
) -> Tuple[Dict[str, float], Any]:
    """
    One training epoch for SpeckleCycleDiff:
      - Bidirectional pair forward (moving->fixed & fixed->moving)
      - Optional interleaved cardiac-cycle triplet transitivity steps
      - Strictly BF16 autocast (NO FP16 GradScaler!); FP32 for SVF/warps/losses
      - Zero GT mask usage whenever `cfg.lambda_dice <= 0.0`
    """
    model.train()
    current_lr = adjust_learning_rate(optimizer, epoch, cfg.epochs, cfg.lr, schedule=cfg.lr_schedule)
    safe_roi = _resolve_safe_sim_roi(cfg.train_sim_roi, cfg.lambda_dice)
    is_unsupervised = float(cfg.lambda_dice) <= 0.0

    # Strict BF16-only AMP (NO FP16 GradScaler!)
    use_bf16 = bool(cfg.amp and device.type == "cuda" and torch.cuda.is_bf16_supported())

    meter_keys = (
        "loss", "sim_loss", "coarse_sim_loss", "dice_loss", "reg_loss", "ic_loss", "jac_loss",
        "trans_loss", "trans_flow", "trans_img", "trans_svf_ic", "trans_loop",
        "gate_reg", "gate_mean",
        "disp_abs_mean_px", "disp_heart_mean_px", "disp_bg_mean_px", "disp_heart_bg_ratio",
    )
    meters = {k: AverageMeter() for k in meter_keys}

    want_pyramid = bool(
        cfg.use_multiscale_pyramid
        and criterion_pyr is not None
        and (cfg.lambda_pyr_l3 > 0 or cfg.lambda_pyr_l2 > 0 or cfg.lambda_pyr_l1 > 0)
    )
    want_coarse = bool((not cfg.use_multiscale_pyramid) and cfg.use_dual_band_gate and cfg.lambda_coarse_sim > 0)
    want_svf_inv = bool(cfg.use_diffeomorphic_svf and cfg.lambda_svf_inv_sim > 0)
    triplet_mode = str(getattr(cfg, "triplet_mode", "transitive")).lower()
    if triplet_mode not in ("transitive", "extra_pairs_only"):
        raise ValueError(f"Unsupported triplet_mode={triplet_mode!r}. Expected 'transitive' or 'extra_pairs_only'.")
    want_trans = bool(
        cfg.lambda_trans > 0
        and triplet_loader is not None
        and (triplet_mode == "extra_pairs_only" or criterion_trans is not None)
    )
    triplet_freq = max(int(cfg.triplet_freq), 1)

    for idx, batch in enumerate(train_loader, start=1):
        moving, fixed, moving_seg, fixed_seg = [t.to(device, non_blocking=True) for t in batch]
        moving, fixed = moving.float(), fixed.float()

        # STRICT UNSUPERVISED ISOLATION: never touch segs in loss when lambda_dice <= 0
        if is_unsupervised:
            m_seg_loss = None
            f_seg_loss = None
            m_oh = None
            f_oh = None
        else:
            m_seg_loss = moving_seg.long()
            f_seg_loss = fixed_seg.long()
            m_oh = seg_to_onehot(m_seg_loss, cfg.num_classes)
            f_oh = seg_to_onehot(f_seg_loss, cfg.num_classes)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            # Shared Siamese encoding: encode moving & fixed ONCE for both A->B and B->A!
            enc_m = model.encode_image(moving)
            enc_f = model.encode_image(fixed)
            out_fwd = model.decode_pair(
                enc_m, enc_f,
                return_inverse=want_svf_inv,
                return_coarse_warped=want_coarse,
                return_pyramid=want_pyramid,
            )
            out_bwd = model.decode_pair(
                enc_f, enc_m,
                return_inverse=want_svf_inv,
                return_coarse_warped=want_coarse,
                return_pyramid=want_pyramid,
            )

        # Compute all geometry/image/regularization losses strictly in FP32
        with torch.amp.autocast(device_type=device.type, enabled=False):
            sim_fwd = _compute_sim_loss(
                out_fwd["warped"], fixed, f_seg_loss, criterion_img,
                safe_roi, cfg.roi_sim_alpha, cfg.roi_dilate_kernel, cfg.lambda_dice,
            )
            sim_bwd = _compute_sim_loss(
                out_bwd["warped"], moving, m_seg_loss, criterion_img,
                safe_roi, cfg.roi_sim_alpha, cfg.roi_dilate_kernel, cfg.lambda_dice,
            )
            sim_loss = 0.5 * (sim_fwd + sim_bwd)

            # Optional free symmetric SVF inverse image alignment (uses exact analytical inverse!)
            if want_svf_inv and "warped_inv" in out_fwd and "warped_inv" in out_bwd:
                svf_inv_fwd = _compute_sim_loss(
                    out_fwd["warped_inv"], moving, m_seg_loss, criterion_img,
                    safe_roi, cfg.roi_sim_alpha, cfg.roi_dilate_kernel, cfg.lambda_dice,
                )
                svf_inv_bwd = _compute_sim_loss(
                    out_bwd["warped_inv"], fixed, f_seg_loss, criterion_img,
                    safe_roi, cfg.roi_sim_alpha, cfg.roi_dilate_kernel, cfg.lambda_dice,
                )
                sim_loss = sim_loss + float(cfg.lambda_svf_inv_sim) * 0.5 * (svf_inv_fwd + svf_inv_bwd)

            # Native-scale anti-aliased pyramid deep supervision (1/8, 1/4, 1/2) OR single-scale coarse band
            if want_pyramid and "warped_l2" in out_fwd and "warped_l1" in out_fwd:
                use_sec = (safe_roi == "sector") or (not is_unsupervised and "sector" in safe_roi)
                p3 = (
                    0.5 * (
                        criterion_pyr.forward_level(3, out_fwd["warped_l3"], out_fwd["fixed_l3"], use_sector_mask=use_sec, sector_blend_alpha=cfg.roi_sim_alpha)
                        + criterion_pyr.forward_level(3, out_bwd["warped_l3"], out_bwd["fixed_l3"], use_sector_mask=use_sec, sector_blend_alpha=cfg.roi_sim_alpha)
                    )
                    if ("warped_l3" in out_fwd and cfg.lambda_pyr_l3 > 0)
                    else torch.zeros((), device=device, dtype=torch.float32)
                )
                p2 = 0.5 * (
                    criterion_pyr.forward_level(2, out_fwd["warped_l2"], out_fwd["fixed_l2"], use_sector_mask=use_sec, sector_blend_alpha=cfg.roi_sim_alpha)
                    + criterion_pyr.forward_level(2, out_bwd["warped_l2"], out_bwd["fixed_l2"], use_sector_mask=use_sec, sector_blend_alpha=cfg.roi_sim_alpha)
                )
                p1 = 0.5 * (
                    criterion_pyr.forward_level(1, out_fwd["warped_l1"], out_fwd["fixed_l1"], use_sector_mask=use_sec, sector_blend_alpha=cfg.roi_sim_alpha)
                    + criterion_pyr.forward_level(1, out_bwd["warped_l1"], out_bwd["fixed_l1"], use_sector_mask=use_sec, sector_blend_alpha=cfg.roi_sim_alpha)
                )
                coarse_sim_loss = float(cfg.lambda_pyr_l3) * p3 + float(cfg.lambda_pyr_l2) * p2 + float(cfg.lambda_pyr_l1) * p1
                coarse_weight = 1.0
            elif want_coarse and "warped_low" in out_fwd and "warped_low" in out_bwd:
                cs_fwd = _compute_sim_loss(
                    out_fwd["warped_low"], fixed, f_seg_loss, criterion_img,
                    safe_roi, cfg.roi_sim_alpha, cfg.roi_dilate_kernel, cfg.lambda_dice,
                )
                cs_bwd = _compute_sim_loss(
                    out_bwd["warped_low"], moving, m_seg_loss, criterion_img,
                    safe_roi, cfg.roi_sim_alpha, cfg.roi_dilate_kernel, cfg.lambda_dice,
                )
                coarse_sim_loss = 0.5 * (cs_fwd + cs_bwd)
                coarse_weight = float(cfg.lambda_coarse_sim)
            else:
                coarse_sim_loss = torch.zeros((), device=device, dtype=torch.float32)
                coarse_weight = 0.0

            # Optional weak segmentation Dice loss (ONLY when lambda_dice > 0)
            if not is_unsupervised:
                wf_oh = warp_with_pixel_flow(m_oh, out_fwd["disp_px"], mode="bilinear", padding_mode="border")
                wb_oh = warp_with_pixel_flow(f_oh, out_bwd["disp_px"], mode="bilinear", padding_mode="border")
                dice_loss = 0.5 * (soft_dice_loss(wf_oh, f_oh) + soft_dice_loss(wb_oh, m_oh))
            else:
                dice_loss = torch.zeros((), device=device, dtype=torch.float32)

            # Scale-consistent smoothness, Jacobian barrier, neural bidirectional ICE, and gate sparsity
            reg_loss = 0.5 * (
                _scale_aware_pyramid_reg(out_fwd, criterion_reg, cfg.reg_type)
                + _scale_aware_pyramid_reg(out_bwd, criterion_reg, cfg.reg_type)
            ) if cfg.lambda_reg > 0 else torch.zeros((), device=device, dtype=torch.float32)

            jac_loss = 0.5 * (
                criterion_jac(out_fwd["disp_px"]) + criterion_jac(out_bwd["disp_px"])
            ) if cfg.lambda_jac > 0 else torch.zeros((), device=device, dtype=torch.float32)

            ic_loss = (
                criterion_ic(out_fwd["disp_px"], out_bwd["disp_px"])
                if cfg.lambda_ic > 0
                else torch.zeros((), device=device, dtype=torch.float32)
            )

            if (
                cfg.use_dual_band_gate
                and cfg.lambda_gate > 0
                and criterion_gate is not None
                and out_fwd.get("speckle_coh") is not None
                and out_bwd.get("speckle_coh") is not None
            ):
                gate_reg = 0.5 * (
                    criterion_gate(out_fwd["gate_map"], out_fwd["speckle_coh"])
                    + criterion_gate(out_bwd["gate_map"], out_bwd["speckle_coh"])
                )
            else:
                gate_reg = torch.zeros((), device=device, dtype=torch.float32)

            pair_loss = (
                cfg.lambda_img * sim_loss
                + coarse_weight * coarse_sim_loss
                + cfg.lambda_dice * dice_loss
                + cfg.lambda_reg * reg_loss
                + cfg.lambda_ic * ic_loss
                + cfg.lambda_jac * jac_loss
                + cfg.lambda_gate * gate_reg
            )

        # Diagnostic meters (no grad; segs used strictly for logging H/BG ratio if present)
        with torch.no_grad():
            disp_abs = 0.5 * (out_fwd["disp_px"].abs().mean().item() + out_bwd["disp_px"].abs().mean().item())
            gate_mean = 0.5 * (out_fwd["gate_map"].mean().item() + out_bwd["gate_map"].mean().item())
            if moving_seg is not None and fixed_seg is not None and (fixed_seg.max() > 0 or moving_seg.max() > 0):
                mag_f = flow_magnitude(out_fwd["disp_px"])
                hf, bf = get_heart_bg_masks(fixed_seg.float())
                mag_b = flow_magnitude(out_bwd["disp_px"])
                hb, bb = get_heart_bg_masks(moving_seg.float())
                disp_h = 0.5 * (region_mean(mag_f, hf).item() + region_mean(mag_b, hb).item())
                disp_bg = 0.5 * (region_mean(mag_f, bf).item() + region_mean(mag_b, bb).item())
                ratio = disp_h / max(disp_bg, 1e-6)
            else:
                disp_h, disp_bg, ratio = float("nan"), float("nan"), float("nan")

        total_loss_val = float(pair_loss.detach().item())
        sim_loss_val = float(sim_loss.detach().item())
        coarse_sim_val = float(coarse_sim_loss.detach().item())
        dice_loss_val = float(dice_loss.detach().item())
        reg_loss_val = float(reg_loss.detach().item())
        ic_loss_val = float(ic_loss.detach().item())
        jac_loss_val = float(jac_loss.detach().item())
        gate_reg_val = float(gate_reg.detach().item())

        # Split backward: accumulate pair gradients & release pair activations before triplet pass (~45% lower peak VRAM!)
        pair_loss.backward()
        del enc_m, enc_f, out_fwd, out_bwd, pair_loss

        # Optional Phase-Transitive Cardiac Cycle Consistency step on (A, B, C)
        trans_stats = {"trans_total": 0.0, "trans_flow": 0.0, "trans_img": 0.0, "trans_svf_ic": 0.0, "trans_loop": 0.0}
        if want_trans and ((idx - 1) % triplet_freq == 0):
            if triplet_iter is None:
                triplet_iter = iter(triplet_loader)
            try:
                t_batch = next(triplet_iter)
            except StopIteration:
                triplet_iter = iter(triplet_loader)
                t_batch = next(triplet_iter)

            img_a, img_b, img_c = [t.to(device, non_blocking=True).float() for t in t_batch[:3]]
            if triplet_mode == "extra_pairs_only":
                # Matched video-frame & compute control: pairwise unsupervised image sim ONLY
                # (ZERO flow distillation, ZERO composed-path warp, ZERO SVF cycle, ZERO 3-frame loop!)
                with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                    enc_a = model.encode_image(img_a)
                    enc_b = model.encode_image(img_b)
                    enc_c = model.encode_image(img_c)
                    out_ab = model.decode_pair(enc_a, enc_b, return_inverse=False, return_coarse_warped=False)
                    out_bc = model.decode_pair(enc_b, enc_c, return_inverse=False, return_coarse_warped=False)
                    out_ac = model.decode_pair(enc_a, enc_c, return_inverse=False, return_coarse_warped=False)

                with torch.amp.autocast(device_type=device.type, enabled=False):
                    use_sec_t = (safe_roi == "sector") or (not is_unsupervised and "sector" in safe_roi)
                    sim_ab = unsupervised_sector_sim_loss(
                        out_ab["warped"], img_b, criterion_img,
                        use_sector_mask=use_sec_t, sector_blend_alpha=cfg.roi_sim_alpha,
                    )
                    sim_bc = unsupervised_sector_sim_loss(
                        out_bc["warped"], img_c, criterion_img,
                        use_sector_mask=use_sec_t, sector_blend_alpha=cfg.roi_sim_alpha,
                    )
                    sim_ac = unsupervised_sector_sim_loss(
                        out_ac["warped"], img_c, criterion_img,
                        use_sector_mask=use_sec_t, sector_blend_alpha=cfg.roi_sim_alpha,
                    )
                    extra_pair_sim = (sim_ab + sim_bc + sim_ac) / 3.0
                    t_reg = (
                        (
                            criterion_reg(out_ab["disp_px"])
                            + criterion_reg(out_bc["disp_px"])
                            + criterion_reg(out_ac["disp_px"])
                        )
                        / 3.0
                        if cfg.lambda_reg > 0
                        else torch.zeros((), device=device, dtype=torch.float32)
                    )
                    t_jac = (
                        (
                            criterion_jac(out_ab["disp_px"])
                            + criterion_jac(out_bc["disp_px"])
                            + criterion_jac(out_ac["disp_px"])
                        )
                        / 3.0
                        if cfg.lambda_jac > 0
                        else torch.zeros((), device=device, dtype=torch.float32)
                    )
                    weighted_extra_sim = float(cfg.w_trans_img) * extra_pair_sim
                    triplet_loss = cfg.lambda_trans * (
                        weighted_extra_sim + 0.25 * cfg.lambda_reg * t_reg + 0.25 * cfg.lambda_jac * t_jac
                    )
                    ep_val = float(extra_pair_sim.detach().item())
                    trans_stats = {
                        "trans_total": float(weighted_extra_sim.detach().item()),
                        "trans_flow": 0.0,
                        "trans_img": ep_val,
                        "trans_svf_ic": 0.0,
                        "trans_loop": 0.0,
                    }
                    out_ca = None
            else:
                use_svf_inv_t = bool(cfg.use_diffeomorphic_svf and getattr(model, "use_diffeomorphic_svf", True))
                need_ca_rev = bool(
                    (not use_svf_inv_t)
                    and criterion_trans is not None
                    and float(getattr(criterion_trans, "w_loop", 0.0)) > 0.0
                )
                with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                    # Shared Siamese triplet encoding: encode A, B, C ONCE (2x faster!)
                    enc_a = model.encode_image(img_a)
                    enc_b = model.encode_image(img_b)
                    enc_c = model.encode_image(img_c)
                    out_ab = model.decode_pair(enc_a, enc_b, return_inverse=use_svf_inv_t, return_coarse_warped=False)
                    out_bc = model.decode_pair(enc_b, enc_c, return_inverse=use_svf_inv_t, return_coarse_warped=False)
                    out_ac = model.decode_pair(enc_a, enc_c, return_inverse=use_svf_inv_t, return_coarse_warped=False)
                    if use_svf_inv_t:
                        out_ca = None
                        disp_ba_inv = out_ab.get("disp_inv_px")
                        disp_cb_inv = out_bc.get("disp_inv_px")
                        disp_ca_inv = out_ac.get("disp_inv_px")
                    else:
                        # No-SVF: _integrate(-v) is NOT a valid inverse! Run real reverse C->A pass
                        # for w_loop (matching factory.py's LapIRN triplet loop) and disable w_svf_cycle.
                        out_ca = (
                            model.decode_pair(enc_c, enc_a, return_inverse=False, return_coarse_warped=False)
                            if need_ca_rev
                            else None
                        )
                        disp_ba_inv = None
                        disp_cb_inv = None
                        disp_ca_inv = out_ca["disp_px"] if out_ca is not None else None

                    if ema_model is not None:
                        ema_model.eval()
                        with torch.no_grad():
                            t_enc_a = ema_model.encode_image(img_a)
                            t_enc_b = ema_model.encode_image(img_b)
                            t_enc_c = ema_model.encode_image(img_c)
                            t_out_ab = ema_model.decode_pair(t_enc_a, t_enc_b, return_inverse=False, return_coarse_warped=False)
                            t_out_bc = ema_model.decode_pair(t_enc_b, t_enc_c, return_inverse=False, return_coarse_warped=False)
                    else:
                        t_out_ab = None
                        t_out_bc = None

                with torch.amp.autocast(device_type=device.type, enabled=False):
                    if ema_model is not None and t_out_ab is not None and t_out_bc is not None:
                        # EMA-Teacher Flow Distillation (Xiao et al., ECCV 2026 comparison):
                        # Frozen EMA teacher produces short-stride target phi_ABC^ema supervising student disp_ac,
                        # while student (ab, bc, ac) receive identical image/SVF-IC/loop/reg/jac terms.
                        u_ab_s = out_ab["disp_px"].float()
                        u_bc_s = out_bc["disp_px"].float()
                        u_ac_s = out_ac["disp_px"].float()
                        sec_c = (img_c.abs() > 1e-6).float() if criterion_trans.use_sector_mask else None

                        phi_abc_ema = compose_flows(t_out_ab["disp_px"].float(), t_out_bc["disp_px"].float()).detach()
                        phi_abc_stu = compose_flows(u_ab_s, u_bc_s)

                        if criterion_trans.w_flow > 0:
                            flow_err = F.smooth_l1_loss(
                                u_ac_s, phi_abc_ema, beta=criterion_trans.smooth_l1_beta, reduction="none"
                            )
                            loss_flow = criterion_trans._masked_mean(flow_err, sec_c)
                        else:
                            loss_flow = torch.zeros((), device=device, dtype=torch.float32)

                        if criterion_trans.w_img > 0:
                            warped_abc = warp_with_pixel_flow(
                                img_a.float(), phi_abc_stu, mode="bilinear", padding_mode="border"
                            )
                            loss_img = unsupervised_sector_sim_loss(
                                warped_abc, img_c.float(), criterion_img,
                                use_sector_mask=criterion_trans.use_sector_mask,
                            )
                        else:
                            loss_img = torch.zeros((), device=device, dtype=torch.float32)

                        eff_w_svf = criterion_trans.w_svf_cycle if use_svf_inv_t else 0.0
                        if eff_w_svf > 0:
                            ic_terms = []
                            if disp_ba_inv is not None:
                                ic_terms.append(criterion_trans.svf_inverse_cycle_error(u_ab_s, disp_ba_inv.float()))
                            if disp_cb_inv is not None:
                                ic_terms.append(criterion_trans.svf_inverse_cycle_error(u_bc_s, disp_cb_inv.float()))
                            if disp_ca_inv is not None:
                                ic_terms.append(criterion_trans.svf_inverse_cycle_error(u_ac_s, disp_ca_inv.float()))
                            loss_svf = (
                                sum(ic_terms) / float(len(ic_terms))
                                if ic_terms
                                else torch.zeros((), device=device, dtype=torch.float32)
                            )
                        else:
                            loss_svf = torch.zeros((), device=device, dtype=torch.float32)

                        if criterion_trans.w_loop > 0 and disp_ca_inv is not None:
                            loop_disp = compose_flows(phi_abc_stu, disp_ca_inv.float())
                            sec_a = (img_a.abs() > 1e-6).float() if criterion_trans.use_sector_mask else None
                            loss_loop = criterion_trans._masked_mean(loop_disp.abs(), sec_a)
                        else:
                            loss_loop = torch.zeros((), device=device, dtype=torch.float32)

                        trans_loss = (
                            criterion_trans.w_flow * loss_flow
                            + criterion_trans.w_img * loss_img
                            + eff_w_svf * loss_svf
                            + criterion_trans.w_loop * loss_loop
                        )
                        trans_stats = {
                            "trans_total": float(trans_loss.detach().item()),
                            "trans_flow": float(loss_flow.detach().item()),
                            "trans_img": float(loss_img.detach().item()),
                            "trans_svf_ic": float(loss_svf.detach().item()),
                            "trans_loop": float(loss_loop.detach().item()),
                        }
                    else:
                        orig_w_svf = criterion_trans.w_svf_cycle
                        if not use_svf_inv_t:
                            criterion_trans.w_svf_cycle = 0.0
                        try:
                            trans_loss, trans_stats = criterion_trans(
                                img_a=img_a,
                                img_c=img_c,
                                disp_ab=out_ab["disp_px"],
                                disp_bc=out_bc["disp_px"],
                                disp_ac=out_ac["disp_px"],
                                criterion_img=criterion_img,
                                disp_ba_inv=disp_ba_inv,
                                disp_cb_inv=disp_cb_inv,
                                disp_ca_inv=disp_ca_inv,
                            )
                        finally:
                            criterion_trans.w_svf_cycle = orig_w_svf
                    # Keep triplet flows smooth and fold-free too
                    t_reg = (
                        (
                            criterion_reg(out_ab["disp_px"])
                            + criterion_reg(out_bc["disp_px"])
                            + criterion_reg(out_ac["disp_px"])
                        )
                        / 3.0
                        if cfg.lambda_reg > 0
                        else torch.zeros((), device=device, dtype=torch.float32)
                    )
                    t_jac = (
                        (
                            criterion_jac(out_ab["disp_px"])
                            + criterion_jac(out_bc["disp_px"])
                            + criterion_jac(out_ac["disp_px"])
                        )
                        / 3.0
                        if cfg.lambda_jac > 0
                        else torch.zeros((), device=device, dtype=torch.float32)
                    )
                    triplet_loss = cfg.lambda_trans * (
                        trans_loss + 0.25 * cfg.lambda_reg * t_reg + 0.25 * cfg.lambda_jac * t_jac
                    )

            total_loss_val += float(triplet_loss.detach().item())
            triplet_loss.backward()
            del enc_a, enc_b, enc_c, out_ab, out_bc, out_ac, out_ca, triplet_loss

        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if ema_model is not None and float(getattr(cfg, "ema_teacher_decay", 0.0)) > 0.0:
            _update_ema_model(ema_model, model, float(cfg.ema_teacher_decay))

        bsz = moving.size(0)
        meters["loss"].update(total_loss_val, bsz)
        meters["sim_loss"].update(sim_loss_val, bsz)
        meters["coarse_sim_loss"].update(coarse_sim_val, bsz)
        meters["dice_loss"].update(dice_loss_val, bsz)
        meters["reg_loss"].update(reg_loss_val, bsz)
        meters["ic_loss"].update(ic_loss_val, bsz)
        meters["jac_loss"].update(jac_loss_val, bsz)
        meters["trans_loss"].update(trans_stats["trans_total"], bsz)
        meters["trans_flow"].update(trans_stats["trans_flow"], bsz)
        meters["trans_img"].update(trans_stats["trans_img"], bsz)
        meters["trans_svf_ic"].update(trans_stats["trans_svf_ic"], bsz)
        meters["trans_loop"].update(trans_stats["trans_loop"], bsz)
        meters["gate_reg"].update(gate_reg_val, bsz)
        meters["gate_mean"].update(gate_mean, bsz)
        meters["disp_abs_mean_px"].update(disp_abs, bsz)
        meters["disp_heart_mean_px"].update(disp_h, bsz)
        meters["disp_bg_mean_px"].update(disp_bg, bsz)
        meters["disp_heart_bg_ratio"].update(ratio, bsz)

        if cfg.print_freq > 0 and (idx % cfg.print_freq == 0 or idx == len(train_loader)):
            print(
                f"Epoch [{epoch:04d}/{cfg.epochs:04d}] Iter [{idx:04d}/{len(train_loader):04d}] "
                f"loss={total_loss_val:.5f} sim={sim_loss_val:.5f} trans={trans_stats['trans_total']:.4f} "
                f"reg={reg_loss_val:.4f} ic={ic_loss_val:.4f} jac={jac_loss_val:.4f} "
                f"alpha={gate_mean:.3f} |u|={disp_abs:.2f}px"
            )

    stats = {k: v.avg for k, v in meters.items()}
    stats["lr"] = current_lr
    return stats, triplet_iter


# =========================================================
# Qualitative Speckle-Confidence Gate Visualization
# =========================================================
@torch.no_grad()
def save_gate_map_figure(
    save_path: str,
    moving: torch.Tensor,
    fixed: torch.Tensor,
    out_aux: Dict[str, torch.Tensor],
    warped: torch.Tensor,
    case_name: str,
    fixed_gt: Optional[torch.Tensor] = None,
    warped_gt: Optional[torch.Tensor] = None,
):
    """Render 2x3 interpretable diagnostic figure showing speckle coherence, alpha(x), and dual-band motion."""
    ensure_dir(os.path.dirname(save_path))

    def _np2d(t):
        a = t.detach().cpu().float().numpy()
        while a.ndim > 2:
            a = a[0]
        return a

    m_np = _np2d(moving)
    f_np = _np2d(fixed)
    w_np = _np2d(warped)
    gate_np = _np2d(out_aux["gate_map"])
    coh_t = out_aux.get("speckle_coh")
    coh_np = _np2d(coh_t) if coh_t is not None else np.zeros_like(gate_np)
    v_low = out_aux["v_low"][0].detach().cpu().float().numpy()
    v_high_eff = (out_aux["gate_map"][0] * out_aux["v_high"][0]).detach().cpu().float().numpy()
    mag_low = np.sqrt(v_low[0] ** 2 + v_low[1] ** 2 + 1e-8)
    mag_high = np.sqrt(v_high_eff[0] ** 2 + v_high_eff[1] ** 2 + 1e-8)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    axes = axes.flatten()

    axes[0].imshow(m_np, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Moving")

    axes[1].imshow(f_np, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Fixed")

    axes[2].imshow(w_np, cmap="gray", vmin=0, vmax=1)
    if fixed_gt is not None and warped_gt is not None:
        fg = _np2d(fixed_gt)
        wg = _np2d(warped_gt)
        for cls_id, ls in ((1, "-"), (2, "--")):
            if (fg == cls_id).any():
                axes[2].contour((fg == cls_id).astype(float), levels=[0.5], colors="lime", linewidths=1.4, linestyles=ls)
            if (wg == cls_id).any():
                axes[2].contour((wg == cls_id).astype(float), levels=[0.5], colors="cyan", linewidths=1.4, linestyles=ls)
    axes[2].set_title("Warped (Lime=Fixed, Cyan=Warped)")

    im3 = axes[3].imshow(coh_np, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[3].set_title(f"Structure-Tensor Coherence C(x) (mean={coh_np.mean():.3f})")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    axes[4].imshow(f_np, cmap="gray", vmin=0, vmax=1)
    im4 = axes[4].imshow(gate_np, cmap="magma", alpha=0.65, vmin=0.0, vmax=1.0)
    axes[4].set_title(f"Speckle-Confidence Gate alpha(x) (mean={gate_np.mean():.3f})")
    plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04)

    vmax_hi = max(float(np.percentile(mag_high, 99.5)), 0.1)
    axes[5].imshow(f_np, cmap="gray", vmin=0, vmax=1)
    im5 = axes[5].imshow(mag_high, cmap="inferno", alpha=0.65, vmin=0.0, vmax=vmax_hi)
    axes[5].set_title(f"Gated |alpha * v_high| (px) | mean |v_low|={mag_low.mean():.2f}")
    plt.colorbar(im5, ax=axes[5], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.axis("off")
    plt.suptitle(f"SpeckleCycleDiff Interpretability — {case_name}", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# High-Level Callable APIs (`train_proposed`, `evaluate_proposed`)
# =========================================================
def train_proposed(cfg: ProposedTrainConfig) -> Dict[str, Any]:
    """Train SpeckleCycleDiff end-to-end and return summary & checkpoint paths."""
    save_dir = os.path.join(cfg.save_root, cfg.exp_name)
    ckpt_dir = os.path.join(save_dir, "checkpoints")
    vis_dir = os.path.join(save_dir, "vis")
    csv_path = os.path.join(save_dir, "metrics.csv")
    pair_csv_path = os.path.join(save_dir, "metrics_pair_type.csv")
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)

    with TeeLogger(save_dir):
        set_seed(cfg.seed, cfg.deterministic)
        if torch.cuda.is_available():
            torch.cuda.set_device(cfg.gpu)
            device = torch.device(f"cuda:{cfg.gpu}")
        else:
            device = torch.device("cpu")
        print(f"Device: {device} | Mode: SpeckleCycleDiff ({'Pure Unsupervised' if cfg.lambda_dice <= 0 else 'Weakly-Supervised'})")

        cfg.train_sim_roi = _resolve_safe_sim_roi(cfg.train_sim_roi, cfg.lambda_dice)

        t_load = time.time()
        train_set = CAMUSInferDataset(
            cfg.train_dir,
            transforms=(EchoAugment2D() if cfg.aug else None),
            return_meta=False,
            cache_ram=cfg.cache_ram,
        )
        val_set = CAMUSInferDataset(cfg.val_dir, transforms=None, return_meta=True, cache_ram=cfg.cache_ram)
        if cfg.cache_ram:
            print(f"Preloaded Train ({len(train_set)}) + Val ({len(val_set)}) into RAM in {time.time() - t_load:.1f}s")

        if cfg.num_classes <= 0:
            cfg.num_classes = infer_num_classes(val_set)
            print(f"Auto-inferred num_classes = {cfg.num_classes}")

        # Optional triplet dataset for unsupervised phase-transitive composition
        triplet_loader = None
        if cfg.lambda_trans > 0:
            t_src = cfg.triplet_manifest if cfg.triplet_manifest else (cfg.train_dir if cfg.auto_mine_triplets else None)
            if t_src is not None:
                t_set = CardiacTripletDataset(
                    t_src,
                    transforms=(EchoTripletAugment2D() if cfg.aug else EchoTripletAugment2D(reverse_prob=0.5, hflip_prob=0.0, affine_prob=0.0, intensity_prob=0.0)),
                    return_seg=False,
                    return_meta=False,
                    cache_ram=cfg.cache_ram,
                )
                t_sampler = None
                if cfg.balance_triplet_types:
                    t_sampler, t_counts = build_balanced_triplet_sampler(t_set)
                    print(f"Triplet dataset ({len(t_set)} triplets) balanced sampling: {t_counts}")
                else:
                    print(f"Triplet dataset loaded: {len(t_set)} triplets from {t_src}")
                t_bsz = cfg.triplet_batch_size if cfg.triplet_batch_size > 0 else max(cfg.batch_size // 2, 1)
                triplet_loader = DataLoader(
                    t_set,
                    batch_size=min(t_bsz, len(t_set)),
                    shuffle=(t_sampler is None),
                    sampler=t_sampler,
                    num_workers=cfg.workers,
                    pin_memory=(device.type == "cuda"),
                    drop_last=(len(t_set) >= t_bsz),
                )
            else:
                print("[Warn] lambda_trans > 0 but no triplet_manifest/auto_mine_triplets provided; disabling transitivity.")

        cfg_dict = asdict(cfg)
        write_json(os.path.join(save_dir, "config.json"), cfg_dict)
        print(json.dumps(cfg_dict, indent=2, ensure_ascii=False))

        adapter = build_proposed_adapter(
            img_size=tuple(cfg.img_size),
            device=device,
            return_inverse=False,
            **cfg.model_kwargs(),
        )
        n_params = sum(p.numel() for p in adapter.model.parameters())
        print(
            f"Model=SpeckleCycleDiff/{cfg.backbone_key} | dual_band={cfg.use_dual_band_gate} "
            f"svf={cfg.use_diffeomorphic_svf} desc={cfg.use_speckle_descriptor} "
            f"sigma={cfg.fixed_smooth_sigma} post_smooth={cfg.post_smooth_disp} "
            f"triplet_mode={cfg.triplet_mode} ema={cfg.ema_teacher_decay} | "
            f"Params={n_params:,} ({n_params / 1e6:.3f}M)"
        )

        if str(cfg.triplet_mode).lower() not in ("transitive", "extra_pairs_only"):
            raise ValueError(f"Unsupported triplet_mode={cfg.triplet_mode!r}. Expected 'transitive' or 'extra_pairs_only'.")
        if not (0.0 <= float(cfg.ema_teacher_decay) < 1.0):
            raise ValueError(f"ema_teacher_decay must be in [0.0, 1.0), got {cfg.ema_teacher_decay}.")

        ema_model = None
        if float(cfg.ema_teacher_decay) > 0.0:
            ema_model = copy.deepcopy(adapter.model).to(device)
            ema_model.eval()
            for p_ema in ema_model.parameters():
                p_ema.requires_grad_(False)
            print(f"EMA teacher enabled (shadow model frozen, decay={cfg.ema_teacher_decay:.4f})")

        sampler = None
        if cfg.balance_pair_types:
            sampler, counts = build_balanced_pair_sampler(train_set)
            print(f"Pair-type balanced sampling: {counts}")

        train_loader = DataLoader(
            train_set,
            batch_size=min(cfg.batch_size, len(train_set)),
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=cfg.workers,
            pin_memory=(device.type == "cuda"),
            drop_last=(len(train_set) >= cfg.batch_size),
            persistent_workers=(cfg.workers > 0),
        )
        val_loader = DataLoader(
            val_set,
            batch_size=cfg.val_batch_size,
            shuffle=False,
            num_workers=cfg.workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            persistent_workers=(cfg.workers > 0),
        )

        criterion_img = build_proposed_sim_loss(
            sim_loss=cfg.sim_loss,
            device=device,
            w_ssim=cfg.w_ssim,
            w_lncc=cfg.w_lncc,
            w_mind=cfg.w_mind,
            lncc_wins=cfg.lncc_wins,
            lncc_scales=cfg.lncc_scales,
            mind_radius=cfg.mind_radius,
            mind_scales=cfg.mind_scales,
            despeckle_sigma=cfg.despeckle_sim_sigma,
        )
        criterion_pyr = (
            PyramidEchoSimLoss(
                w_ssim=criterion_img.w_ssim,
                w_lncc=criterion_img.w_lncc,
                w_mind=criterion_img.w_mind,
            ).to(device)
            if cfg.use_multiscale_pyramid
            else None
        )
        criterion_reg = (
            BendingEnergy2d().to(device)
            if cfg.reg_type == "bending"
            else Grad2d(penalty=cfg.grad_penalty).to(device)
        )
        criterion_ic = InverseConsistencyLoss2d().to(device)
        criterion_jac = JacobianDetLoss2d(margin=0.1).to(device)
        criterion_trans = (
            TransitiveCycleLoss(
                w_flow=cfg.w_trans_flow,
                w_img=cfg.w_trans_img,
                w_svf_cycle=(cfg.w_trans_svf_ic if cfg.use_diffeomorphic_svf else 0.0),
                w_loop=cfg.w_trans_loop,
                detach_short=cfg.detach_short,
                use_sector_mask=True,
            ).to(device)
            if cfg.lambda_trans > 0
            else None
        )
        criterion_gate = SpeckleGateRegLoss(bg_weight=cfg.gate_bg_weight).to(device)

        optimizer = optim.AdamW(adapter.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        init_csv(csv_path, PROPOSED_EPOCH_CSV_FIELDS)
        init_csv(pair_csv_path, PAIR_CSV_FIELDS)

        best_ssim = -1e9
        best_dice = -1e9
        best_val_sim = -1e9
        triplet_iter = None
        t_train_start = time.time()

        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            tr, triplet_iter = train_proposed_one_epoch(
                model=adapter.model,
                train_loader=train_loader,
                optimizer=optimizer,
                criterion_img=criterion_img,
                criterion_reg=criterion_reg,
                criterion_ic=criterion_ic,
                criterion_jac=criterion_jac,
                criterion_trans=criterion_trans,
                criterion_gate=criterion_gate,
                cfg=cfg,
                device=device,
                epoch=epoch,
                triplet_loader=triplet_loader,
                triplet_iter=triplet_iter,
                criterion_pyr=criterion_pyr,
                ema_model=ema_model,
            )
            ep_sec = time.time() - t0
            print(
                f"\n[Epoch {epoch:04d}/{cfg.epochs:04d}] ({ep_sec:.1f}s) "
                f"loss={tr['loss']:.5f} sim={tr['sim_loss']:.5f} trans={tr['trans_loss']:.4f} "
                f"reg={tr['reg_loss']:.4f} ic={tr['ic_loss']:.4f} jac={tr['jac_loss']:.4f} "
                f"alpha={tr['gate_mean']:.3f} |u|={tr['disp_abs_mean_px']:.3f}px lr={tr['lr']:.2e}"
            )

            val_overall, val_by_pt = None, {}
            do_val = (epoch % cfg.val_interval == 0) or (epoch == cfg.epochs)
            if do_val:
                ev = evaluate_loader(
                    adapter=adapter,
                    loader=val_loader,
                    num_classes=cfg.num_classes,
                    device=device,
                    save_fig_dir=(os.path.join(vis_dir, f"epoch_{epoch:04d}") if cfg.save_examples else None),
                    one_fig_per_pair_type=True,
                    epoch=epoch,
                    print_examples=2,
                )
                val_overall, val_by_pt = ev["overall"], ev["by_pair_type"]
                print(
                    f"[Val @ Ep {epoch:04d}] Dice {val_overall['dice_before']:.4f}->{val_overall['dice_after']:.4f} "
                    f"(d={val_overall['delta_dice']:+.4f}) [LV={val_overall['dice_c1_after']:.4f}, Myo={val_overall['dice_c2_after']:.4f}] | "
                    f"HD95(mm) {val_overall['hd95_mm_before']:.2f}->{val_overall['hd95_mm_after']:.2f} | "
                    f"LNCC {val_overall['lncc_before']:.4f}->{val_overall['lncc_after']:.4f} | "
                    f"Fold {val_overall['fold_ratio']*100:.3f}% (Heart {val_overall['fold_ratio_heart']*100:.3f}%)"
                )

                ckpt_state = {
                    "epoch": epoch,
                    "state_dict": adapter.model.state_dict(),
                    "best_ssim_after": best_ssim,
                    "best_dice_after": best_dice,
                    "val_stats": val_overall,
                    "model_kwargs": cfg.model_kwargs(),
                    "img_size": list(cfg.img_size),
                    "num_classes": cfg.num_classes,
                    "args": cfg_dict,
                }
                is_unsupervised = float(cfg.lambda_dice) <= 0.0
                if not np.isnan(val_overall["ssim_after"]) and val_overall["ssim_after"] > best_ssim:
                    best_ssim = val_overall["ssim_after"]
                    ckpt_state["best_ssim_after"] = best_ssim
                    if not is_unsupervised:
                        save_best_checkpoint(ckpt_state, ckpt_dir, "best_ssim.pth.tar")
                if not np.isnan(val_overall["dice_after"]) and val_overall["dice_after"] > best_dice:
                    best_dice = val_overall["dice_after"]
                    ckpt_state["best_dice_after"] = best_dice
                    # STRICT Track A Purity: NEVER write GT-selected best_dice.pth.tar when lambda_dice <= 0!
                    if not is_unsupervised:
                        save_best_checkpoint(ckpt_state, ckpt_dir, "best_dice.pth.tar")
                # Mask-free unsupervised model selection score (LNCC - fold penalty)
                val_sim_score = float(val_overall["lncc_after"]) - 5.0 * float(val_overall["fold_ratio"])
                if not np.isnan(val_sim_score) and val_sim_score > best_val_sim:
                    best_val_sim = val_sim_score
                    ckpt_state["best_val_sim"] = best_val_sim
                    save_best_checkpoint(ckpt_state, ckpt_dir, "best_val_sim.pth.tar")

            if (epoch % max(cfg.save_freq, 1) == 0) or (epoch == cfg.epochs):
                save_history_checkpoint(
                    {
                        "epoch": epoch,
                        "state_dict": adapter.model.state_dict(),
                        "best_ssim_after": best_ssim,
                        "best_dice_after": best_dice,
                        "model_kwargs": cfg.model_kwargs(),
                        "img_size": list(cfg.img_size),
                        "num_classes": cfg.num_classes,
                        "args": cfg_dict,
                    },
                    ckpt_dir,
                    f"ep{epoch:04d}.pth.tar",
                    max_keep=cfg.max_keep_ckpt,
                )

            row = {f"train_{k}": v for k, v in tr.items() if k != "lr"}
            row.update({"epoch": epoch, "lr": tr["lr"], "epoch_sec": ep_sec})
            if val_overall is not None:
                row.update({f"val_{k}": v for k, v in val_overall.items()})
            append_csv_dict(csv_path, PROPOSED_EPOCH_CSV_FIELDS, row)

            if do_val and cfg.val_by_pair_type:
                for pt, s in val_by_pt.items():
                    append_csv_dict(pair_csv_path, PAIR_CSV_FIELDS, {**s, "epoch": epoch, "pair_type": pt})

        total_sec = time.time() - t_train_start
        print(f"\nFinished in {total_sec:.1f}s! Best Val Dice={best_dice:.4f} | Best Val SSIM={best_ssim:.4f}")

    final_ckpt = os.path.join(ckpt_dir, f"ep{cfg.epochs:04d}.pth.tar")
    best_dice_ckpt = os.path.join(ckpt_dir, "best_dice.pth.tar") if float(cfg.lambda_dice) > 0.0 else None
    return {
        "exp_dir": save_dir,
        "ckpt_dir": ckpt_dir,
        "primary_ckpt": final_ckpt if float(cfg.lambda_dice) <= 0.0 else best_dice_ckpt,
        "best_dice_ckpt": best_dice_ckpt,
        "best_val_sim_ckpt": os.path.join(ckpt_dir, "best_val_sim.pth.tar"),
        "final_ckpt": final_ckpt,
        "best_val_dice": best_dice,
        "best_val_ssim": best_ssim,
        "num_params": n_params,
        "train_sec": total_sec,
    }


def _resolve_proposed_checkpoint(exp_dir: str, ckpt_name: Optional[str] = None) -> str:
    """
    Resolve checkpoint enforcing Track A annotation-free selection:
      - If `ckpt_name` is specified explicitly, load that exact file.
      - If `ckpt_name` is None and `config.json` indicates Pure Unsupervised (`lambda_dice <= 0`),
        strictly select the final cosine-annealed epoch `ep{epochs:04d}.pth.tar` (or latest `ep*.pth.tar`),
        NEVER `best_dice.pth.tar` or `best_ssim.pth.tar`.
      - Otherwise (Weakly-Supervised), delegate to `tm2d.io_utils.resolve_checkpoint`.
    """
    if ckpt_name is not None:
        return resolve_checkpoint(exp_dir, ckpt_name)

    cfg_path = os.path.join(exp_dir, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg_meta = json.load(f)
        if float(cfg_meta.get("lambda_dice", 0.0)) <= 0.0:
            epochs = int(cfg_meta.get("epochs", 0))
            if epochs > 0:
                target = f"ep{epochs:04d}.pth.tar"
                for d in (exp_dir, os.path.join(exp_dir, "checkpoints")):
                    cand = os.path.join(d, target)
                    if os.path.isfile(cand):
                        return cand
            ep_cands: List[str] = []
            for d in (exp_dir, os.path.join(exp_dir, "checkpoints")):
                ep_cands.extend(glob.glob(os.path.join(d, "ep*.pth.tar")))
            ep_cands = natsorted(list(set(ep_cands)))
            if ep_cands:
                return ep_cands[-1]
    return resolve_checkpoint(exp_dir, None)


@torch.no_grad()
def evaluate_proposed(
    model_or_exp_dir: Union[str, ProposedRegistrationAdapter, SpeckleCycleDiff],
    test_dir: str,
    out_dir: str,
    ckpt_name: Optional[str] = None,
    device: Optional[torch.device] = None,
    num_classes: int = 0,
    seg_warp: str = "bilinear_onehot",
    eval_ice: bool = True,
    save_fig: bool = True,
    save_gate_fig: bool = True,
    max_fig: int = 16,
    num_workers: int = 0,
) -> Dict[str, Any]:
    """
    Evaluate a trained SpeckleCycleDiff model or checkpoint directory using the exact
    `tm2d.engine.evaluate_loader` + `export_eval_report` pipeline, plus inference
    latency measurement and optional interpretable `gate_maps/` figures.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_set = CAMUSInferDataset(test_dir, transforms=None, return_meta=True)
    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    ckpt_path = None
    model_kwargs: Dict[str, Any] = {}
    if isinstance(model_or_exp_dir, str):
        if os.path.isfile(model_or_exp_dir):
            ckpt_path = model_or_exp_dir
        else:
            ckpt_path = _resolve_proposed_checkpoint(model_or_exp_dir, ckpt_name)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model_kwargs = dict(ckpt.get("model_kwargs", {}))
        img_size = tuple(ckpt.get("img_size", [256, 256]))
        if num_classes <= 0:
            num_classes = int(ckpt.get("num_classes", 0))
        adapter = build_proposed_adapter(img_size=img_size, device=device, return_inverse=False, **model_kwargs)
        adapter.model.load_state_dict(ckpt["state_dict"])
    elif isinstance(model_or_exp_dir, ProposedRegistrationAdapter):
        adapter = model_or_exp_dir
        adapter.model.to(device)
    elif isinstance(model_or_exp_dir, SpeckleCycleDiff):
        model_or_exp_dir.to(device)
        adapter = ProposedRegistrationAdapter(
            model=model_or_exp_dir,
            reg_bilinear=SpatialTransformer2d(model_or_exp_dir.img_size, mode="bilinear", padding_mode="border").to(device),
            reg_nearest=SpatialTransformer2d(model_or_exp_dir.img_size, mode="nearest", padding_mode="border").to(device),
            return_inverse=False,
        )
    else:
        raise TypeError(f"Unsupported model_or_exp_dir type: {type(model_or_exp_dir)}")

    if num_classes <= 0:
        num_classes = infer_num_classes(test_set)

    adapter.model.eval()
    n_params = sum(p.numel() for p in adapter.model.parameters())

    # Warmup + pure forward inference latency benchmark (ms/pair)
    latencies_ms: List[float] = []
    if len(test_set) > 0:
        sample0 = test_set[0]
        m0 = sample0[0].unsqueeze(0).to(device).float()
        f0 = sample0[1].unsqueeze(0).to(device).float()
        for _ in range(10 if device.type == "cuda" else 2):
            _ = adapter.forward(m0, f0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        n_bench = min(len(test_set), 16)
        for i in range(n_bench):
            si = test_set[i]
            mi = si[0].unsqueeze(0).to(device).float()
            fi = si[1].unsqueeze(0).to(device).float()
            t0 = time.perf_counter()
            _ = adapter.forward(mi, fi)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_latency_ms = float(np.mean(latencies_ms)) if latencies_ms else float("nan")
    std_latency_ms = float(np.std(latencies_ms)) if latencies_ms else float("nan")

    # Standard unified evaluation via tm2d.engine.evaluate_loader
    eval_res = evaluate_loader(
        adapter=adapter,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        identity=False,
        seg_warp=seg_warp,
        eval_ice=eval_ice,
        save_fig_dir=(os.path.join(out_dir, "figures") if save_fig else None),
        max_figs=max_fig,
        one_fig_per_pair_type=False,
        print_examples=0,
    )

    # Optional interpretable speckle-confidence gate_map plots
    gate_stats_means: List[float] = []
    if save_gate_fig and save_fig:
        gate_dir = os.path.join(out_dir, "gate_maps")
        ensure_dir(gate_dir)
        saved_g = 0
        for idx, batch in enumerate(test_loader, start=1):
            moving, fixed, moving_gt, fixed_gt, meta = batch
            moving = moving.to(device).float()
            fixed = fixed.to(device).float()
            moving_gt = moving_gt.to(device).long()
            fixed_gt = fixed_gt.to(device).long()
            out = adapter.forward(moving, fixed)
            gate_stats_means.append(float(out.aux["gate_map"].mean().item()))
            if saved_g < max_fig:
                pair_name = str(meta_first(meta, "pair_name", f"case_{idx:04d}"))
                safe_name = pair_name.replace("/", "_").replace("\\", "_")
                warped_gt = adapter.warp_seg(moving_gt, out.warp_field, num_classes=num_classes, method=seg_warp)
                has_fg = bool((moving_gt.max() > 0) or (fixed_gt.max() > 0))
                save_gate_map_figure(
                    save_path=os.path.join(gate_dir, f"{safe_name}_gate.png"),
                    moving=moving,
                    fixed=fixed,
                    out_aux=out.aux,
                    warped=out.warped,
                    case_name=pair_name,
                    fixed_gt=fixed_gt if has_fg else None,
                    warped_gt=warped_gt if has_fg else None,
                )
                saved_g += 1

    export_eval_report(
        out_dir=out_dir,
        eval_res=eval_res,
        meta={
            "mode": f"proposed/SpeckleCycleDiff({adapter.model.backbone_key})",
            "method_name": "SpeckleCycleDiff",
            "model_kwargs": model_kwargs or {
                "backbone_key": adapter.model.backbone_key,
                "use_corr_volume": adapter.model.use_corr_volume,
                "use_multiscale_pyramid": adapter.model.use_multiscale_pyramid,
                "use_dual_band_gate": adapter.model.use_dual_band_gate,
                "use_speckle_descriptor": adapter.model.use_speckle_descriptor,
                "constant_gate_alpha": adapter.model.constant_gate_alpha,
                "use_diffeomorphic_svf": adapter.model.use_diffeomorphic_svf,
                "fixed_smooth_sigma": adapter.model.fixed_smooth_sigma,
                "post_smooth_disp": adapter.model.post_smooth_disp,
            },
            "checkpoint": ckpt_path,
            "ckpt_selection": os.path.basename(ckpt_path) if ckpt_path else "in_memory",
            "test_dir": test_dir,
            "num_cases": len(test_set),
            "num_classes": num_classes,
            "seg_warp": seg_warp,
            "num_params": n_params,
            "params_m": round(n_params / 1e6, 4),
            "latency_ms_mean": round(mean_latency_ms, 3),
            "latency_ms_std": round(std_latency_ms, 3),
            "latency_ms_per_pair": round(mean_latency_ms, 3),
            "gate_alpha_mean": round(float(np.mean(gate_stats_means)), 4) if gate_stats_means else None,
        },
    )
    return {
        "eval_res": eval_res,
        "out_dir": out_dir,
        "num_params": n_params,
        "latency_ms_per_pair": mean_latency_ms,
    }


# =========================================================
# CLI Entrypoint (`python -m tm2d.proposed.trainer`)
# =========================================================
def _str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("yes", "true", "t", "y", "1"):
        return True
    if s in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'")


def _add_bool_arg(parser: argparse.ArgumentParser, name: str, default: bool, help_text: str):
    parser.add_argument(f"--{name}", nargs="?", const=True, default=default, type=_str2bool, help=help_text)
    parser.add_argument(f"--no_{name}", dest=name, action="store_false", help=f"Disable --{name}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("SpeckleCycleDiff Train & Evaluation CLI")
    p.add_argument("--mode", type=str, default="train_eval", choices=["train", "eval", "train_eval"])

    # Data
    p.add_argument("--train_dir", type=str, default="")
    p.add_argument("--val_dir", type=str, default="")
    p.add_argument("--test_dir", type=str, default="")
    p.add_argument("--triplet_manifest", type=str, default=None)
    _add_bool_arg(p, "auto_mine_triplets", True, "Auto-mine triplets from train_dir when triplet_manifest is None")
    p.add_argument("--img_size", type=int, nargs=2, default=[256, 256])
    p.add_argument("--num_classes", type=int, default=0)
    _add_bool_arg(p, "aug", False, "Enable spatially-consistent 2D ultrasound augmentation")
    _add_bool_arg(p, "cache_ram", False, "Preload dataset into compact uint8 RAM cache")
    _add_bool_arg(p, "balance_pair_types", False, "Balance sampling across pair types")
    _add_bool_arg(p, "balance_triplet_types", True, "Balance sampling across triplet types")

    # Model ablation flags
    p.add_argument("--backbone_key", type=str, default="TransMorph-Small")
    _add_bool_arg(p, "use_corr_volume", True, "Enable L2-normalized 2D local correlation cost volume + soft hint")
    _add_bool_arg(p, "use_multiscale_pyramid", True, "Enable 4-level coarse-to-fine diffeomorphic pyramid (1/8->1/4->1/2->1/1)")
    _add_bool_arg(p, "use_dual_band_gate", True, "Enable DualBandSpeckleGate")
    _add_bool_arg(p, "use_speckle_descriptor", True, "Enable physics-based ultrasound speckle descriptor")
    p.add_argument("--constant_gate_alpha", type=float, default=None, help="Fix alpha(x) to constant (e.g. 0.5) for ablation")
    _add_bool_arg(p, "use_diffeomorphic_svf", True, "Enable FP32 SVF scaling-and-squaring")
    p.add_argument("--svf_steps", type=int, default=7)
    p.add_argument("--low_band_sigma", type=float, default=1.0)
    p.add_argument("--fine_smooth_sigma", type=float, default=1.25)
    p.add_argument("--high_pass_sigma", type=float, default=0.0)
    _add_bool_arg(p, "orthogonal_high_band", False, "Subtract low-pass component from v_high")
    p.add_argument("--max_fine_disp", type=float, default=3.0)
    p.add_argument("--fixed_smooth_sigma", type=float, default=0.0)
    _add_bool_arg(p, "post_smooth_disp", True, "Post-smooth composed disp_px with fixed_smooth_sigma (False = vel-only exact Lie-group inverse)")
    _add_bool_arg(p, "half_res_only", False, "Half-res single-band ablation (when use_dual_band_gate=False)")
    _add_bool_arg(p, "use_conv_skip", True, "Use conv skip connections")
    _add_bool_arg(p, "use_trans_skip", True, "Use transformer skip connections")

    # Loss ablation flags
    p.add_argument("--sim_loss", type=str, default="ssim_lncc_mind")
    p.add_argument("--w_ssim", type=float, default=None)
    p.add_argument("--w_lncc", type=float, default=None)
    p.add_argument("--w_mind", type=float, default=None)
    p.add_argument("--lncc_wins", type=int, nargs="+", default=[11])
    p.add_argument("--lncc_scales", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    p.add_argument("--mind_radius", type=int, default=2)
    p.add_argument("--mind_scales", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    p.add_argument("--despeckle_sim_sigma", type=float, default=1.0, help="Gaussian pre-filter sigma in full-res sim loss (0 disables)")
    p.add_argument("--reg_type", type=str, default="bending", choices=["bending", "grad"])
    p.add_argument("--grad_penalty", type=str, default="l2", choices=["l1", "l2"])

    p.add_argument("--lambda_img", type=float, default=0.55)
    p.add_argument("--lambda_pyr_l3", type=float, default=0.45)
    p.add_argument("--lambda_pyr_l2", type=float, default=0.50)
    p.add_argument("--lambda_pyr_l1", type=float, default=0.50)
    p.add_argument("--lambda_coarse_sim", type=float, default=0.25)
    p.add_argument("--lambda_svf_inv_sim", type=float, default=0.25)
    p.add_argument("--lambda_dice", type=float, default=0.0)
    p.add_argument("--lambda_reg", type=float, default=0.25)
    p.add_argument("--lambda_ic", type=float, default=0.08)
    p.add_argument("--lambda_jac", type=float, default=5.0)
    p.add_argument("--lambda_trans", type=float, default=0.5)
    p.add_argument("--w_trans_flow", type=float, default=0.30)
    p.add_argument("--w_trans_img", type=float, default=0.50)
    p.add_argument("--w_trans_svf_ic", type=float, default=0.10)
    p.add_argument("--w_trans_loop", type=float, default=0.10)
    _add_bool_arg(p, "detach_short", True, "Stop-grad short-pair teacher in flow transitivity")
    p.add_argument(
        "--triplet_mode",
        type=str,
        default="transitive",
        choices=["transitive", "extra_pairs_only"],
        help="Triplet training objective: 'transitive' (flow+img+loop) or 'extra_pairs_only' (matched frame budget control)",
    )
    p.add_argument(
        "--ema_teacher_decay",
        type=float,
        default=0.0,
        help="EMA shadow teacher decay in [0, 1) (e.g. 0.99 for Xiao 2026 head-to-head; 0.0 disables)",
    )
    p.add_argument("--triplet_freq", type=int, default=1)
    p.add_argument("--triplet_batch_size", type=int, default=0)
    p.add_argument("--lambda_gate", type=float, default=0.015)
    p.add_argument("--gate_bg_weight", type=float, default=0.05)

    p.add_argument(
        "--train_sim_roi",
        type=str,
        default="sector",
        choices=["none", "sector", "heart", "heart_dilate", "heart_sector", "heart_dilate_sector"],
    )
    p.add_argument("--roi_sim_alpha", type=float, default=0.85)
    p.add_argument("--roi_dilate_kernel", type=int, default=31)

    # Optimization
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--val_batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr_schedule", type=str, default="cosine", choices=["cosine", "poly"])
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--grad_clip", type=float, default=1.0)
    _add_bool_arg(p, "amp", False, "Enable BF16 AMP on CUDA (FP32 forced for SVF/grids)")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    _add_bool_arg(p, "deterministic", False, "Enable deterministic CuDNN")
    p.add_argument("--gpu", type=int, default=0)

    # Train logging & checkpoints
    p.add_argument("--exp_name", type=str, default="speckle_cycle_diff")
    p.add_argument("--save_root", type=str, default="paper_benchmark/_tmp_ckpt")
    p.add_argument("--save_freq", type=int, default=10)
    p.add_argument("--max_keep_ckpt", type=int, default=2)
    p.add_argument("--val_interval", type=int, default=2)
    _add_bool_arg(p, "val_by_pair_type", True, "Log validation metrics by pair_type")
    p.add_argument("--print_freq", type=int, default=50)
    _add_bool_arg(p, "save_examples", False, "Save val figures during training")

    # Eval arguments
    p.add_argument("--exp_dir", type=str, default=None)
    p.add_argument("--ckpt_name", type=str, default=None)
    p.add_argument("--out_dir", type=str, default="paper_benchmark/results_registry/proposed_eval")
    p.add_argument("--seg_warp", type=str, default="bilinear_onehot", choices=["bilinear_onehot", "nearest"])
    p.add_argument("--no_ice", action="store_true")
    _add_bool_arg(p, "save_fig", True, "Save qualitative figures in eval mode")
    _add_bool_arg(p, "save_gate_fig", True, "Save speckle gate interpretability figures")
    p.add_argument("--max_fig", type=int, default=16)
    return p


def main():
    args = build_argparser().parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    exp_dir = args.exp_dir
    if args.mode in ("train", "train_eval"):
        if not args.train_dir or not args.val_dir:
            raise ValueError("--train_dir and --val_dir are required for train / train_eval modes.")
        cfg = ProposedTrainConfig(
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            test_dir=args.test_dir or None,
            triplet_manifest=args.triplet_manifest,
            auto_mine_triplets=args.auto_mine_triplets,
            img_size=tuple(args.img_size),
            num_classes=args.num_classes,
            aug=args.aug,
            cache_ram=args.cache_ram,
            balance_pair_types=args.balance_pair_types,
            balance_triplet_types=args.balance_triplet_types,
            backbone_key=args.backbone_key,
            use_corr_volume=args.use_corr_volume,
            use_multiscale_pyramid=args.use_multiscale_pyramid,
            use_dual_band_gate=args.use_dual_band_gate,
            use_speckle_descriptor=args.use_speckle_descriptor,
            constant_gate_alpha=args.constant_gate_alpha,
            use_diffeomorphic_svf=args.use_diffeomorphic_svf,
            svf_steps=args.svf_steps,
            low_band_sigma=args.low_band_sigma,
            fine_smooth_sigma=args.fine_smooth_sigma,
            high_pass_sigma=args.high_pass_sigma,
            orthogonal_high_band=args.orthogonal_high_band,
            max_fine_disp=args.max_fine_disp,
            fixed_smooth_sigma=args.fixed_smooth_sigma,
            post_smooth_disp=args.post_smooth_disp,
            half_res_only=args.half_res_only,
            use_conv_skip=args.use_conv_skip,
            use_trans_skip=args.use_trans_skip,
            sim_loss=args.sim_loss,
            w_ssim=args.w_ssim,
            w_lncc=args.w_lncc,
            w_mind=args.w_mind,
            lncc_wins=tuple(args.lncc_wins),
            lncc_scales=tuple(args.lncc_scales),
            mind_radius=args.mind_radius,
            mind_scales=tuple(args.mind_scales),
            despeckle_sim_sigma=args.despeckle_sim_sigma,
            reg_type=args.reg_type,
            grad_penalty=args.grad_penalty,
            lambda_img=args.lambda_img,
            lambda_pyr_l3=args.lambda_pyr_l3,
            lambda_pyr_l2=args.lambda_pyr_l2,
            lambda_pyr_l1=args.lambda_pyr_l1,
            lambda_coarse_sim=args.lambda_coarse_sim,
            lambda_svf_inv_sim=args.lambda_svf_inv_sim,
            lambda_dice=args.lambda_dice,
            lambda_reg=args.lambda_reg,
            lambda_ic=args.lambda_ic,
            lambda_jac=args.lambda_jac,
            lambda_trans=args.lambda_trans,
            w_trans_flow=args.w_trans_flow,
            w_trans_img=args.w_trans_img,
            w_trans_svf_ic=args.w_trans_svf_ic,
            w_trans_loop=args.w_trans_loop,
            detach_short=args.detach_short,
            triplet_mode=args.triplet_mode,
            ema_teacher_decay=args.ema_teacher_decay,
            triplet_freq=args.triplet_freq,
            triplet_batch_size=args.triplet_batch_size,
            lambda_gate=args.lambda_gate,
            gate_bg_weight=args.gate_bg_weight,
            train_sim_roi=args.train_sim_roi,
            roi_sim_alpha=args.roi_sim_alpha,
            roi_dilate_kernel=args.roi_dilate_kernel,
            epochs=args.epochs,
            batch_size=args.batch_size,
            val_batch_size=args.val_batch_size,
            lr=args.lr,
            lr_schedule=args.lr_schedule,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            amp=args.amp,
            workers=args.workers,
            seed=args.seed,
            deterministic=args.deterministic,
            gpu=args.gpu,
            exp_name=args.exp_name,
            save_root=args.save_root,
            save_freq=args.save_freq,
            max_keep_ckpt=args.max_keep_ckpt,
            val_interval=args.val_interval,
            val_by_pair_type=args.val_by_pair_type,
            print_freq=args.print_freq,
            save_examples=args.save_examples,
        )
        res = train_proposed(cfg)
        exp_dir = res["exp_dir"]

    if args.mode in ("eval", "train_eval"):
        if not args.test_dir:
            raise ValueError("--test_dir is required for eval / train_eval modes.")
        if not exp_dir:
            raise ValueError("--exp_dir is required for eval mode.")
        evaluate_proposed(
            model_or_exp_dir=exp_dir,
            test_dir=args.test_dir,
            out_dir=args.out_dir,
            ckpt_name=args.ckpt_name,
            device=device,
            num_classes=args.num_classes,
            seg_warp=args.seg_warp,
            eval_ice=(not args.no_ice),
            save_fig=args.save_fig,
            save_gate_fig=args.save_gate_fig,
            max_fig=args.max_fig,
            num_workers=max(args.workers, args.num_workers),
        )


if __name__ == "__main__":
    main()
