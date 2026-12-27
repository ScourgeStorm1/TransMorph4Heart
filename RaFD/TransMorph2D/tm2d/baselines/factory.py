"""Unified factory, adapters, and plug-in triplet training engine for 2D baselines.

Canonical keys follow `paper_benchmark/MASTER_PROTOCOL.md` Section 4.4 + Route B:
  - Classical: `sitk_diff_demons`, `sitk_sym_demons`, `sitk_bspline`,
               `optflow_dis`, `optflow_farneback`
  - Deep:      `VoxelMorph2D`, `VoxelMorphDiff2D`, `LapIRN2D`, `TransMorphBSpl2D`, `CorrMLP2D`

All common lowercase/hyphen aliases are resolved automatically via `canonical_baseline_name()`.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tm2d.coords import SpatialTransformer2d, seg_to_onehot
from tm2d.engine import TrainStepConfig, train_one_epoch as _engine_train_one_epoch
from tm2d.io_utils import adjust_learning_rate
from tm2d.losses import compute_roi_blended_sim_loss, multi_scale_smoothness, soft_dice_loss
from tm2d.metrics import AverageMeter, flow_magnitude, get_heart_bg_masks, region_mean
from tm2d.registry import RegistrationAdapter, RegistrationOutput

from .classical import (
    CLASSICAL_METADATA,
    canonical_classical_name,
    is_classical_baseline,
    list_classical_baselines,
    run_classical_baseline,
)
from .corrmlp import CorrMLP2D
from .lapirn import LapIRN2D, compute_lapirn_pyramid_sim_loss
from .transmorph_bspl import TransMorphBSpl2D
from .voxelmorph import VoxelMorph2D, VoxelMorphDiff2D


DEEP_BASELINE_SPECS: Dict[str, Dict[str, Any]] = {
    "VoxelMorph2D": {
        "cls": VoxelMorph2D,
        "backbone": "basic",
        "diffeomorphic": False,
        "recommended_reg": "bending (lambda_reg=1.0) or grad (lambda_reg=0.3)",
        "citation": "Balakrishnan et al., IEEE TMI 2019",
    },
    "VoxelMorphDiff2D": {
        "cls": VoxelMorphDiff2D,
        "backbone": "diff",
        "diffeomorphic": True,
        "recommended_reg": "built-in KL prior (lambda_reg=0.01, matching TransMorphDiff-Small)",
        "citation": "Dalca et al., MedIA 2019",
    },
    "LapIRN2D": {
        "cls": LapIRN2D,
        "backbone": "basic",
        "diffeomorphic": False,
        "recommended_reg": "bending (lambda_reg=1.0) + 3-level pyramid sim via train_baseline_one_epoch",
        "citation": "Mok & Chung, MICCAI 2020",
    },
    "TransMorphBSpl2D": {
        "cls": TransMorphBSpl2D,
        "backbone": "basic",
        "diffeomorphic": False,
        "recommended_reg": "bending (lambda_reg=1.0) or grad (lambda_reg=0.3)",
        "citation": "Chen et al., MedIA 2022 (TransMorph-BSpl)",
    },
    "CorrMLP2D": {
        "cls": CorrMLP2D,
        "backbone": "basic",
        "diffeomorphic": True,
        "recommended_reg": "bending (lambda_reg=1.0) + 4-level pyramid sim via train_baseline_one_epoch",
        "citation": "Meng et al., CVPR 2024 (CorrMLP)",
    },
}

_DEEP_ALIASES: Dict[str, str] = {
    "voxelmorph": "VoxelMorph2D",
    "voxelmorph2d": "VoxelMorph2D",
    "voxelmorph_2d": "VoxelMorph2D",
    "vxm": "VoxelMorph2D",
    "vxm2d": "VoxelMorph2D",
    "voxelmorph_diff": "VoxelMorphDiff2D",
    "voxelmorph_diff2d": "VoxelMorphDiff2D",
    "voxelmorph_diff_2d": "VoxelMorphDiff2D",
    "voxelmorphdiff": "VoxelMorphDiff2D",
    "voxelmorphdiff2d": "VoxelMorphDiff2D",
    "vxm_diff": "VoxelMorphDiff2D",
    "vxm_diff2d": "VoxelMorphDiff2D",
    "lapirn": "LapIRN2D",
    "lapirn2d": "LapIRN2D",
    "lapirn_2d": "LapIRN2D",
    "transmorph_bspl": "TransMorphBSpl2D",
    "transmorph_bspl2d": "TransMorphBSpl2D",
    "transmorph_bspl_2d": "TransMorphBSpl2D",
    "transmorphbspl": "TransMorphBSpl2D",
    "transmorphbspl2d": "TransMorphBSpl2D",
    "tm_bspl": "TransMorphBSpl2D",
    "tmbspl2d": "TransMorphBSpl2D",
    "corrmlp": "CorrMLP2D",
    "corrmlp2d": "CorrMLP2D",
    "corrmlp_2d": "CorrMLP2D",
}


@dataclass
class BaselineConfig:
    """Lightweight serializable config attached to RegistrationAdapter.config."""

    name: str
    kind: str
    backbone: str
    img_size: Tuple[int, int]
    kwargs: Dict[str, Any] = field(default_factory=dict)


class _DummyModule(nn.Module):
    """Zero-parameter module placeholder for classical baselines inside evaluate_loader."""

    def __init__(self):
        super().__init__()


class BaselineRegistrationAdapter(RegistrationAdapter):
    """RegistrationAdapter subclass for deep 2D baseline models.

    Guarantees 100% compatibility with `tm2d.engine.train_one_epoch` and
    `tm2d.engine.evaluate_loader` using FP32 pixel-displacement warping.
    """

    def __init__(
        self,
        model: nn.Module,
        config: BaselineConfig,
        backbone: str,
        reg_bilinear: nn.Module,
        reg_nearest: nn.Module,
    ):
        super().__init__(
            model=model,
            config=config,
            backbone=backbone,
            reg_bilinear=reg_bilinear,
            reg_nearest=reg_nearest,
        )

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor) -> RegistrationOutput:
        if hasattr(self.model, "forward_with_aux"):
            warped, disp_px, aux = self.model.forward_with_aux(moving, fixed)
            return RegistrationOutput(
                warped=warped,
                warp_field=disp_px,
                disp_px=disp_px.float(),
                aux=aux,
            )
        warped, disp_px = self.model((moving, fixed))
        return RegistrationOutput(
            warped=warped,
            warp_field=disp_px,
            disp_px=disp_px.float(),
            aux={},
        )


class ClassicalRegistrationAdapter(RegistrationAdapter):
    """RegistrationAdapter wrapper for training-free CPU classical registration baselines.

    Allows evaluating classical baselines directly through `tm2d.engine.evaluate_loader`
    and `export_eval_report` with identical warping, metrics, and diagnostic figures.
    """

    def __init__(
        self,
        method_name: str,
        config: BaselineConfig,
        reg_bilinear: nn.Module,
        reg_nearest: nn.Module,
        method_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            model=_DummyModule(),
            config=config,
            backbone="basic",
            reg_bilinear=reg_bilinear,
            reg_nearest=reg_nearest,
        )
        self.method_name = method_name
        self.method_kwargs = dict(method_kwargs or {})

    @torch.no_grad()
    def forward(self, moving: torch.Tensor, fixed: torch.Tensor) -> RegistrationOutput:
        device = moving.device
        bsz = moving.shape[0]
        disps = []
        for b in range(bsz):
            m_np = moving[b, 0].detach().cpu().float().numpy()
            f_np = fixed[b, 0].detach().cpu().float().numpy()
            d_np = run_classical_baseline(self.method_name, m_np, f_np, **self.method_kwargs)
            disps.append(torch.from_numpy(d_np))
        disp_px = torch.stack(disps, dim=0).to(device=device, dtype=torch.float32)
        warped = self.reg_bilinear(moving.float(), disp_px)
        return RegistrationOutput(
            warped=warped,
            warp_field=disp_px,
            disp_px=disp_px,
            aux={},
        )


def _normalize_key(name: str) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def canonical_baseline_name(name: str) -> str:
    """Resolve any deep or classical baseline name/alias to its canonical identifier."""
    norm = _normalize_key(name)
    if norm in _DEEP_ALIASES:
        return _DEEP_ALIASES[norm]
    if is_classical_baseline(name):
        return canonical_classical_name(name)
    raise KeyError(
        f"Unknown baseline '{name}'. Available deep: {list(DEEP_BASELINE_SPECS.keys())}; "
        f"classical: {list_classical_baselines()}"
    )


def list_baselines(kind: str = "all") -> List[str]:
    """List registered canonical baseline names (`kind` in {'all', 'deep', 'classical'})."""
    k = str(kind).lower()
    if k == "deep":
        return list(DEEP_BASELINE_SPECS.keys())
    if k == "classical":
        return list_classical_baselines()
    if k == "all":
        return list_classical_baselines() + list(DEEP_BASELINE_SPECS.keys())
    raise ValueError(f"Unsupported kind='{kind}'. Expected 'all', 'deep', or 'classical'.")


def count_parameters(
    model_or_adapter: Union[nn.Module, RegistrationAdapter],
    trainable_only: bool = True,
) -> int:
    """Count total (or trainable) parameters of a model or RegistrationAdapter."""
    module = model_or_adapter.model if isinstance(model_or_adapter, RegistrationAdapter) else model_or_adapter
    if trainable_only:
        return int(sum(p.numel() for p in module.parameters() if p.requires_grad))
    return int(sum(p.numel() for p in module.parameters()))


def build_baseline_system(
    name: str,
    img_size: Tuple[int, int] = (256, 256),
    device: Optional[Union[str, torch.device]] = None,
    **kwargs,
) -> RegistrationAdapter:
    """Build a classical or deep 2D baseline wrapped in a `RegistrationAdapter`.

    Compatible with `tm2d.engine.train_one_epoch` (for deep baselines) and
    `tm2d.engine.evaluate_loader` (for both classical and deep baselines).
    """
    canon = canonical_baseline_name(name)
    size_hw = (int(img_size[0]), int(img_size[1]))
    dev = torch.device(device) if device is not None else torch.device("cpu")

    reg_bilinear = SpatialTransformer2d(size_hw, mode="bilinear", padding_mode="border").to(dev)
    reg_nearest = SpatialTransformer2d(size_hw, mode="nearest", padding_mode="border").to(dev)

    if canon in DEEP_BASELINE_SPECS:
        spec = DEEP_BASELINE_SPECS[canon]
        model = spec["cls"](img_size=size_hw, **kwargs).to(dev)
        cfg = BaselineConfig(
            name=canon,
            kind="deep",
            backbone=spec["backbone"],
            img_size=size_hw,
            kwargs=dict(kwargs),
        )
        return BaselineRegistrationAdapter(
            model=model,
            config=cfg,
            backbone=spec["backbone"],
            reg_bilinear=reg_bilinear,
            reg_nearest=reg_nearest,
        )

    cfg = BaselineConfig(
        name=canon,
        kind="classical",
        backbone="basic",
        img_size=size_hw,
        kwargs=dict(kwargs),
    )
    return ClassicalRegistrationAdapter(
        method_name=canon,
        config=cfg,
        reg_bilinear=reg_bilinear,
        reg_nearest=reg_nearest,
        method_kwargs=kwargs,
    )


def summarize_baselines(img_size: Tuple[int, int] = (256, 256)) -> Dict[str, Dict[str, Any]]:
    """Return metadata and parameter counts for all registered baselines."""
    summary: Dict[str, Dict[str, Any]] = {}
    for cname in list_classical_baselines():
        meta = CLASSICAL_METADATA.get(cname, {})
        summary[cname] = {
            "kind": "classical",
            "backbone": "basic",
            "params": 0,
            "params_m": 0.0,
            "diffeomorphic": bool(meta.get("diffeomorphic", False)),
            "citation": meta.get("citation", ""),
        }
    for dname, spec in DEEP_BASELINE_SPECS.items():
        adapter = build_baseline_system(dname, img_size=img_size, device="cpu")
        n_params = count_parameters(adapter, trainable_only=True)
        summary[dname] = {
            "kind": "deep",
            "backbone": spec["backbone"],
            "params": n_params,
            "params_m": round(n_params / 1e6, 4),
            "diffeomorphic": bool(spec["diffeomorphic"]),
            "recommended_reg": spec["recommended_reg"],
            "citation": spec["citation"],
        }
    return summary


def _compute_corrmlp_pyramid_sim_loss(
    out: RegistrationOutput,
    fixed: torch.Tensor,
    fixed_seg: Optional[torch.Tensor],
    criterion_img: nn.Module,
    roi_mode: str = "sector",
    roi_sim_alpha: float = 0.8,
    roi_dilate_kernel: int = 31,
    level_weights: Sequence[float] = (0.15, 0.25, 0.50, 1.00),
) -> torch.Tensor:
    """4-level coarse-to-fine pyramid similarity loss for CorrMLP2D (1/8, 1/4, 1/2, 1/1).

    Strictly GT-mask-free (bitwise invariant to `fixed_seg`) when `roi_mode in ('sector', 'none')`.
    """
    aux = getattr(out, "aux", None) or {}
    if "warped_lv3" not in aux or "warped_lv2" not in aux or "warped_lv1" not in aux:
        return compute_lapirn_pyramid_sim_loss(
            out, fixed, fixed_seg, criterion_img,
            roi_mode=roi_mode, roi_sim_alpha=roi_sim_alpha, roi_dilate_kernel=roi_dilate_kernel,
        )

    w3, w2, w1, w0 = [float(w) for w in level_weights]
    w_sum = w3 + w2 + w1 + w0
    mask_free = str(roi_mode).lower() in ("sector", "none")

    def _seg_for_scale(target_img: torch.Tensor, down_factor: int) -> Tuple[torch.Tensor, int]:
        if mask_free or fixed_seg is None:
            return torch.zeros(
                (target_img.shape[0], 1, target_img.shape[2], target_img.shape[3]),
                device=target_img.device,
                dtype=torch.long,
            ), 1
        seg = fixed_seg.unsqueeze(1) if fixed_seg.dim() == 3 else fixed_seg
        if seg.shape[-2:] != target_img.shape[-2:]:
            seg = F.interpolate(seg.float(), size=target_img.shape[-2:], mode="nearest").long()
        k_scaled = max(3, int(round(roi_dilate_kernel / float(down_factor))) | 1)
        return seg, k_scaled

    f1 = aux.get("fixed_lv1", F.avg_pool2d(fixed.float(), kernel_size=2, stride=2))
    f2 = aux.get("fixed_lv2", F.avg_pool2d(f1, kernel_size=2, stride=2))
    f3 = aux.get("fixed_lv3", F.avg_pool2d(f2, kernel_size=2, stride=2))

    s0, k0 = _seg_for_scale(fixed, 1)
    s1, k1 = _seg_for_scale(f1, 2)
    s2, k2 = _seg_for_scale(f2, 4)
    s3, k3 = _seg_for_scale(f3, 8)

    l0 = compute_roi_blended_sim_loss(out.warped, fixed, s0, criterion_img, roi_mode, roi_sim_alpha, k0)
    l1 = compute_roi_blended_sim_loss(aux["warped_lv1"], f1, s1, criterion_img, roi_mode, roi_sim_alpha, k1)
    l2 = compute_roi_blended_sim_loss(aux["warped_lv2"], f2, s2, criterion_img, roi_mode, roi_sim_alpha, k2)
    l3 = compute_roi_blended_sim_loss(aux["warped_lv3"], f3, s3, criterion_img, roi_mode, roi_sim_alpha, k3)
    return (w3 * l3 + w2 * l2 + w1 * l1 + w0 * l0) / max(w_sum, 1e-8)


def train_baseline_one_epoch(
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
    use_lapirn_pyramid_loss: bool = True,
    lapirn_level_weights: Sequence[float] = (0.25, 0.5, 1.0),
    triplet_loader=None,
    triplet_iter=None,
    criterion_trans=None,
    lambda_trans: float = 0.0,
    triplet_freq: int = 1,
) -> Union[Dict[str, float], Tuple[Dict[str, float], Any]]:
    """Drop-in training epoch for all deep baselines with optional plug-in Phase-Transitive Triplets.

    - For `VoxelMorph2D`, `VoxelMorphDiff2D`, `TransMorphBSpl2D` without triplets, delegates
      directly to `tm2d.engine.train_one_epoch` and returns `stats` (dict).
    - For `LapIRN2D` (3-level) and `CorrMLP2D` (4-level) with `use_lapirn_pyramid_loss=True`,
      uses authentic multi-scale pyramid deep supervision (strictly GT-mask-free when
      `cfg.lambda_dice <= 0` and `cfg.train_sim_roi in ('sector', 'none')`).
    - When `triplet_loader is not None and lambda_trans > 0.0`, performs the exact same
      split-backward cardiac-cycle triplet distillation step as `SpeckleCycleDiff`/`PhaseCycleDiff`
      (`TransitiveCycleLoss` + `0.25 * lambda_reg * t_reg + 0.25 * lambda_jac * t_jac`) on
      `(img_a, img_b, img_c)` after `pair_loss.backward()`.
    - Return value (100% backward-compatible):
        * If `triplet_loader is None`: returns `stats` (`Dict[str, float]`).
        * If `triplet_loader is not None`: returns `(stats, triplet_iter)`.
    """
    is_lapirn = isinstance(adapter.model, LapIRN2D)
    is_corrmlp = isinstance(adapter.model, CorrMLP2D)
    use_pyramid = bool(use_lapirn_pyramid_loss and (is_lapirn or is_corrmlp))
    want_trans = bool(triplet_loader is not None and float(lambda_trans) > 0.0)

    if not use_pyramid and not want_trans:
        stats = _engine_train_one_epoch(
            adapter=adapter,
            train_loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            criterion_img=criterion_img,
            criterion_reg=criterion_reg,
            criterion_ic=criterion_ic,
            criterion_jac=criterion_jac,
            cfg=cfg,
            device=device,
            epoch=epoch,
            max_epochs=max_epochs,
            init_lr=init_lr,
        )
        return (stats, triplet_iter) if triplet_loader is not None else stats

    if want_trans and criterion_trans is None:
        from tm2d.proposed.losses import TransitiveCycleLoss

        has_analytic_inv = bool(is_corrmlp and getattr(adapter.model, "use_svf", False))
        criterion_trans = TransitiveCycleLoss(
            w_flow=0.30,
            w_img=0.50,
            w_svf_cycle=0.10 if has_analytic_inv else 0.0,
            w_loop=0.10,
            detach_short=True,
            use_sector_mask=True,
        ).to(device)

    adapter.model.train()
    current_lr = adjust_learning_rate(optimizer, epoch, max_epochs, init_lr, schedule=cfg.lr_schedule)

    meters = {
        k: AverageMeter()
        for k in (
            "loss", "sim_loss", "dice_loss", "reg_loss", "ic_loss", "jac_loss",
            "trans_loss", "trans_flow", "trans_img", "trans_svf_ic", "trans_loop",
            "disp_abs_mean_px", "disp_heart_mean_px", "disp_bg_mean_px", "disp_heart_bg_ratio",
        )
    }

    use_amp = bool(cfg.amp and device.type == "cuda")
    use_bf16 = bool(use_amp and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(use_amp and not use_bf16)
    t_freq = max(1, int(triplet_freq))
    use_siamese = hasattr(adapter.model, "encode_image") and hasattr(adapter.model, "decode_pair")
    mask_free_roi = str(cfg.train_sim_roi).lower() in ("sector", "none")

    def _pair_sim(out_obj: RegistrationOutput, target_img: torch.Tensor, target_seg: torch.Tensor) -> torch.Tensor:
        seg_arg = None if mask_free_roi else target_seg
        if use_pyramid and is_corrmlp:
            return _compute_corrmlp_pyramid_sim_loss(
                out_obj, target_img, seg_arg, criterion_img,
                roi_mode=cfg.train_sim_roi, roi_sim_alpha=cfg.roi_sim_alpha,
                roi_dilate_kernel=cfg.roi_dilate_kernel,
            )
        if use_pyramid and is_lapirn:
            return compute_lapirn_pyramid_sim_loss(
                out_obj, target_img, seg_arg, criterion_img,
                roi_mode=cfg.train_sim_roi, roi_sim_alpha=cfg.roi_sim_alpha,
                roi_dilate_kernel=cfg.roi_dilate_kernel,
                level_weights=lapirn_level_weights, normalize_weights=True,
            )
        return compute_roi_blended_sim_loss(
            out_obj.warped, target_img, target_seg, criterion_img,
            roi_mode=cfg.train_sim_roi, roi_sim_alpha=cfg.roi_sim_alpha,
            roi_dilate_kernel=cfg.roi_dilate_kernel,
        )

    def _pair_reg(out_obj: RegistrationOutput) -> torch.Tensor:
        if adapter.backbone == "diff" and out_obj.aux.get("reg_loss") is not None:
            return out_obj.aux["reg_loss"]
        return multi_scale_smoothness(out_obj.disp_px, criterion_reg)

    for idx, batch in enumerate(train_loader, start=1):
        moving, fixed, moving_seg, fixed_seg = [t.to(device, non_blocking=True) for t in batch]
        moving, fixed = moving.float(), fixed.float()
        moving_seg, fixed_seg = moving_seg.long(), fixed_seg.long()

        optimizer.zero_grad(set_to_none=True)
        m_oh = seg_to_onehot(moving_seg, cfg.num_classes) if cfg.lambda_dice > 0 else None
        f_oh = seg_to_onehot(fixed_seg, cfg.num_classes) if cfg.lambda_dice > 0 else None

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            if use_siamese:
                enc_m = adapter.model.encode_image(moving)
                enc_f = adapter.model.encode_image(fixed)
                w_fwd, d_fwd, aux_fwd = adapter.model.decode_pair(enc_m, enc_f, return_inverse=False, return_pyramid_warps=use_pyramid)
                out_fwd = RegistrationOutput(warped=w_fwd, warp_field=d_fwd, disp_px=d_fwd.float(), aux=aux_fwd)
                w_bwd, d_bwd, aux_bwd = adapter.model.decode_pair(enc_f, enc_m, return_inverse=False, return_pyramid_warps=use_pyramid)
                out_bwd = RegistrationOutput(warped=w_bwd, warp_field=d_bwd, disp_px=d_bwd.float(), aux=aux_bwd)
            else:
                out_fwd = adapter.forward(moving, fixed)
                out_bwd = adapter.forward(fixed, moving)

            sim_fwd = _pair_sim(out_fwd, fixed, fixed_seg)
            reg_fwd = _pair_reg(out_fwd)
            dice_fwd = (
                soft_dice_loss(adapter.warp_onehot(m_oh, out_fwd.warp_field), f_oh)
                if cfg.lambda_dice > 0 else torch.zeros((), device=device)
            )
            jac_fwd = criterion_jac(out_fwd.disp_px) if cfg.lambda_jac > 0 else torch.zeros((), device=device)

            sim_bwd = _pair_sim(out_bwd, moving, moving_seg)
            reg_bwd = _pair_reg(out_bwd)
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

            pair_loss = (
                cfg.lambda_img * sim_loss
                + cfg.lambda_dice * dice_loss
                + cfg.lambda_reg * reg_loss
                + cfg.lambda_ic * ic_loss
                + cfg.lambda_jac * jac_loss
            )

        with torch.no_grad():
            mag_f = flow_magnitude(out_fwd.disp_px)
            hf, bf = get_heart_bg_masks(fixed_seg.float())
            mag_b = flow_magnitude(out_bwd.disp_px)
            hb, bb = get_heart_bg_masks(moving_seg.float())

            disp_abs = 0.5 * (out_fwd.disp_px.abs().mean().item() + out_bwd.disp_px.abs().mean().item())
            disp_h = 0.5 * (region_mean(mag_f, hf).item() + region_mean(mag_b, hb).item())
            disp_bg = 0.5 * (region_mean(mag_f, bf).item() + region_mean(mag_b, bb).item())
            ratio = disp_h / max(disp_bg, 1e-6)

        total_loss_val = float(pair_loss.detach().item())
        sim_val = float(sim_loss.detach().item())
        dice_val = float(dice_loss.detach().item())
        reg_val = float(reg_loss.detach().item())
        ic_val = float(ic_loss.detach().item())
        jac_val = float(jac_loss.detach().item())

        # Split backward: accumulate pair gradients & release pair activations before triplet pass
        if use_scaler:
            scaler.scale(pair_loss).backward()
        else:
            pair_loss.backward()
        del out_fwd, out_bwd, pair_loss
        if use_siamese:
            del enc_m, enc_f

        # Optional plug-and-play Phase-Transitive Cardiac Cycle Consistency step on (A, B, C)
        trans_stats = {"trans_total": 0.0, "trans_flow": 0.0, "trans_img": 0.0, "trans_svf_ic": 0.0, "trans_loop": 0.0}
        if want_trans and ((idx - 1) % t_freq == 0):
            if triplet_iter is None:
                triplet_iter = iter(triplet_loader)
            try:
                t_batch = next(triplet_iter)
            except StopIteration:
                triplet_iter = iter(triplet_loader)
                t_batch = next(triplet_iter)

            img_a, img_b, img_c = [t.to(device, non_blocking=True).float() for t in t_batch[:3]]
            want_inv = bool(is_corrmlp and getattr(adapter.model, "use_svf", False))
            need_ca_rev = bool(getattr(criterion_trans, "w_loop", 0.0) > 0.0 and not want_inv)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                if use_siamese:
                    enc_a = adapter.model.encode_image(img_a)
                    enc_b = adapter.model.encode_image(img_b)
                    enc_c = adapter.model.encode_image(img_c)
                    _, disp_ab, aux_ab = adapter.model.decode_pair(enc_a, enc_b, return_inverse=want_inv, return_pyramid_warps=False)
                    _, disp_bc, aux_bc = adapter.model.decode_pair(enc_b, enc_c, return_inverse=want_inv, return_pyramid_warps=False)
                    _, disp_ac, aux_ac = adapter.model.decode_pair(enc_a, enc_c, return_inverse=want_inv, return_pyramid_warps=False)
                    disp_ba_inv = aux_ab.get("disp_inv_px")
                    disp_cb_inv = aux_bc.get("disp_inv_px")
                    disp_ca_inv = aux_ac.get("disp_inv_px")
                    if need_ca_rev and disp_ca_inv is None:
                        _, disp_ca_inv, _ = adapter.model.decode_pair(enc_c, enc_a, return_inverse=False, return_pyramid_warps=False)
                else:
                    o_ab = adapter.forward(img_a, img_b)
                    o_bc = adapter.forward(img_b, img_c)
                    o_ac = adapter.forward(img_a, img_c)
                    disp_ab, disp_bc, disp_ac = o_ab.disp_px, o_bc.disp_px, o_ac.disp_px
                    disp_ba_inv = o_ab.aux.get("disp_inv_px")
                    disp_cb_inv = o_bc.aux.get("disp_inv_px")
                    disp_ca_inv = o_ac.aux.get("disp_inv_px")
                    if need_ca_rev and disp_ca_inv is None:
                        disp_ca_inv = adapter.forward(img_c, img_a).disp_px

            with torch.amp.autocast(device_type=device.type, enabled=False):
                trans_loss, trans_stats = criterion_trans(
                    img_a=img_a,
                    img_c=img_c,
                    disp_ab=disp_ab,
                    disp_bc=disp_bc,
                    disp_ac=disp_ac,
                    criterion_img=criterion_img,
                    disp_ba_inv=disp_ba_inv,
                    disp_cb_inv=disp_cb_inv,
                    disp_ca_inv=disp_ca_inv,
                )
                t_reg = (
                    (criterion_reg(disp_ab) + criterion_reg(disp_bc) + criterion_reg(disp_ac)) / 3.0
                    if cfg.lambda_reg > 0
                    else torch.zeros((), device=device, dtype=torch.float32)
                )
                t_jac = (
                    (criterion_jac(disp_ab) + criterion_jac(disp_bc) + criterion_jac(disp_ac)) / 3.0
                    if cfg.lambda_jac > 0
                    else torch.zeros((), device=device, dtype=torch.float32)
                )
                triplet_loss = float(lambda_trans) * (
                    trans_loss + 0.25 * cfg.lambda_reg * t_reg + 0.25 * cfg.lambda_jac * t_jac
                )

            total_loss_val += float(triplet_loss.detach().item())
            if use_scaler:
                scaler.scale(triplet_loss).backward()
            else:
                triplet_loss.backward()
            del disp_ab, disp_bc, disp_ac, disp_ba_inv, disp_cb_inv, disp_ca_inv, triplet_loss
            if use_siamese:
                del enc_a, enc_b, enc_c, aux_ab, aux_bc, aux_ac
            else:
                del o_ab, o_bc, o_ac

        if use_scaler:
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), cfg.grad_clip)
            optimizer.step()

        bsz = moving.size(0)
        meters["loss"].update(total_loss_val, bsz)
        meters["sim_loss"].update(sim_val, bsz)
        meters["dice_loss"].update(dice_val, bsz)
        meters["reg_loss"].update(reg_val, bsz)
        meters["ic_loss"].update(ic_val, bsz)
        meters["jac_loss"].update(jac_val, bsz)
        meters["trans_loss"].update(trans_stats["trans_total"], bsz)
        meters["trans_flow"].update(trans_stats["trans_flow"], bsz)
        meters["trans_img"].update(trans_stats["trans_img"], bsz)
        meters["trans_svf_ic"].update(trans_stats["trans_svf_ic"], bsz)
        meters["trans_loop"].update(trans_stats["trans_loop"], bsz)
        meters["disp_abs_mean_px"].update(disp_abs, bsz)
        meters["disp_heart_mean_px"].update(disp_h, bsz)
        meters["disp_bg_mean_px"].update(disp_bg, bsz)
        meters["disp_heart_bg_ratio"].update(ratio, bsz)

        if cfg.print_freq > 0 and (idx % cfg.print_freq == 0 or idx == len(train_loader)):
            trans_msg = f" trans={trans_stats['trans_total']:.4f}" if want_trans else ""
            print(
                f"Epoch [{epoch:04d}/{max_epochs:04d}] Iter [{idx:04d}/{len(train_loader):04d}] "
                f"loss={total_loss_val:.5f} sim={sim_val:.5f} dice={dice_val:.5f}"
                f"{trans_msg} reg={reg_val:.5f} ic={ic_val:.5f} jac={jac_val:.5f} "
                f"|u|={disp_abs:.3f}px H/BG={ratio:.2f}"
            )

    stats = {k: v.avg for k, v in meters.items()}
    stats["lr"] = current_lr
    return (stats, triplet_iter) if triplet_loader is not None else stats
