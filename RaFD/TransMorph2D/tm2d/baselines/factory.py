"""Unified factory and RegistrationAdapter wrappers for classical and deep 2D baselines.

Canonical keys follow `paper_benchmark/MASTER_PROTOCOL.md` Section 4.4:
  - Classical: `sitk_diff_demons`, `sitk_sym_demons`, `sitk_bspline`,
               `optflow_dis`, `optflow_farneback`
  - Deep:      `VoxelMorph2D`, `VoxelMorphDiff2D`, `LapIRN2D`, `TransMorphBSpl2D`

All common lowercase/hyphen aliases (e.g., `voxelmorph2d`, `voxelmorph_diff2d`,
`lapirn2d`, `transmorph_bspl2d`, `sitk_diffeo_demons`, `sitk_bspline_ffd`) are
resolved automatically via `canonical_baseline_name()`.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from tm2d.coords import SpatialTransformer2d, seg_to_onehot
from tm2d.engine import TrainStepConfig, train_one_epoch as _engine_train_one_epoch
from tm2d.io_utils import adjust_learning_rate
from tm2d.losses import multi_scale_smoothness, soft_dice_loss
from tm2d.metrics import AverageMeter, flow_magnitude, get_heart_bg_masks, region_mean
from tm2d.registry import RegistrationAdapter, RegistrationOutput

from .classical import (
    CLASSICAL_METADATA,
    canonical_classical_name,
    is_classical_baseline,
    list_classical_baselines,
    run_classical_baseline,
)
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
) -> Dict[str, float]:
    """Drop-in replacement for `tm2d.engine.train_one_epoch` for all deep baselines.

    - For `VoxelMorph2D`, `VoxelMorphDiff2D`, `TransMorphBSpl2D` (or when
      `use_lapirn_pyramid_loss=False`), delegates directly to `tm2d.engine.train_one_epoch`.
    - For `LapIRN2D` with `use_lapirn_pyramid_loss=True`, runs the identical bidirectional
      BF16-backbone / FP32-STN training loop using authentic 3-level Laplacian pyramid deep
      supervision (`compute_lapirn_pyramid_sim_loss`, strictly GT-mask-free when
      `cfg.lambda_dice <= 0` and `cfg.train_sim_roi in ('sector', 'none')`).
    """
    if not (use_lapirn_pyramid_loss and isinstance(adapter.model, LapIRN2D)):
        return _engine_train_one_epoch(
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
            # Forward (moving -> fixed) with authentic 3-level LapIRN pyramid similarity
            out_fwd = adapter.forward(moving, fixed)
            sim_fwd = compute_lapirn_pyramid_sim_loss(
                out_fwd,
                fixed,
                fixed_seg if cfg.train_sim_roi not in ("sector", "none") else None,
                criterion_img,
                roi_mode=cfg.train_sim_roi,
                roi_sim_alpha=cfg.roi_sim_alpha,
                roi_dilate_kernel=cfg.roi_dilate_kernel,
                level_weights=lapirn_level_weights,
                normalize_weights=True,
            )
            reg_fwd = multi_scale_smoothness(out_fwd.disp_px, criterion_reg)
            dice_fwd = (
                soft_dice_loss(adapter.warp_onehot(m_oh, out_fwd.warp_field), f_oh)
                if cfg.lambda_dice > 0 else torch.zeros((), device=device)
            )
            jac_fwd = criterion_jac(out_fwd.disp_px) if cfg.lambda_jac > 0 else torch.zeros((), device=device)

            # Backward (fixed -> moving)
            out_bwd = adapter.forward(fixed, moving)
            sim_bwd = compute_lapirn_pyramid_sim_loss(
                out_bwd,
                moving,
                moving_seg if cfg.train_sim_roi not in ("sector", "none") else None,
                criterion_img,
                roi_mode=cfg.train_sim_roi,
                roi_sim_alpha=cfg.roi_sim_alpha,
                roi_dilate_kernel=cfg.roi_dilate_kernel,
                level_weights=lapirn_level_weights,
                normalize_weights=True,
            )
            reg_bwd = multi_scale_smoothness(out_bwd.disp_px, criterion_reg)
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
