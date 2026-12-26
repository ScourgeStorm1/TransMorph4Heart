"""Backward-compatible re-export shim -> tm2d.losses."""

from tm2d.losses import (
    BendingEnergy2d,
    GlobalNCCLoss2d,
    Grad2d,
    Grad2d as Grad,
    InverseConsistencyLoss2d,
    JacobianDetLoss2d,
    LNCC2d,
    MSEMap2d,
    SSIMLNCCLoss,
    SSIMMap2d,
    SSIMMap2d as SSIM_loss,
    build_similarity_loss,
    build_sim_roi_mask,
    compute_roi_blended_sim_loss,
    multi_scale_smoothness,
    soft_dice_loss,
)

__all__ = [
    "BendingEnergy2d",
    "GlobalNCCLoss2d",
    "Grad",
    "Grad2d",
    "InverseConsistencyLoss2d",
    "JacobianDetLoss2d",
    "LNCC2d",
    "MSEMap2d",
    "SSIMLNCCLoss",
    "SSIMMap2d",
    "SSIM_loss",
    "build_similarity_loss",
    "build_sim_roi_mask",
    "compute_roi_blended_sim_loss",
    "multi_scale_smoothness",
    "soft_dice_loss",
]
