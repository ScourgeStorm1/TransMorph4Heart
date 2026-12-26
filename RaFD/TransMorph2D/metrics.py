"""Backward-compatible re-export shim -> tm2d.{metrics,coords,viz}."""

from tm2d.coords import seg_to_onehot, to_pixel_displacement, warp_with_pixel_flow
from tm2d.metrics import (
    AverageMeter,
    MetricTracker,
    dice_mean_strict,
    flow_magnitude,
    get_heart_bg_masks,
    global_ncc_metric,
    hd95_assd_binary,
    inverse_consistency_error,
    jacobian_determinant_2d,
    jacobian_stats,
    local_ncc_metric,
    mae_metric,
    mse_metric,
    region_mean,
    seg_metrics_multiclass,
)
from tm2d.viz import save_registration_figure

__all__ = [
    "AverageMeter",
    "MetricTracker",
    "dice_mean_strict",
    "flow_magnitude",
    "get_heart_bg_masks",
    "global_ncc_metric",
    "hd95_assd_binary",
    "inverse_consistency_error",
    "jacobian_determinant_2d",
    "jacobian_stats",
    "local_ncc_metric",
    "mae_metric",
    "mse_metric",
    "region_mean",
    "save_registration_figure",
    "seg_metrics_multiclass",
    "seg_to_onehot",
    "to_pixel_displacement",
    "warp_with_pixel_flow",
]
