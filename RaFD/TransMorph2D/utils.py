"""Slim 2D compatibility utilities (delegates core warping/meters to tm2d)."""

import numpy as np
import torch.nn as nn

from tm2d.coords import SpatialTransformer2d as SpatialTransformer
from tm2d.metrics import AverageMeter


class register_model(nn.Module):
    """Legacy wrapper expecting forward([img, flow])."""

    def __init__(self, img_size=(256, 256), mode="bilinear"):
        super().__init__()
        self.spatial_trans = SpatialTransformer(img_size, mode=mode)

    def forward(self, x):
        return self.spatial_trans(x[0], x[1])


def jacobian_determinant_vxm(disp: np.ndarray) -> np.ndarray:
    """NumPy 2D Jacobian determinant helper for [2, H, W] displacement arrays."""
    d = disp.transpose(1, 2, 0)
    volshape = d.shape[:-1]
    assert len(volshape) == 2, "Expected 2D displacement field [2, H, W]"
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in volshape], indexing="ij"), axis=-1)
    J = np.gradient(d + grid)
    dfdx, dfdy = J[0], J[1]
    return dfdx[..., 0] * dfdy[..., 1] - dfdy[..., 0] * dfdx[..., 1]


__all__ = ["AverageMeter", "SpatialTransformer", "jacobian_determinant_vxm", "register_model"]
