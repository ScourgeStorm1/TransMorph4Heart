"""Model factory and unified registration adapter for basic & diffeomorphic 2D TransMorph."""

import copy
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from .coords import SpatialTransformer2d, seg_to_onehot, to_pixel_displacement


@dataclass
class RegistrationOutput:
    warped: torch.Tensor       # [B, 1, H, W] warped moving image
    warp_field: torch.Tensor   # field accepted by adapter.warp(...)
    disp_px: torch.Tensor      # [B, 2, H, W] TRUE pixel displacement (ch0=dH, ch1=dW)
    aux: Dict[str, Any]        # backbone-specific auxiliary terms (e.g. diff KL loss)


class RegistrationAdapter:
    """
    Hides API differences between `basic` TransMorph and `diff` TransMorphDiff behind
    a single consistent interface: forward(), warp(), and warp_seg().
    """

    def __init__(
        self,
        model: nn.Module,
        config: Any,
        backbone: str,
        reg_bilinear: nn.Module,
        reg_nearest: nn.Module,
    ):
        self.model = model
        self.config = config
        self.backbone = backbone
        self.reg_bilinear = reg_bilinear
        self.reg_nearest = reg_nearest

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor) -> RegistrationOutput:
        if self.backbone == "basic":
            x_in = torch.cat((moving, fixed), dim=1)
            warped, flow = self.model(x_in)
            return RegistrationOutput(warped=warped, warp_field=flow, disp_px=flow.float(), aux={})

        if self.backbone == "diff":
            warped, deform_field, disp_norm = self.model((moving, fixed))
            disp_px = to_pixel_displacement(disp_norm, backbone="diff")
            aux = {
                "disp_norm": disp_norm,
                "reg_loss": self.model.scale_reg_loss() if hasattr(self.model, "scale_reg_loss") else None,
            }
            return RegistrationOutput(warped=warped, warp_field=deform_field, disp_px=disp_px, aux=aux)

        raise ValueError(f"Unsupported backbone: {self.backbone}")

    def warp(self, src: torch.Tensor, warp_field: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
        warper = self.reg_bilinear if mode == "bilinear" else self.reg_nearest
        if self.backbone == "basic":
            return warper(src, warp_field)
        if self.backbone == "diff":
            return warper(src, warp_field)
        raise ValueError(f"Unsupported backbone: {self.backbone}")

    def warp_seg(
        self,
        seg: torch.Tensor,
        warp_field: torch.Tensor,
        num_classes: int,
        method: str = "bilinear_onehot",
    ) -> torch.Tensor:
        """Warp integer segmentation [B, 1, H, W] -> integer [B, 1, H, W]."""
        if method == "bilinear_onehot":
            oh = seg_to_onehot(seg, num_classes)
            soft = self.warp(oh, warp_field, mode="bilinear")
            return torch.argmax(soft, dim=1, keepdim=True).long()
        if method == "nearest":
            return self.warp(seg.float(), warp_field, mode="nearest").round().long()
        raise ValueError(f"Unsupported seg warp method: {method}")

    def warp_onehot(self, seg_onehot: torch.Tensor, warp_field: torch.Tensor) -> torch.Tensor:
        return self.warp(seg_onehot, warp_field, mode="bilinear")


def build_registration_system(
    backbone: str,
    model_key: str,
    img_size: Tuple[int, int],
    device: torch.device,
    flow_smooth_sigma: float = 0.0,
) -> RegistrationAdapter:
    """Build a 2D TransMorph model and matching warpers wrapped in a RegistrationAdapter."""
    if backbone == "basic":
        from models.TransMorph import CONFIGS as CONFIGS_TM, TransMorph

        if model_key not in CONFIGS_TM:
            raise KeyError(f"Unknown model_key={model_key}. Available: {list(CONFIGS_TM.keys())}")
        config = copy.deepcopy(CONFIGS_TM[model_key])
        config.img_size = tuple(img_size)
        config.flow_smooth_sigma = float(flow_smooth_sigma)

        model = TransMorph(config).to(device)
        reg_bilinear = SpatialTransformer2d(config.img_size, mode="bilinear").to(device)
        reg_nearest = SpatialTransformer2d(config.img_size, mode="nearest").to(device)
        return RegistrationAdapter(model, config, "basic", reg_bilinear, reg_nearest)

    if backbone == "diff":
        from models.TransMorph_diff import CONFIGS as CONFIGS_DIFF, Bilinear, TransMorphDiff

        diff_key = model_key if model_key in CONFIGS_DIFF else "TransMorphDiff"
        config = copy.deepcopy(CONFIGS_DIFF[diff_key])
        config.img_size = tuple(img_size)

        model = TransMorphDiff(config).to(device)
        reg_bilinear = Bilinear(zero_boundary=True, mode="bilinear").to(device)
        reg_nearest = Bilinear(zero_boundary=True, mode="nearest").to(device)
        return RegistrationAdapter(model, config, "diff", reg_bilinear, reg_nearest)

    raise ValueError(f"Unsupported backbone: {backbone}")
