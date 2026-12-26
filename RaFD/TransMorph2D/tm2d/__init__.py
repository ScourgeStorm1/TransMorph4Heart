"""
tm2d: Clean, modular 2D cardiac ultrasound registration package for TransMorph4Heart.

Module layout (strictly acyclic):
  - coords   : 2D spatial grid, pixel-flow warping, backbone displacement conversion
  - registry : Model factory (basic/diff) and unified RegistrationAdapter
  - losses   : Pure 2D ultrasound registration losses & ROI-masked similarity
  - metrics  : Strict segmentation (Dice/HD95/ASSD in px & mm), image, Jacobian, ICE metrics
  - viz      : Diagnostic 3x4 registration figures (quiver, warped grid, contours)
  - data     : Flexible NPZ/JSONL datasets, RAM cache, EchoAugment2D
  - io_utils : Checkpointing, logging, CSV/JSON serialization, LR schedule, seeding
  - engine   : Reusable train_one_epoch() and evaluate_loader() loops
"""

from . import coords, data, engine, io_utils, losses, metrics, registry, viz

__all__ = [
    "coords",
    "data",
    "engine",
    "io_utils",
    "losses",
    "metrics",
    "registry",
    "viz",
]
