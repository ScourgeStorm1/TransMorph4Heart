"""Backward-compatible re-export shim -> tm2d.data."""

from tm2d.data import (
    CAMUSDataset,
    CAMUSInferDataset,
    EchoAugment2D,
    build_balanced_pair_sampler,
    extract_spacing_hw,
    infer_num_classes,
    load_items,
    meta_first,
    npzload,
)

__all__ = [
    "CAMUSDataset",
    "CAMUSInferDataset",
    "EchoAugment2D",
    "build_balanced_pair_sampler",
    "extract_spacing_hw",
    "infer_num_classes",
    "load_items",
    "meta_first",
    "npzload",
]
