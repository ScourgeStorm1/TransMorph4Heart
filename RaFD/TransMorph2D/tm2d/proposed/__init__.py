"""SpeckleCycleDiff v3: Siamese Multi-Scale Correlation-SVF 2D Echocardiography Registration."""

from .losses import (
    CompositeEchoSimLoss,
    MIND2dLoss,
    MultiScaleLNCC2d,
    PyramidEchoSimLoss,
    SpeckleGateRegLoss,
    TransitiveCycleLoss,
    build_proposed_sim_loss,
    unsupervised_sector_sim_loss,
)
from .speckle_diff import (
    DualBandSpeckleGate,
    LocalCorrelation2d,
    ProposedRegistrationAdapter,
    SiameseSwinEncoder,
    SpeckleCycleDiff,
    UltrasoundSpeckleDescriptor,
    VecInt2d,
    build_proposed_adapter,
    compose_flows,
    upsample_pixel_flow,
)
from .trainer import (
    ProposedTrainConfig,
    evaluate_proposed,
    save_gate_map_figure,
    train_proposed,
    train_proposed_one_epoch,
)
from .triplet_data import (
    CardiacTripletDataset,
    EchoTripletAugment2D,
    build_balanced_triplet_sampler,
)

__all__ = [
    "compose_flows",
    "upsample_pixel_flow",
    "VecInt2d",
    "LocalCorrelation2d",
    "SiameseSwinEncoder",
    "UltrasoundSpeckleDescriptor",
    "DualBandSpeckleGate",
    "SpeckleCycleDiff",
    "ProposedRegistrationAdapter",
    "build_proposed_adapter",
    "MIND2dLoss",
    "MultiScaleLNCC2d",
    "CompositeEchoSimLoss",
    "PyramidEchoSimLoss",
    "build_proposed_sim_loss",
    "unsupervised_sector_sim_loss",
    "TransitiveCycleLoss",
    "SpeckleGateRegLoss",
    "EchoTripletAugment2D",
    "CardiacTripletDataset",
    "build_balanced_triplet_sampler",
    "ProposedTrainConfig",
    "train_proposed_one_epoch",
    "train_proposed",
    "evaluate_proposed",
    "save_gate_map_figure",
]
