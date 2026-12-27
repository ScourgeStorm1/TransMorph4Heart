"""
Publication-Grade Experiment Orchestrator & Storage Manager for 2D Echocardiography Registration.

Sole GPU execution harness enforcing:
  1. Strict sequential GPU execution (single RTX 3080 16 GB).
  2. Strict Disk Guard: zero writes to C:\\ (overrides TEMP/TMP/PIP_CACHE_DIR/TORCH_HOME/MPLCONFIGDIR to F:\\).
  3. Strict Track A Purity (MASTER_PROTOCOL.md §3.1): Pure Unsupervised runs (`lambda_dice == 0.0`)
     ALWAYS enforce `train_sim_roi="sector"` (zero GT masks) and deterministic annotation-free `last_epoch`
     (`ep{epochs:04d}.pth.tar`) checkpoint selection.
  4. Strict Evaluate-Then-Prune: verify summary.json, case_metrics.csv, grouped CSVs, PNGs, and any
     scheduled auxiliary evaluations (`clinical_eval.py`: clinical cycles, speckle stress, CAMUS 4c 4CH/2CH)
     BEFORE deleting `.pth.tar` checkpoints.
  5. Resumable immutable registry under `paper_benchmark/results_registry/<exp_id>/` + live upserted
     `paper_benchmark/results_registry/master_results.csv`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Hard Disk Guard BEFORE importing torch/matplotlib/scipy
for _env_k, _env_v in [
    ("PIP_CACHE_DIR", r"F:\pip_cache"),
    ("TEMP", r"F:\tmp"),
    ("TMP", r"F:\tmp"),
    ("TORCH_HOME", r"F:\torch_cache"),
    ("MPLCONFIGDIR", r"F:\tmp\matplotlib"),
    ("HF_HOME", r"F:\hf_cache"),
]:
    os.environ[_env_k] = _env_v
    os.makedirs(_env_v, exist_ok=True)

# =============================================================================
# Paths & Disk Guard Thresholds
# =============================================================================
REPO_ROOT = Path(r"F:\Project\TransMorph\TransMorph4Heart\RaFD\TransMorph2D").resolve()
PYTHON_EXE = Path(r"F:\conda_envs\312base\python.exe")
CANONICAL_DATA_DIR = Path(r"F:\Project\TransMorph\data\TED\TED_2D_phases")
FIVEFOLD_DATA_DIR = Path(r"F:\Project\TransMorph\data\TED\TED_2D_5fold")
CAMUS_DATA_DIR = Path(r"F:\Project\TransMorph\data\CAMUS_test")
CARDIACUDC_MANIFEST = Path(r"F:\Project\TransMorph\data\CardiacUDC_ext\cardiacudc_pairs.jsonl")

BENCH_ROOT = REPO_ROOT / "paper_benchmark"
REGISTRY_ROOT = BENCH_ROOT / "results_registry"
TMP_CKPT_ROOT = BENCH_ROOT / "_tmp_ckpt"
MASTER_CSV_PATH = REGISTRY_ROOT / "master_results.csv"

MIN_FREE_F_GB = 5.0
MIN_FREE_C_GB = 3.0

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_safe_env() -> Dict[str, str]:
    """Return environment dictionary forcing all caches and temp dirs onto F:\\."""
    for d in (r"F:\tmp", r"F:\tmp\matplotlib", r"F:\pip_cache", r"F:\torch_cache", r"F:\hf_cache"):
        os.makedirs(d, exist_ok=True)
    env = os.environ.copy()
    env["PIP_CACHE_DIR"] = r"F:\pip_cache"
    env["TEMP"] = r"F:\tmp"
    env["TMP"] = r"F:\tmp"
    env["TORCH_HOME"] = r"F:\torch_cache"
    env["MPLCONFIGDIR"] = r"F:\tmp\matplotlib"
    env["HF_HOME"] = r"F:\hf_cache"
    env["PYTHONUNBUFFERED"] = "1"
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + prev_pp if prev_pp else "")
    return env


def get_disk_free_gb() -> Tuple[float, float]:
    """Return (free_C_gb, free_F_gb)."""
    c_free = shutil.disk_usage("C:\\").free / (1024 ** 3)
    f_free = shutil.disk_usage("F:\\").free / (1024 ** 3)
    return round(c_free, 2), round(f_free, 2)


def assert_disk_safe(context: str = "") -> Tuple[float, float]:
    c_gb, f_gb = get_disk_free_gb()
    print(f"[DiskGuard{(' | ' + context) if context else ''}] Free space: F:\\ = {f_gb:.2f} GB | C:\\ = {c_gb:.2f} GB")
    if f_gb < MIN_FREE_F_GB:
        raise RuntimeError(f"DISK GUARD ABORT: F:\\ free space {f_gb:.2f} GB < {MIN_FREE_F_GB} GB!")
    if c_gb < MIN_FREE_C_GB:
        raise RuntimeError(f"DISK GUARD ABORT: C:\\ free space {c_gb:.2f} GB < {MIN_FREE_C_GB} GB!")
    return c_gb, f_gb


# =============================================================================
# Experiment Specification
# =============================================================================
@dataclass
class ExperimentSpec:
    exp_id: str
    stage: str
    split: str  # "canonical", "fold_0".."fold_4"
    supervision: str  # "identity", "classical", "unsupervised", "weakly_supervised"
    runner: str  # "identity", "tm2d_cli", "classical_baseline", "deep_baseline", "proposed"
    model_family: str
    backbone: str
    model_key: str
    train_manifest: str
    val_manifest: str
    test_manifest: str
    cycles_manifest: str = str(FIVEFOLD_DATA_DIR / "canonical" / "test_cycles.jsonl")
    triplet_manifest: Optional[str] = None
    seed: int = 42
    epochs: int = 20
    batch_size: int = 16
    lr: float = 2e-4
    lr_schedule: str = "cosine"
    flow_smooth_sigma: float = 0.0
    sim_loss: str = "ssim_lncc"
    reg_type: str = "bending"
    lambda_img: float = 1.0
    lambda_dice: float = 0.0
    lambda_reg: float = 1.0
    lambda_ic: float = 0.1
    lambda_jac: float = 10.0
    train_sim_roi: str = "sector"
    roi_sim_alpha: float = 0.8
    aug: bool = True
    balance_pair_types: bool = True
    val_interval: int = 2
    max_fig: int = 8
    keep_checkpoint: bool = False
    ckpt_select: str = "best_dice.pth.tar"
    also_eval_final_ep: bool = False
    run_clinical: bool = False
    run_stress: bool = False
    run_camus: bool = False
    run_cardiacudc: bool = False
    run_topo_audit: bool = False
    extra_args: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""


# =============================================================================
# Experiment Matrix Builders (Stages 0, 1, 2a, 2b, 3, 4)
# =============================================================================
def _canonical_paths() -> Tuple[str, str, str, str, str]:
    tr = str(CANONICAL_DATA_DIR / "train_pairs.jsonl")
    va = str(CANONICAL_DATA_DIR / "val_pairs.jsonl")
    te = str(CANONICAL_DATA_DIR / "test_pairs.jsonl")
    cyc = str(FIVEFOLD_DATA_DIR / "canonical" / "test_cycles.jsonl")
    tri = str(FIVEFOLD_DATA_DIR / "canonical" / "train_triplets.jsonl")
    return tr, va, te, cyc, tri


def build_stage0_specs() -> List[ExperimentSpec]:
    """Stage 0: Pure Unsupervised Truth Litmus Test (completed)."""
    tr, va, te, cyc, _ = _canonical_paths()
    return [
        ExperimentSpec(
            exp_id="s0_u00_identity", stage="stage0", split="canonical", supervision="identity",
            runner="identity", model_family="Identity", backbone="identity", model_key="Identity",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=16,
            notes="Unregistered zero-flow reference on canonical 64-pair test split",
        ),
        ExperimentSpec(
            exp_id="s0_u01_tm_ssim_grad", stage="stage0", split="canonical", supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorph-Small", backbone="basic", model_key="TransMorph-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim", reg_type="grad", lambda_dice=0.0, lambda_reg=0.3, lambda_ic=0.0, lambda_jac=0.0,
            aug=False, balance_pair_types=False, max_fig=16, also_eval_final_ep=True,
            notes="Pure unsupervised baseline (zero GT masks: lambda_dice=0, train_sim_roi=sector)",
        ),
        ExperimentSpec(
            exp_id="s0_u02_tm_balanced", stage="stage0", split="canonical", supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorph-Small", backbone="basic", model_key="TransMorph-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim", reg_type="grad", lambda_dice=0.0, lambda_reg=0.3, lambda_ic=0.0, lambda_jac=0.0,
            aug=False, balance_pair_types=True, max_fig=16,
            notes="Single-factor ablation vs s0_u01: +balance_pair_types",
        ),
        ExperimentSpec(
            exp_id="s0_u03_tm_smooth25_bal", stage="stage0", split="canonical", supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorph-Small", backbone="basic", model_key="TransMorph-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=2.5, sim_loss="ssim", reg_type="grad", lambda_dice=0.0, lambda_reg=0.3,
            lambda_ic=0.0, lambda_jac=0.0, aug=False, balance_pair_types=True, max_fig=16,
            notes="Single-factor ablation vs s0_u02: +flow_smooth_sigma=2.5",
        ),
        ExperimentSpec(
            exp_id="s0_u04_tm_smooth25_bal_losses", stage="stage0", split="canonical", supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorph-Small", backbone="basic", model_key="TransMorph-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=2.5, sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.0, lambda_reg=1.0,
            lambda_ic=0.1, lambda_jac=10.0, aug=True, balance_pair_types=True, max_fig=16,
            notes="s0_u03 + ssim_lncc + bending(1.0) + ic(0.1) + jac(10.0) + aug",
        ),
        ExperimentSpec(
            exp_id="s0_u05_tmdiff_bal_losses", stage="stage0", split="canonical", supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorphDiff-Small", backbone="diff", model_key="TransMorphDiff-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=0.0, sim_loss="ssim_lncc", reg_type="grad", lambda_dice=0.0, lambda_reg=0.01,
            lambda_ic=0.1, lambda_jac=10.0, aug=True, balance_pair_types=True, max_fig=16,
            notes="Diffeomorphic TransMorphDiff-Small + ssim_lncc + reg(0.01) + ic(0.1) + jac(10.0) + bal + aug",
        ),
    ]


def build_stage2a_classical_specs() -> List[ExperimentSpec]:
    """Stage 2a: Identity + All 5 Classical Baselines across TED + Clinical + Stress + CAMUS 4CH/2CH."""
    tr, va, te, cyc, _ = _canonical_paths()
    # Order fast -> slower so quick results land immediately
    return [
        ExperimentSpec(
            exp_id="t1_u00_identity", stage="stage2a", split="canonical", supervision="identity",
            runner="identity", model_family="Identity", backbone="identity", model_key="Identity",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=8,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1/5/6 Reference: Unregistered Identity (TED + Clinical + Stress + CAMUS 4CH/2CH)",
        ),
        ExperimentSpec(
            exp_id="t1_u04_optflow_dis", stage="stage2a", split="canonical", supervision="classical",
            runner="classical_baseline", model_family="DIS Optical Flow", backbone="classical", model_key="optflow_dis",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=8,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1/5/6 Classical: Kroeger ECCV 2016 DIS Optical Flow",
        ),
        ExperimentSpec(
            exp_id="t1_u05_optflow_farneback", stage="stage2a", split="canonical", supervision="classical",
            runner="classical_baseline", model_family="Farneback Flow", backbone="classical", model_key="optflow_farneback",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=8,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1/5/6 Classical: Farneback SCIA 2003 Polynomial Expansion Flow",
        ),
        ExperimentSpec(
            exp_id="t1_u02_sitk_sym_demons", stage="stage2a", split="canonical", supervision="classical",
            runner="classical_baseline", model_family="SITK SymDemons", backbone="classical", model_key="sitk_sym_demons",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=8,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1/5/6 Classical: SimpleITK Multi-Res Symmetric Forces Demons",
        ),
        ExperimentSpec(
            exp_id="t1_u01_sitk_diff_demons", stage="stage2a", split="canonical", supervision="classical",
            runner="classical_baseline", model_family="SITK DiffDemons", backbone="classical", model_key="sitk_diff_demons",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=8,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1/5/6 Classical: Vercauteren 2009 SimpleITK Multi-Res Diffeomorphic Demons",
        ),
        ExperimentSpec(
            exp_id="t1_u03_sitk_bspline", stage="stage2a", split="canonical", supervision="classical",
            runner="classical_baseline", model_family="SITK B-Spline FFD", backbone="classical", model_key="sitk_bspline",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=8,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1/5/6 Classical: Rueckert 1999 SimpleITK 3-Level Cubic B-Spline FFD (Mattes MI)",
        ),
    ]


def build_stage2b_unsup_deep_specs() -> List[ExperimentSpec]:
    """Table 1 Pure Unsupervised Deep Baselines (strictly uniform: lambda_dice=0, sector ROI, ep0020, 20 epochs)."""
    tr, va, te, cyc, _ = _canonical_paths()
    return [
        ExperimentSpec(
            exp_id="t1_u06_voxelmorph", stage="stage2b", split="canonical", supervision="unsupervised",
            runner="deep_baseline", model_family="VoxelMorph-2D", backbone="basic", model_key="VoxelMorph2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.0, lambda_reg=1.0, lambda_ic=0.1, lambda_jac=10.0,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1 Pure Unsup: VoxelMorph-2D (Balakrishnan TMI 2019, fair ultrasound recipe)",
        ),
        ExperimentSpec(
            exp_id="t1_u07_voxelmorph_diff", stage="stage2b", split="canonical", supervision="unsupervised",
            runner="deep_baseline", model_family="VoxelMorph-Diff-2D", backbone="diff", model_key="VoxelMorphDiff2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="grad", lambda_dice=0.0, lambda_reg=0.01, lambda_ic=0.1, lambda_jac=10.0,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1 Pure Unsup: VoxelMorph-Diff-2D (Dalca MedIA 2019, fair KL lambda_reg=0.01)",
        ),
        ExperimentSpec(
            exp_id="t1_u08_lapirn", stage="stage2b", split="canonical", supervision="unsupervised",
            runner="deep_baseline", model_family="LapIRN-2D", backbone="basic", model_key="LapIRN2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.0, lambda_reg=1.0, lambda_ic=0.1, lambda_jac=10.0,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1 Pure Unsup: LapIRN-2D (Mok & Chung MICCAI 2020, 3-level coarse-to-fine pyramid)",
        ),
        ExperimentSpec(
            exp_id="t1_u09_transmorph_bspl", stage="stage2b", split="canonical", supervision="unsupervised",
            runner="deep_baseline", model_family="TransMorph-BSpl-2D", backbone="basic", model_key="TransMorphBSpl2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.0, lambda_reg=1.0, lambda_ic=0.1, lambda_jac=10.0,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1 Pure Unsup: TransMorph-BSpl-2D (Chen MedIA 2022, cubic B-spline control grid)",
        ),
        ExperimentSpec(
            exp_id="t1_u10_tm_smooth_unsup", stage="stage2b", split="canonical", supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorph-Small (sigma=2.5)", backbone="basic", model_key="TransMorph-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=2.5, sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.0, lambda_reg=1.0,
            lambda_ic=0.1, lambda_jac=10.0,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1/5/6 Pure Unsup: TransMorph-Small (sigma=2.5 + ssim_lncc + bending + ic + jac + bal + aug)",
        ),
        ExperimentSpec(
            exp_id="t1_u11_tmdiff_small_unsup", stage="stage2b", split="canonical", supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorphDiff-Small", backbone="diff", model_key="TransMorphDiff-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=0.0, sim_loss="ssim_lncc", reg_type="grad", lambda_dice=0.0, lambda_reg=0.01,
            lambda_ic=0.1, lambda_jac=10.0,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1/5/6 Pure Unsup: TransMorphDiff-Small (bal + aug + ic + jac)",
        ),
    ]


def build_stage1_proposed_specs() -> List[ExperimentSpec]:
    """Stage 1: Proposed SpeckleCycleDiff v2 (archived) & v3 (4-level Siamese Correlation-SVF) Pure Unsupervised."""
    tr, va, te, cyc, tri = _canonical_paths()
    return [
        ExperimentSpec(
            exp_id="t1_u12_proposed_unsup", stage="stage1", split="canonical", supervision="unsupervised",
            runner="proposed", model_family="SpeckleCycleDiff v2", backbone="proposed", model_key="SpeckleCycleDiff",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc, triplet_manifest=tri,
            epochs=20, batch_size=16, lr=2e-4, lambda_dice=0.0, train_sim_roi="sector",
            keep_checkpoint=True, run_clinical=True, run_stress=True, run_camus=True,
            extra_args={
                "use_multiscale_pyramid": True,
                "use_dual_band_gate": True,
                "use_diffeomorphic_svf": True,
                "sim_loss": "ssim_lncc_mind",
                "lambda_trans": 0.5,
                "detach_short": True,
            },
            notes="Stage 1 v2 Pure Unsup: 3-level early-concat SVF + DualBandGate + MIND + Transitive",
        ),
        ExperimentSpec(
            exp_id="s1_proposed_v3_unsup", stage="stage1", split="canonical", supervision="unsupervised",
            runner="proposed", model_family="SpeckleCycleDiff (Ours)", backbone="proposed", model_key="SpeckleCycleDiff",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc, triplet_manifest=tri,
            epochs=20, batch_size=16, lr=2e-4, lambda_dice=0.0, train_sim_roi="sector",
            keep_checkpoint=True, run_clinical=True, run_stress=True, run_camus=True,
            extra_args={
                "use_corr_volume": True,
                "use_multiscale_pyramid": True,
                "use_dual_band_gate": True,
                "use_diffeomorphic_svf": True,
                "sim_loss": "ssim_lncc_mind",
                "despeckle_sim_sigma": 1.0,
                "lambda_trans": 0.5,
                "w_trans_flow": 0.30,
                "triplet_freq": 1,
                "triplet_batch_size": 8,
                "detach_short": True,
            },
            notes="Table 1/5/6 Proposed Pure Unsup (v3): 4-level Siamese Corr-SVF + DualBandGate + Despeckled MIND/LNCC + Transitive",
        ),
    ]


def build_stageA_specs() -> List[ExperimentSpec]:
    """
    Stage A (#45): Complete Table 1 (remaining 2 TransMorph clinical/stress/CAMUS rows)
    + Full Table 2 Track B Weakly-Supervised (matched lambda_dice=0.5, train_sim_roi=sector,
    epochs=20, bs=16, lr=2e-4, best_dice.pth.tar, full TED + Clinical + Stress + CAMUS 4CH/2CH).
    Keep ONLY t2_w07_proposed_v3_weak checkpoint!
    """
    tr, va, te, cyc, tri = _canonical_paths()
    return [
        # Remaining 2 Table 1 Pure Unsupervised rows with full Clinical + Stress + CAMUS
        ExperimentSpec(
            exp_id="t1_u10_transmorph_raw", stage="stageA", split="canonical", supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorph-Small (Raw)", backbone="basic", model_key="TransMorph-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=0.0, sim_loss="ssim", reg_type="grad",
            lambda_dice=0.0, lambda_reg=0.3, lambda_ic=0.0, lambda_jac=0.0,
            aug=False, balance_pair_types=False, max_fig=8, keep_checkpoint=False,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1/5/6 Pure Unsup: TransMorph-Small raw baseline (ssim+grad, no bal/aug)",
        ),
        ExperimentSpec(
            exp_id="t1_u11_transmorph_diff", stage="stageA", split="canonical", supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorphDiff-Small", backbone="diff", model_key="TransMorphDiff-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=0.0, sim_loss="ssim_lncc", reg_type="grad",
            lambda_dice=0.0, lambda_reg=0.01, lambda_ic=0.1, lambda_jac=10.0,
            aug=True, balance_pair_types=True, max_fig=8, keep_checkpoint=False,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 1/5/6 Pure Unsup: TransMorphDiff-Small (ssim_lncc+bal+aug+ic+jac)",
        ),
        # Full Table 2 Track B Weakly-Supervised (matched lambda_dice=0.5, train_sim_roi=sector)
        ExperimentSpec(
            exp_id="t2_w01_voxelmorph", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="deep_baseline", model_family="VoxelMorph-2D", backbone="basic", model_key="VoxelMorph2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.5, lambda_reg=1.0, lambda_ic=0.1, lambda_jac=10.0,
            max_fig=8, keep_checkpoint=False, run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): VoxelMorph-2D",
        ),
        ExperimentSpec(
            exp_id="t2_w02_voxelmorph_diff", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="deep_baseline", model_family="VoxelMorph-Diff-2D", backbone="diff", model_key="VoxelMorphDiff2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="grad", lambda_dice=0.5, lambda_reg=0.01, lambda_ic=0.1, lambda_jac=10.0,
            max_fig=8, keep_checkpoint=False, run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): VoxelMorph-Diff-2D",
        ),
        ExperimentSpec(
            exp_id="t2_w03_lapirn", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="deep_baseline", model_family="LapIRN-2D", backbone="basic", model_key="LapIRN2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.5, lambda_reg=1.0, lambda_ic=0.1, lambda_jac=10.0,
            max_fig=8, keep_checkpoint=False, run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): LapIRN-2D (3-level pyramid)",
        ),
        ExperimentSpec(
            exp_id="t2_w04_transmorph_bspl", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="deep_baseline", model_family="TransMorph-BSpl-2D", backbone="basic", model_key="TransMorphBSpl2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.5, lambda_reg=1.0, lambda_ic=0.1, lambda_jac=10.0,
            max_fig=8, keep_checkpoint=False, run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): TransMorph-BSpl-2D",
        ),
        ExperimentSpec(
            exp_id="t2_w05_transmorph_small", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="tm2d_cli", model_family="TransMorph-Small (sigma=2.5)", backbone="basic", model_key="TransMorph-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=2.5, sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.5, lambda_reg=1.0,
            lambda_ic=0.1, lambda_jac=10.0, max_fig=8, keep_checkpoint=False,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): TransMorph-Small (sigma=2.5+ssim_lncc+bending+ic+jac+bal+aug)",
        ),
        ExperimentSpec(
            exp_id="t2_w06_transmorph_diff", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="tm2d_cli", model_family="TransMorphDiff-Small", backbone="diff", model_key="TransMorphDiff-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=0.0, sim_loss="ssim_lncc", reg_type="grad", lambda_dice=0.5, lambda_reg=0.01,
            lambda_ic=0.1, lambda_jac=10.0, max_fig=8, keep_checkpoint=False,
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): TransMorphDiff-Small (ssim_lncc+bal+aug+ic+jac)",
        ),
        ExperimentSpec(
            exp_id="t2_w07_proposed_v3_weak", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="proposed", model_family="SpeckleCycleDiff (Ours)", backbone="proposed", model_key="SpeckleCycleDiff",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc, triplet_manifest=tri,
            epochs=20, batch_size=16, lr=2e-4, lambda_dice=0.5, train_sim_roi="sector",
            max_fig=8, keep_checkpoint=True, ckpt_select="best_dice.pth.tar",
            run_clinical=True, run_stress=True, run_camus=True,
            extra_args={
                "use_corr_volume": True,
                "use_multiscale_pyramid": True,
                "use_dual_band_gate": True,
                "use_diffeomorphic_svf": True,
                "sim_loss": "ssim_lncc_mind",
                "despeckle_sim_sigma": 1.0,
                "lambda_trans": 0.5,
                "w_trans_flow": 0.30,
                "triplet_freq": 1,
                "triplet_batch_size": 8,
                "detach_short": True,
            },
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): SpeckleCycleDiff v3 (Ours, archived flagship checkpoint)",
        ),
    ]


def build_stageB_ablation_specs() -> List[ExperimentSpec]:
    """
    Stage B (#45): 11 Controlled Single-Factor Ablations of SpeckleCycleDiff v3 (Pure Unsup,
    lambda_dice=0.0, train_sim_roi=sector, epochs=20, bs=16, lr=2e-4, triplet_freq=1, ep0020,
    max_fig=4, full TED + Clinical + Stress + CAMUS pre-prune, prune EVERY checkpoint).
    """
    tr, va, te, cyc, tri = _canonical_paths()
    base_extra = {
        "use_corr_volume": True,
        "use_multiscale_pyramid": True,
        "use_dual_band_gate": True,
        "use_diffeomorphic_svf": True,
        "sim_loss": "ssim_lncc_mind",
        "despeckle_sim_sigma": 1.0,
        "lambda_trans": 0.5,
        "w_trans_flow": 0.30,
        "triplet_freq": 1,
        "triplet_batch_size": 8,
        "detach_short": True,
    }

    def _ab(eid: str, note: str, overrides: Dict[str, Any], bal_pair: bool = True) -> ExperimentSpec:
        ex = dict(base_extra)
        ex.update(overrides)
        return ExperimentSpec(
            exp_id=eid, stage="stageB", split="canonical", supervision="unsupervised",
            runner="proposed", model_family="SpeckleCycleDiff Ablation", backbone="proposed", model_key="SpeckleCycleDiff",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            triplet_manifest=(tri if float(ex.get("lambda_trans", 0.0)) > 0 else None),
            epochs=20, batch_size=16, lr=2e-4, lambda_dice=0.0, train_sim_roi="sector",
            balance_pair_types=bal_pair, max_fig=4, keep_checkpoint=False,
            run_clinical=True, run_stress=True, run_camus=True,
            extra_args=ex, notes=note,
        )

    return [
        _ab("t3_a01_no_corr", "Table 3 Ablation: disable LocalCorrelation2d cost volume", {"use_corr_volume": False}),
        _ab("t3_a02_single_scale", "Table 3 Ablation: single-scale (disable 4-level pyramid)", {"use_multiscale_pyramid": False}),
        _ab("t3_a03_no_svf", "Table 3 Ablation: disable diffeomorphic SVF integration", {"use_diffeomorphic_svf": False}),
        _ab("t3_a04_no_gate_raw", "Table 3 Ablation: disable DualBandSpeckleGate (raw fine flow, sigma=0)",
            {"use_dual_band_gate": False, "fixed_smooth_sigma": 0.0}),
        _ab("t3_a05_fixed_sigma25", "Table 3 Ablation: replace DualBandSpeckleGate with uniform sigma=2.5",
            {"use_dual_band_gate": False, "fixed_smooth_sigma": 2.5}),
        _ab("t3_a06_const_gate05", "Table 3 Ablation: fixed constant gate alpha=0.5 (no physics gating)",
            {"use_dual_band_gate": True, "constant_gate_alpha": 0.5}),
        _ab("t3_a07_no_despeckle_ssim", "Table 3 Ablation: disable despeckle_sim_sigma & use SSIM only",
            {"despeckle_sim_sigma": 0.0, "sim_loss": "ssim"}),
        _ab("t3_a08_no_mind", "Table 3 Ablation: disable MIND-SSC (SSIM + LNCC only)", {"sim_loss": "ssim_lncc"}),
        _ab("t3_a09_no_trans", "Table 3 Ablation: disable transitive cycle consistency (lambda_trans=0)", {"lambda_trans": 0.0}),
        _ab("t3_a10_trans_nodetach", "Table 3 Ablation: transitive cycle without detach_short stop-grad",
            {"lambda_trans": 0.5, "detach_short": False}),
        _ab("t3_a11_no_balance", "Table 3 Ablation: disable pair & triplet type balanced sampling",
            {"balance_triplet_types": False}, bal_pair=False),
    ]


def build_stageC_5fold_specs() -> List[ExperimentSpec]:
    """
    Stage C (#45): Stratified 5-Fold CV across ALL 98 Unseen TED Patients (fold_0..fold_4,
    max_fig=2, TED + Clinical Cycle eval, prune EVERY fold .pth.tar after eval).
    Ordered method-by-method across all 5 folds for clean per-method progress reporting.
    """
    specs: List[ExperimentSpec] = []

    def _fpaths(k: int) -> Tuple[str, str, str, str, str, str]:
        fdir = FIVEFOLD_DATA_DIR / f"fold_{k}"
        return (
            f"fold_{k}",
            str(fdir / "train_pairs.jsonl"),
            str(fdir / "val_pairs.jsonl"),
            str(fdir / "test_pairs.jsonl"),
            str(fdir / "test_cycles.jsonl"),
            str(fdir / "train_triplets.jsonl"),
        )

    for k in range(5):
        fl, tr, va, te, cyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_identity", stage="stageC", split=fl, supervision="identity",
            runner="identity", model_family="Identity", backbone="identity", model_key="Identity",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl}: Identity",
        ))
    for k in range(5):
        fl, tr, va, te, cyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_optflow_dis", stage="stageC", split=fl, supervision="classical",
            runner="classical_baseline", model_family="DIS Optical Flow", backbone="classical", model_key="optflow_dis",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl}: DIS Optical Flow",
        ))
    for k in range(5):
        fl, tr, va, te, cyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_sitk_diff_demons", stage="stageC", split=fl, supervision="classical",
            runner="classical_baseline", model_family="SITK DiffDemons", backbone="classical", model_key="sitk_diff_demons",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl}: SITK DiffDemons",
        ))
    for k in range(5):
        fl, tr, va, te, cyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_vmdiff_unsup", stage="stageC", split=fl, supervision="unsupervised",
            runner="deep_baseline", model_family="VoxelMorph-Diff-2D", backbone="diff", model_key="VoxelMorphDiff2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="grad", lambda_dice=0.0, lambda_reg=0.01, lambda_ic=0.1, lambda_jac=10.0,
            max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl} Pure Unsup: VoxelMorph-Diff-2D",
        ))
    for k in range(5):
        fl, tr, va, te, cyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_tmdiff_unsup", stage="stageC", split=fl, supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorphDiff-Small", backbone="diff", model_key="TransMorphDiff-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=0.0, sim_loss="ssim_lncc", reg_type="grad", lambda_dice=0.0, lambda_reg=0.01,
            lambda_ic=0.1, lambda_jac=10.0, max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl} Pure Unsup: TransMorphDiff-Small",
        ))
    for k in range(5):
        fl, tr, va, te, cyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_lapirn_unsup", stage="stageC", split=fl, supervision="unsupervised",
            runner="deep_baseline", model_family="LapIRN-2D", backbone="basic", model_key="LapIRN2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.0, lambda_reg=1.0, lambda_ic=0.1, lambda_jac=10.0,
            max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl} Pure Unsup: LapIRN-2D",
        ))
    v3_extra = {
        "use_corr_volume": True,
        "use_multiscale_pyramid": True,
        "use_dual_band_gate": True,
        "use_diffeomorphic_svf": True,
        "sim_loss": "ssim_lncc_mind",
        "despeckle_sim_sigma": 1.0,
        "lambda_trans": 0.5,
        "w_trans_flow": 0.30,
        "triplet_freq": 1,
        "triplet_batch_size": 8,
        "detach_short": True,
    }
    for k in range(5):
        fl, tr, va, te, cyc, tri = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_proposed_v3_unsup", stage="stageC", split=fl, supervision="unsupervised",
            runner="proposed", model_family="SpeckleCycleDiff (Ours)", backbone="proposed", model_key="SpeckleCycleDiff",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc, triplet_manifest=tri,
            epochs=20, batch_size=16, lr=2e-4, lambda_dice=0.0, train_sim_roi="sector",
            max_fig=2, keep_checkpoint=False, run_clinical=True, extra_args=dict(v3_extra),
            notes=f"Table 4 5-Fold CV {fl} Pure Unsup: SpeckleCycleDiff v3 (Ours)",
        ))
    for k in range(5):
        fl, tr, va, te, cyc, tri = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_proposed_v3_weak", stage="stageC", split=fl, supervision="weakly_supervised",
            runner="proposed", model_family="SpeckleCycleDiff (Ours)", backbone="proposed", model_key="SpeckleCycleDiff",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc, triplet_manifest=tri,
            epochs=20, batch_size=16, lr=2e-4, lambda_dice=0.5, train_sim_roi="sector",
            max_fig=2, keep_checkpoint=False, ckpt_select="best_dice.pth.tar",
            run_clinical=True, extra_args=dict(v3_extra),
            notes=f"Table 4 5-Fold CV {fl} Weakly-Sup (lambda_dice=0.5): SpeckleCycleDiff v3 (Ours)",
        ))
    return specs


def get_all_specs() -> Dict[str, ExperimentSpec]:
    specs: List[ExperimentSpec] = []
    specs.extend(build_stage0_specs())
    specs.extend(build_stage2a_classical_specs())
    specs.extend(build_stage2b_unsup_deep_specs())
    specs.extend(build_stage1_proposed_specs())
    specs.extend(build_stageA_specs())
    specs.extend(build_stageB_ablation_specs())
    specs.extend(build_stageC_5fold_specs())
    return {s.exp_id: s for s in specs}


# =============================================================================
# Subprocess Execution & Latency Profiling Helpers
# =============================================================================
def run_subprocess(cmd: List[str], env: Dict[str, str], log_file: Optional[Path] = None) -> float:
    """Run command synchronously, streaming stdout/stderr to console and optional log file."""
    t0 = time.time()
    print(f"\n>>> CMD: {' '.join(cmd)}")
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_file, "w", encoding="utf-8") if log_file is not None else None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            if lf is not None:
                lf.write(line)
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"Command failed with exit code {ret}: {' '.join(cmd)}")
    finally:
        if lf is not None:
            lf.close()
    return time.time() - t0


def profile_adapter_latency(
    adapter: Any,
    device: Any,
    img_size: Tuple[int, int] = (256, 256),
    n_warmup: int = 10,
    n_iters: int = 50,
) -> Tuple[float, float, float]:
    """Measure trainable parameter count (M) and single-pair forward latency mean/std (ms)."""
    import numpy as np
    import torch

    adapter.model.eval()
    params_m = sum(p.numel() for p in adapter.model.parameters()) / 1e6
    x1 = torch.randn(1, 1, img_size[0], img_size[1], device=device)
    x2 = torch.randn(1, 1, img_size[0], img_size[1], device=device)
    times_ms: List[float] = []
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = adapter.forward(x1, x2)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = adapter.forward(x1, x2)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    del x1, x2
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return round(params_m, 4), round(float(np.mean(times_ms)), 3), round(float(np.std(times_ms)), 3)


def profile_tm2d_model(backbone: str, model_key: str, flow_smooth_sigma: float, img_size=(256, 256)) -> Tuple[float, float, float]:
    if backbone == "identity":
        return 0.0, 0.0, 0.0
    import torch
    from tm2d.registry import build_registration_system

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = build_registration_system(
        backbone=backbone, model_key=model_key, img_size=img_size,
        device=device, flow_smooth_sigma=flow_smooth_sigma,
    )
    res = profile_adapter_latency(adapter, device, img_size=img_size)
    del adapter
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


# =============================================================================
# In-Process Runners for Classical & Deep Baselines (`tm2d/baselines/`)
# =============================================================================
def run_classical_baseline_eval(spec: ExperimentSpec, reg_exp_dir: Path) -> Tuple[Dict[str, Any], float, float, float]:
    """Evaluate a deterministic CPU classical baseline through unified tm2d.engine.evaluate_loader."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from tm2d.baselines.factory import build_baseline_system
    from tm2d.data import CAMUSInferDataset, infer_num_classes
    from tm2d.engine import evaluate_loader, export_eval_report

    t0 = time.time()
    # Keep metrics/warping on GPU if available; classical flow runs deterministically on CPU inside adapter
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = build_baseline_system(spec.model_key, img_size=(256, 256), device=device)

    test_set = CAMUSInferDataset(spec.test_manifest, transforms=None, return_meta=True)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0, drop_last=False)
    num_classes = infer_num_classes(test_set)

    # Measure authentic real-pair CPU latency on first 5 test pairs
    lat_ms: List[float] = []
    with torch.no_grad():
        for i in range(min(5, len(test_set))):
            x, y, _, _, _ = test_set[i]
            m = x.unsqueeze(0).to(device).float()
            f = y.unsqueeze(0).to(device).float()
            ts = time.perf_counter()
            _ = adapter.forward(m, f)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - ts) * 1000.0)

    eval_res = evaluate_loader(
        adapter=adapter,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        identity=False,
        seg_warp="bilinear_onehot",
        eval_ice=True,
        save_fig_dir=str(reg_exp_dir / "figures"),
        max_figs=spec.max_fig,
        one_fig_per_pair_type=False,
        print_examples=4,
    )
    export_eval_report(
        out_dir=str(reg_exp_dir),
        eval_res=eval_res,
        meta={
            "mode": f"classical/{spec.model_key}",
            "checkpoint": None,
            "test_dir": spec.test_manifest,
            "num_cases": len(test_set),
            "num_classes": num_classes,
            "seg_warp": "bilinear_onehot",
        },
    )
    eval_sec = time.time() - t0
    summary = verify_eval_outputs(reg_exp_dir, require_figs=True, min_figs=min(4, spec.max_fig))
    return summary, eval_sec, round(float(np.mean(lat_ms)), 3), round(float(np.std(lat_ms)), 3)


def run_deep_baseline_train_eval(
    spec: ExperimentSpec,
    tmp_exp_dir: Path,
    reg_exp_dir: Path,
    effective_ckpt: str,
) -> Tuple[Dict[str, Any], float, float, float, float, float]:
    """
    Train & evaluate any deep baseline from `tm2d.baselines.factory` using `tm2d.engine` directly.
    Enforces strict Track A purity (train_sim_roi='sector' when lambda_dice <= 0) and exact
    BF16 backbone + FP32 STN / loss reductions.
    """
    import numpy as np
    import torch
    from torch import optim
    from torch.utils.data import DataLoader
    from tm2d.baselines.factory import build_baseline_system, train_baseline_one_epoch
    from tm2d.data import CAMUSInferDataset, EchoAugment2D, build_balanced_pair_sampler, infer_num_classes
    from tm2d.engine import TrainStepConfig, evaluate_loader, export_eval_report
    from tm2d.io_utils import (
        TeeLogger, append_csv_dict, ensure_dir, init_csv,
        save_best_checkpoint, save_history_checkpoint, set_seed, write_json,
    )
    from tm2d.losses import BendingEnergy2d, Grad2d, InverseConsistencyLoss2d, JacobianDetLoss2d, build_similarity_loss
    from train_TransMorph import EPOCH_CSV_FIELDS, PAIR_CSV_FIELDS

    # Hard Track A GT-mask guard
    if spec.lambda_dice <= 0.0 and spec.train_sim_roi not in ("sector", "none"):
        raise ValueError(f"Track A GT-mask violation: lambda_dice={spec.lambda_dice} with train_sim_roi={spec.train_sim_roi}")

    if tmp_exp_dir.exists():
        shutil.rmtree(tmp_exp_dir, ignore_errors=True)
    ckpt_dir = tmp_exp_dir / "checkpoints"
    ensure_dir(str(ckpt_dir))

    t_train0 = time.time()
    with TeeLogger(str(tmp_exp_dir)):
        set_seed(spec.seed, deterministic=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[DeepBaseline] {spec.exp_id} ({spec.model_key}) | device={device}")

        train_set = CAMUSInferDataset(
            spec.train_manifest, transforms=(EchoAugment2D() if spec.aug else None),
            return_meta=False, cache_ram=True,
        )
        val_set = CAMUSInferDataset(spec.val_manifest, transforms=None, return_meta=True, cache_ram=True)
        num_classes = infer_num_classes(val_set)

        model_kwargs = dict(spec.extra_args.get("model_kwargs", {}))
        adapter = build_baseline_system(spec.model_key, img_size=(256, 256), device=device, **model_kwargs)
        n_params = sum(p.numel() for p in adapter.model.parameters())
        print(f"Model={spec.model_key} (backbone={adapter.backbone}, kwargs={model_kwargs}) | Params={n_params:,}")

        cfg_dict = asdict(spec)
        cfg_dict["num_classes"] = num_classes
        cfg_dict["img_size"] = [256, 256]
        cfg_dict["model_kwargs"] = model_kwargs
        write_json(str(tmp_exp_dir / "config.json"), cfg_dict)

        sampler = None
        if spec.balance_pair_types:
            sampler, counts = build_balanced_pair_sampler(train_set)
            print(f"Pair-type balanced sampling: {counts}")

        train_loader = DataLoader(
            train_set, batch_size=spec.batch_size, shuffle=(sampler is None), sampler=sampler,
            num_workers=0, pin_memory=(device.type == "cuda"),
            drop_last=(len(train_set) >= spec.batch_size),
        )
        val_loader = DataLoader(
            val_set, batch_size=1, shuffle=False, num_workers=0,
            pin_memory=(device.type == "cuda"), drop_last=False,
        )

        # Optional plug-and-play Phase-Transitive Cardiac Cycle Triplet distillation (Route B)
        lambda_trans = float(spec.extra_args.get("lambda_trans", 0.0))
        triplet_freq = max(1, int(spec.extra_args.get("triplet_freq", 1)))
        triplet_loader = None
        triplet_iter = None
        criterion_trans = None
        if lambda_trans > 0.0 and spec.triplet_manifest:
            from tm2d.proposed.losses import TransitiveCycleLoss
            from tm2d.proposed.triplet_data import (
                CardiacTripletDataset,
                EchoTripletAugment2D,
                build_balanced_triplet_sampler,
            )

            t_tf = (
                EchoTripletAugment2D()
                if spec.aug
                else EchoTripletAugment2D(reverse_prob=0.5, hflip_prob=0.0, affine_prob=0.0, intensity_prob=0.0)
            )
            t_set = CardiacTripletDataset(
                spec.triplet_manifest,
                transforms=t_tf,
                return_seg=False,
                return_meta=False,
                cache_ram=True,
            )
            t_sampler = None
            if bool(spec.extra_args.get("balance_triplet_types", True)):
                t_sampler, t_counts = build_balanced_triplet_sampler(t_set)
                print(f"Triplet dataset ({len(t_set)} triplets) balanced sampling: {t_counts}")
            else:
                print(f"Triplet dataset loaded: {len(t_set)} triplets from {spec.triplet_manifest}")
            t_bsz = int(spec.extra_args.get("triplet_batch_size", max(spec.batch_size // 2, 1)))
            triplet_loader = DataLoader(
                t_set,
                batch_size=min(t_bsz, len(t_set)),
                shuffle=(t_sampler is None),
                sampler=t_sampler,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
                drop_last=(len(t_set) >= t_bsz),
            )
            has_analytic_inv = bool(spec.model_key == "CorrMLP2D" and getattr(adapter.model, "use_svf", False))
            criterion_trans = TransitiveCycleLoss(
                w_flow=float(spec.extra_args.get("w_trans_flow", 0.30)),
                w_img=float(spec.extra_args.get("w_trans_img", 0.50)),
                w_svf_cycle=(0.10 if has_analytic_inv else 0.0),
                w_loop=float(spec.extra_args.get("w_trans_loop", 0.10)),
                detach_short=bool(spec.extra_args.get("detach_short", True)),
                use_sector_mask=True,
            ).to(device)
            print(
                f"Plug-in Transitive Triplets ENABLED: lambda_trans={lambda_trans}, "
                f"detach_short={bool(spec.extra_args.get('detach_short', True))}, "
                f"triplet_bs={t_bsz}, freq={triplet_freq}, svf_ic={0.10 if has_analytic_inv else 0.0}"
            )

        criterion_img = build_similarity_loss(spec.sim_loss, device, lncc_win=9)
        criterion_reg = BendingEnergy2d().to(device) if spec.reg_type == "bending" else Grad2d(penalty="l2").to(device)
        criterion_ic = InverseConsistencyLoss2d().to(device)
        criterion_jac = JacobianDetLoss2d(margin=0.1).to(device)

        optimizer = optim.AdamW(adapter.model.parameters(), lr=spec.lr, weight_decay=1e-5)
        use_fp16_scaler = bool(device.type == "cuda" and not torch.cuda.is_bf16_supported())
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

        csv_path = str(tmp_exp_dir / "metrics.csv")
        pair_csv_path = str(tmp_exp_dir / "metrics_pair_type.csv")
        init_csv(csv_path, EPOCH_CSV_FIELDS)
        init_csv(pair_csv_path, PAIR_CSV_FIELDS)

        step_cfg = TrainStepConfig(
            num_classes=num_classes,
            lambda_img=spec.lambda_img, lambda_dice=spec.lambda_dice,
            lambda_reg=spec.lambda_reg, lambda_ic=spec.lambda_ic, lambda_jac=spec.lambda_jac,
            train_sim_roi=spec.train_sim_roi, roi_sim_alpha=spec.roi_sim_alpha,
            roi_dilate_kernel=31, grad_clip=1.0, amp=True, lr_schedule=spec.lr_schedule, print_freq=173,
        )

        best_dice = -1e9
        best_ssim = -1e9
        for epoch in range(1, spec.epochs + 1):
            t_ep = time.time()
            ep_out = train_baseline_one_epoch(
                adapter, train_loader, optimizer, scaler,
                criterion_img, criterion_reg, criterion_ic, criterion_jac,
                step_cfg, device, epoch, spec.epochs, spec.lr,
                triplet_loader=triplet_loader,
                triplet_iter=triplet_iter,
                criterion_trans=criterion_trans,
                lambda_trans=lambda_trans,
                triplet_freq=triplet_freq,
            )
            if triplet_loader is not None:
                tr_stats, triplet_iter = ep_out
            else:
                tr_stats = ep_out
            ep_sec = time.time() - t_ep
            trans_str = f" trans={tr_stats.get('trans_loss', 0.0):.4f}" if triplet_loader is not None else ""
            print(
                f"\n[Epoch {epoch:04d}/{spec.epochs:04d}] ({ep_sec:.1f}s) "
                f"loss={tr_stats['loss']:.5f} sim={tr_stats['sim_loss']:.5f} dice={tr_stats['dice_loss']:.5f}"
                f"{trans_str} reg={tr_stats['reg_loss']:.5f} ic={tr_stats['ic_loss']:.5f} jac={tr_stats['jac_loss']:.5f} | "
                f"|u|={tr_stats['disp_abs_mean_px']:.3f}px H/BG={tr_stats['disp_heart_bg_ratio']:.2f} lr={tr_stats['lr']:.2e}"
            )

            val_overall, val_by_pt = None, {}
            do_val = (epoch % spec.val_interval == 0) or (epoch == spec.epochs)
            if do_val:
                ev = evaluate_loader(
                    adapter, val_loader, num_classes=num_classes, device=device,
                    save_fig_dir=None, epoch=epoch, print_examples=2,
                )
                val_overall, val_by_pt = ev["overall"], ev["by_pair_type"]
                print(
                    f"[Val @ Ep {epoch:04d}] Dice {val_overall['dice_before']:.4f}->{val_overall['dice_after']:.4f} "
                    f"(d={val_overall['delta_dice']:+.4f}) [LV={val_overall['dice_c1_after']:.4f}, Myo={val_overall['dice_c2_after']:.4f}] | "
                    f"HD95(mm) {val_overall['hd95_mm_before']:.2f}->{val_overall['hd95_mm_after']:.2f} | "
                    f"SSIM {val_overall['ssim_before']:.4f}->{val_overall['ssim_after']:.4f} | "
                    f"Fold {val_overall['fold_ratio']*100:.3f}% (Heart {val_overall['fold_ratio_heart']*100:.3f}%)"
                )
                if spec.lambda_dice > 0.0 and not np.isnan(val_overall["dice_after"]) and val_overall["dice_after"] > best_dice:
                    best_dice = val_overall["dice_after"]
                    save_best_checkpoint(
                        {
                            "epoch": epoch, "state_dict": adapter.model.state_dict(),
                            "img_size": [256, 256], "model_key": spec.model_key,
                            "best_dice_after": best_dice, "args": cfg_dict,
                        },
                        str(ckpt_dir), "best_dice.pth.tar",
                    )
                if not np.isnan(val_overall["ssim_after"]) and val_overall["ssim_after"] > best_ssim:
                    best_ssim = val_overall["ssim_after"]

            if epoch == spec.epochs:
                save_history_checkpoint(
                    {
                        "epoch": epoch, "state_dict": adapter.model.state_dict(),
                        "img_size": [256, 256], "model_key": spec.model_key,
                        "best_dice_after": best_dice, "best_ssim_after": best_ssim,
                        "args": cfg_dict,
                    },
                    str(ckpt_dir), f"ep{epoch:04d}.pth.tar", max_keep=2,
                )

            row = {f"train_{k}": v for k, v in tr_stats.items() if k != "lr"}
            row.update({"epoch": epoch, "lr": tr_stats["lr"], "epoch_sec": ep_sec})
            if val_overall is not None:
                row.update({f"val_{k}": v for k, v in val_overall.items()})
            append_csv_dict(csv_path, EPOCH_CSV_FIELDS, row)
            if do_val:
                for pt, s in val_by_pt.items():
                    append_csv_dict(pair_csv_path, PAIR_CSV_FIELDS, {**s, "epoch": epoch, "pair_type": pt})

    train_sec = time.time() - t_train0
    copy_train_logs(tmp_exp_dir, reg_exp_dir)

    # Load selected checkpoint and run unified test evaluation
    t_ev0 = time.time()
    ckpt_path = ckpt_dir / effective_ckpt
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Expected checkpoint missing: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    adapter.model.load_state_dict(ckpt["state_dict"])
    adapter.model.eval()

    test_set = CAMUSInferDataset(spec.test_manifest, transforms=None, return_meta=True)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    eval_res = evaluate_loader(
        adapter=adapter, loader=test_loader, num_classes=num_classes, device=device,
        identity=False, seg_warp="bilinear_onehot", eval_ice=True,
        save_fig_dir=str(reg_exp_dir / "figures"), max_figs=spec.max_fig,
        one_fig_per_pair_type=False, print_examples=0,
    )
    export_eval_report(
        out_dir=str(reg_exp_dir),
        eval_res=eval_res,
        meta={
            "mode": f"baseline/{spec.model_key}",
            "checkpoint": str(ckpt_path),
            "test_dir": spec.test_manifest,
            "num_cases": len(test_set),
            "num_classes": num_classes,
            "seg_warp": "bilinear_onehot",
        },
    )
    eval_sec = time.time() - t_ev0
    summary = verify_eval_outputs(reg_exp_dir, require_figs=True, min_figs=min(4, spec.max_fig))
    params_m, lat_mean, lat_std = profile_adapter_latency(adapter, device, img_size=(256, 256))

    del adapter, optimizer, train_set, val_set, test_set
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary, train_sec, eval_sec, params_m, lat_mean, lat_std


# =============================================================================
# Pre-Prune Auxiliary Evaluations (Clinical Cycles, Speckle Stress, CAMUS 4CH/2CH)
# =============================================================================
def _clinical_model_flags(spec: ExperimentSpec, tmp_exp_dir: Path, effective_ckpt: str) -> List[str]:
    if spec.runner == "identity":
        return ["--identity"]
    if spec.runner == "classical_baseline":
        return ["--baseline_name", spec.model_key]
    if spec.runner == "deep_baseline":
        return ["--baseline_name", spec.model_key, "--exp_dir", str(tmp_exp_dir), "--ckpt_name", effective_ckpt]
    if spec.runner == "proposed":
        return ["--proposed_exp_dir", str(tmp_exp_dir), "--ckpt_name", effective_ckpt]
    if spec.runner == "tm2d_cli":
        return ["--exp_dir", str(tmp_exp_dir), "--ckpt_name", effective_ckpt]
    raise ValueError(f"Unknown runner for clinical_eval: {spec.runner}")


def run_auxiliary_evals(
    spec: ExperimentSpec,
    tmp_exp_dir: Path,
    reg_exp_dir: Path,
    effective_ckpt: str,
    env: Dict[str, str],
) -> Dict[str, Any]:
    """Run scheduled Clinical (Table 5), Speckle Stress (Table 6B), and CAMUS 4c 4CH/2CH (Table 6C) BEFORE pruning."""
    aux: Dict[str, Any] = {}
    cli_script = str(BENCH_ROOT / "clinical_eval.py")
    model_flags = _clinical_model_flags(spec, tmp_exp_dir, effective_ckpt)

    if spec.run_clinical and Path(spec.cycles_manifest).exists():
        cmd = [
            str(PYTHON_EXE), cli_script, "--mode", "clinical",
            *model_flags,
            "--cycles_manifest", spec.cycles_manifest,
            "--out_dir", str(reg_exp_dir),
        ]
        run_subprocess(cmd, env=env, log_file=reg_exp_dir / "clinical_stdout.log")
        cpath = reg_exp_dir / "clinical_metrics.json"
        if not cpath.exists():
            raise ValueError(f"Expected clinical_metrics.json missing: {cpath}")
        with open(cpath, "r", encoding="utf-8") as f:
            aux["clinical"] = json.load(f)

    if spec.run_stress and Path(spec.test_manifest).exists():
        cmd = [
            str(PYTHON_EXE), cli_script, "--mode", "stress",
            *model_flags,
            "--test_manifest", spec.test_manifest,
            "--out_dir", str(reg_exp_dir),
        ]
        run_subprocess(cmd, env=env, log_file=reg_exp_dir / "stress_stdout.log")
        spath = reg_exp_dir / "stress_test.json"
        if not spath.exists():
            raise ValueError(f"Expected stress_test.json missing: {spath}")
        with open(spath, "r", encoding="utf-8") as f:
            aux["stress"] = json.load(f)

    if spec.run_camus:
        for tag, manifest_name in [
            ("camus_4ch", "camus_4ch_disjoint_ed_es.jsonl"),
            ("camus_2ch", "camus_2ch_ed_es.jsonl"),
        ]:
            mpath = CAMUS_DATA_DIR / manifest_name
            if not mpath.exists():
                print(f"[WARN] CAMUS manifest missing, skipping {tag}: {mpath}")
                continue
            out_sub = reg_exp_dir / tag
            cmd = [
                str(PYTHON_EXE), cli_script, "--mode", "camus_4c",
                *model_flags,
                "--test_manifest", str(mpath),
                "--out_dir", str(out_sub),
            ]
            run_subprocess(cmd, env=env, log_file=out_sub / "camus_stdout.log")
            jpath = out_sub / "camus_4c_summary.json"
            if not jpath.exists():
                raise ValueError(f"Expected camus_4c_summary.json missing: {jpath}")
            with open(jpath, "r", encoding="utf-8") as f:
                aux[tag] = json.load(f)

    if spec.run_cardiacudc:
        if not CARDIACUDC_MANIFEST.exists():
            raise FileNotFoundError(f"CardiacUDC manifest missing: {CARDIACUDC_MANIFEST}")
        out_sub = reg_exp_dir / "cardiacudc_eval"
        cmd = [
            str(PYTHON_EXE), cli_script, "--mode", "cardiacudc",
            *model_flags,
            "--test_manifest", str(CARDIACUDC_MANIFEST),
            "--out_dir", str(out_sub),
        ]
        run_subprocess(cmd, env=env, log_file=out_sub / "cardiacudc_stdout.log")
        jpath = out_sub / "cardiacudc_metrics.json"
        if not jpath.exists():
            raise ValueError(f"Expected cardiacudc_metrics.json missing: {jpath}")
        with open(jpath, "r", encoding="utf-8") as f:
            c_data = json.load(f)
        d4 = float(c_data.get("overall", {}).get("dice_4ch_after", {}).get("mean", float("nan")))
        if math.isnan(d4) or math.isinf(d4):
            raise ValueError(f"Integrity check FAILED: cardiacudc dice_4ch_after is {d4}")
        aux["cardiacudc"] = c_data

    if spec.run_topo_audit and Path(spec.test_manifest).exists():
        out_sub = reg_exp_dir / "topo_audit"
        cmd = [
            str(PYTHON_EXE), cli_script, "--mode", "topo_audit",
            *model_flags,
            "--test_manifest", spec.test_manifest,
            "--out_dir", str(out_sub),
        ]
        run_subprocess(cmd, env=env, log_file=out_sub / "topo_audit_stdout.log")
        jpath = out_sub / "topo_audit.json"
        if not jpath.exists():
            raise ValueError(f"Expected topo_audit.json missing: {jpath}")
        with open(jpath, "r", encoding="utf-8") as f:
            t_data = json.load(f)
        f4d = float(t_data.get("overall", {}).get("fold_pct_heart_4dir", {}).get("mean", float("nan")))
        if math.isnan(f4d) or math.isinf(f4d):
            raise ValueError(f"Integrity check FAILED: topo_audit fold_pct_heart_4dir is {f4d}")
        aux["topo_audit"] = t_data

    return aux


# =============================================================================
# Strict Integrity Verification & Evaluate-Then-Prune
# =============================================================================
REQUIRED_EVAL_FILES = [
    "summary.json",
    "case_metrics.csv",
    "summary_metrics.csv",
    "summary_by_pair_type.csv",
    "summary_by_quality.csv",
]

REQUIRED_FINITE_KEYS = [
    "dice_before", "dice_after", "delta_dice",
    "dice_c1_after", "dice_c2_after",
    "hd95_mm_before", "hd95_mm_after",
    "assd_mm_before", "assd_mm_after",
    "ssim_before", "ssim_after",
    "lncc_before", "lncc_after",
    "fold_ratio", "fold_ratio_heart",
    "log_jac_std", "ice_px", "ice_heart_px",
]


def verify_eval_outputs(out_dir: Path, require_figs: bool = True, min_figs: int = 4) -> Dict[str, Any]:
    for fname in REQUIRED_EVAL_FILES:
        fpath = out_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise ValueError(f"Integrity check FAILED: missing or empty {fpath}")

    with open(out_dir / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    num_cases = int(summary.get("num_cases", 0))
    if num_cases <= 0:
        raise ValueError(f"Integrity check FAILED: num_cases={num_cases} in {out_dir / 'summary.json'}")

    overall = summary.get("overall", {})
    for k in REQUIRED_FINITE_KEYS:
        entry = overall.get(k)
        if not isinstance(entry, dict) or "mean" not in entry:
            raise ValueError(f"Integrity check FAILED: missing overall['{k}'] in summary.json")
        val = float(entry["mean"])
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"Integrity check FAILED: overall['{k}'].mean is {val} (NaN/Inf)")
        if int(entry.get("count", 0)) <= 0:
            raise ValueError(f"Integrity check FAILED: overall['{k}'].count == 0")

    with open(out_dir / "case_metrics.csv", "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if len(rows) - 1 != num_cases:
        raise ValueError(
            f"Integrity check FAILED: case_metrics.csv has {len(rows) - 1} data rows != num_cases={num_cases}"
        )

    if require_figs:
        fig_dir = out_dir / "figures"
        pngs = [p for p in fig_dir.glob("*.png") if p.stat().st_size > 1024] if fig_dir.exists() else []
        if len(pngs) < min_figs:
            raise ValueError(f"Integrity check FAILED: expected >= {min_figs} valid PNGs in {fig_dir}, found {len(pngs)}")

    print(
        f"[IntegrityCheck PASS] {out_dir} | num_cases={num_cases} | "
        f"Dice={overall['dice_after']['mean']:.4f} | Fold_H={overall['fold_ratio_heart']['mean']*100:.4f}%"
    )
    return summary


def prune_or_archive_checkpoints(
    tmp_exp_dir: Path,
    reg_exp_dir: Path,
    keep_checkpoint: bool,
    ckpt_select: str,
) -> Dict[str, Any]:
    ckpt_dir = tmp_exp_dir / "checkpoints"
    removed_files: List[str] = []
    removed_bytes = 0
    kept_path: Optional[str] = None

    if keep_checkpoint and ckpt_dir.exists():
        src = ckpt_dir / ckpt_select
        if src.exists():
            dst_dir = reg_exp_dir / "checkpoints"
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / ckpt_select
            shutil.copy2(src, dst)
            kept_path = str(dst)
            print(f"[CheckpointKeep] Archived winning checkpoint -> {dst} ({dst.stat().st_size / (1024**2):.1f} MB)")

    if tmp_exp_dir.exists():
        for p in tmp_exp_dir.rglob("*.pth*"):
            try:
                sz = p.stat().st_size
                p.unlink()
                removed_files.append(p.name)
                removed_bytes += sz
            except OSError as e:
                print(f"[WARN] Could not remove {p}: {e}")
        shutil.rmtree(tmp_exp_dir, ignore_errors=True)

    stray = list(tmp_exp_dir.rglob("*.pth*")) if tmp_exp_dir.exists() else []
    if stray:
        raise RuntimeError(f"Checkpoint pruning incomplete! Remaining files: {stray}")

    freed_mb = round(removed_bytes / (1024 ** 2), 2)
    print(f"[PruneDone] Deleted {len(removed_files)} checkpoint files ({freed_mb:.1f} MB freed) | kept={kept_path}")
    return {
        "ckpt_pruned": (not keep_checkpoint),
        "deleted_count": len(removed_files),
        "freed_mb": freed_mb,
        "kept_checkpoint": kept_path,
    }


# =============================================================================
# Master Results Ledger (Upsert by exp_id)
# =============================================================================
MASTER_CSV_FIELDS = [
    "exp_id", "stage", "split", "supervision", "model_family", "backbone", "model_key",
    "params_m", "infer_ms_pair", "ckpt_used",
    "dice_before", "dice_after", "delta_dice",
    "dice_lv", "dice_myo",
    "dice_ed_to_es", "dice_es_to_ed", "dice_ed_to_mid", "dice_mid_to_es",
    "hd95_mm_before", "hd95_mm_after", "assd_mm_before", "assd_mm_after",
    "ssim_before", "ssim_after", "lncc_before", "lncc_after",
    "fold_pct_global", "fold_pct_heart", "log_jac_std",
    "ice_px", "ice_heart_px", "disp_abs_mean_px", "disp_heart_bg_ratio",
    "final_ep_dice_after", "final_ep_fold_pct_heart",
    "es_prop_dice", "cycle_mean_dice", "closure_drift_mm", "ef_mae_mask", "ef_pearson_r",
    "stress_s030_dice", "stress_shadow_dice",
    "camus4c_lv_myo", "camus4c_la", "camus2c_lv_myo", "camus2c_la",
    "cardiacudc_4ch", "cardiacudc_lv", "cardiacudc_unseen3ch", "cardiacudc_fold4d_pct", "cardiacudc_fac_mae",
    "topo_fold4d_heart_pct", "topo_analytic_inv_px",
    "train_sec", "eval_sec", "ckpt_pruned", "free_f_gb", "free_c_gb",
    "timestamp", "notes",
]


def _m(bundle: Dict[str, Any], key: str, default: float = float("nan")) -> float:
    entry = bundle.get(key)
    if isinstance(entry, dict) and "mean" in entry:
        return float(entry["mean"])
    return default


def _opt_round(val: Any, digits: int = 4) -> Any:
    if val is None or val == "":
        return ""
    try:
        fv = float(val)
        return "" if (math.isnan(fv) or math.isinf(fv)) else round(fv, digits)
    except (TypeError, ValueError):
        return ""


def extract_master_row(
    spec: ExperimentSpec,
    summary: Dict[str, Any],
    final_ep_summary: Optional[Dict[str, Any]],
    aux_evals: Dict[str, Any],
    effective_ckpt: str,
    params_m: float,
    infer_ms_pair: float,
    train_sec: float,
    eval_sec: float,
    ckpt_pruned: bool,
    free_f_gb: float,
    free_c_gb: float,
) -> Dict[str, Any]:
    ov = summary["overall"]
    by_pt = summary.get("by_pair_type", {})

    def pt_dice(name: str) -> float:
        return _m(by_pt.get(name, {}), "dice_after")

    fin_dice = _m(final_ep_summary["overall"], "dice_after") if final_ep_summary else float("nan")
    fin_fold_h = _m(final_ep_summary["overall"], "fold_ratio_heart") * 100.0 if final_ep_summary else float("nan")

    clin = aux_evals.get("clinical", {})
    tr_c = clin.get("tracking", {})
    ef_c = clin.get("ef_direct_vs_gt_mask", {})
    st_c = aux_evals.get("stress", {}).get("conditions", {})
    c4_o = aux_evals.get("camus_4ch", {}).get("overall", {})
    c2_o = aux_evals.get("camus_2ch", {}).get("overall", {})
    cu_o = aux_evals.get("cardiacudc", {}).get("overall", {})
    tp_o = aux_evals.get("topo_audit", {}).get("overall", {})

    return {
        "exp_id": spec.exp_id,
        "stage": spec.stage,
        "split": spec.split,
        "supervision": spec.supervision,
        "model_family": spec.model_family,
        "backbone": spec.backbone,
        "model_key": spec.model_key,
        "params_m": round(params_m, 4),
        "infer_ms_pair": round(infer_ms_pair, 3),
        "ckpt_used": effective_ckpt,
        "dice_before": round(_m(ov, "dice_before"), 6),
        "dice_after": round(_m(ov, "dice_after"), 6),
        "delta_dice": round(_m(ov, "delta_dice"), 6),
        "dice_lv": round(_m(ov, "dice_c1_after"), 6),
        "dice_myo": round(_m(ov, "dice_c2_after"), 6),
        "dice_ed_to_es": round(pt_dice("ed_to_es"), 6),
        "dice_es_to_ed": round(pt_dice("es_to_ed"), 6),
        "dice_ed_to_mid": round(pt_dice("ed_to_mid"), 6),
        "dice_mid_to_es": round(pt_dice("mid_to_es"), 6),
        "hd95_mm_before": round(_m(ov, "hd95_mm_before"), 4),
        "hd95_mm_after": round(_m(ov, "hd95_mm_after"), 4),
        "assd_mm_before": round(_m(ov, "assd_mm_before"), 4),
        "assd_mm_after": round(_m(ov, "assd_mm_after"), 4),
        "ssim_before": round(_m(ov, "ssim_before"), 6),
        "ssim_after": round(_m(ov, "ssim_after"), 6),
        "lncc_before": round(_m(ov, "lncc_before"), 6),
        "lncc_after": round(_m(ov, "lncc_after"), 6),
        "fold_pct_global": round(_m(ov, "fold_ratio") * 100.0, 5),
        "fold_pct_heart": round(_m(ov, "fold_ratio_heart") * 100.0, 5),
        "log_jac_std": round(_m(ov, "log_jac_std"), 6),
        "ice_px": round(_m(ov, "ice_px"), 5),
        "ice_heart_px": round(_m(ov, "ice_heart_px"), 5),
        "disp_abs_mean_px": round(_m(ov, "disp_abs_mean_px"), 5),
        "disp_heart_bg_ratio": round(_m(ov, "disp_heart_bg_ratio"), 4),
        "final_ep_dice_after": _opt_round(fin_dice, 6),
        "final_ep_fold_pct_heart": _opt_round(fin_fold_h, 5),
        "es_prop_dice": _opt_round(tr_c.get("es_prop_dice", {}).get("mean"), 4),
        "cycle_mean_dice": _opt_round(tr_c.get("cycle_mean_dice", {}).get("mean"), 4),
        "closure_drift_mm": _opt_round(tr_c.get("closure_drift_mm", {}).get("mean"), 3),
        "ef_mae_mask": _opt_round(ef_c.get("mae"), 3),
        "ef_pearson_r": _opt_round(ef_c.get("pearson_r"), 4),
        "stress_s030_dice": _opt_round(st_c.get("speckle_0.30", {}).get("dice_mean"), 4),
        "stress_shadow_dice": _opt_round(st_c.get("shadow_gain", {}).get("dice_mean"), 4),
        "camus4c_lv_myo": _opt_round(c4_o.get("dice_lv_myo_after", {}).get("mean"), 4),
        "camus4c_la": _opt_round(c4_o.get("dice_la_after", {}).get("mean"), 4),
        "camus2c_lv_myo": _opt_round(c2_o.get("dice_lv_myo_after", {}).get("mean"), 4),
        "camus2c_la": _opt_round(c2_o.get("dice_la_after", {}).get("mean"), 4),
        "cardiacudc_4ch": _opt_round(cu_o.get("dice_4ch_after", {}).get("mean"), 4),
        "cardiacudc_lv": _opt_round(cu_o.get("dice_lv_after", {}).get("mean"), 4),
        "cardiacudc_unseen3ch": _opt_round(cu_o.get("dice_unseen_3ch_after", {}).get("mean"), 4),
        "cardiacudc_fold4d_pct": _opt_round(cu_o.get("fold_pct_heart_4dir", {}).get("mean"), 4),
        "cardiacudc_fac_mae": _opt_round(cu_o.get("lv_fac_mae_vs_gt"), 3),
        "topo_fold4d_heart_pct": _opt_round(tp_o.get("fold_pct_heart_4dir", {}).get("mean"), 4),
        "topo_analytic_inv_px": _opt_round(tp_o.get("analytic_inv_res_heart_px", {}).get("mean"), 4),
        "train_sec": round(train_sec, 1),
        "eval_sec": round(eval_sec, 1),
        "ckpt_pruned": ckpt_pruned,
        "free_f_gb": free_f_gb,
        "free_c_gb": free_c_gb,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "notes": spec.notes,
    }


def upsert_master_csv(row: Dict[str, Any], csv_path: Path = MASTER_CSV_PATH):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    found = False
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r.get("exp_id") == row["exp_id"]:
                    rows.append({k: row.get(k, "") for k in MASTER_CSV_FIELDS})
                    found = True
                else:
                    rows.append({k: r.get(k, "") for k in MASTER_CSV_FIELDS})
    if not found:
        rows.append({k: row.get(k, "") for k in MASTER_CSV_FIELDS})

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MASTER_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# CLI Builders (`tm2d_cli` and `proposed`)
# =============================================================================
def build_tm2d_train_cmd(spec: ExperimentSpec, tmp_root: Path) -> List[str]:
    cmd = [
        str(PYTHON_EXE), str(REPO_ROOT / "train_TransMorph.py"),
        "--train_dir", spec.train_manifest,
        "--val_dir", spec.val_manifest,
        "--view", "4CH",
        "--img_size", "256", "256",
        "--backbone", spec.backbone,
        "--model_key", spec.model_key,
        "--flow_smooth_sigma", str(spec.flow_smooth_sigma),
        "--epochs", str(spec.epochs),
        "--batch_size", str(spec.batch_size),
        "--lr", str(spec.lr),
        "--lr_schedule", spec.lr_schedule,
        "--seed", str(spec.seed),
        "--workers", "0",
        "--amp", "--cache_ram",
        "--sim_loss", spec.sim_loss,
        "--reg_type", spec.reg_type,
        "--lambda_img", str(spec.lambda_img),
        "--lambda_dice", str(spec.lambda_dice),
        "--lambda_reg", str(spec.lambda_reg),
        "--lambda_ic", str(spec.lambda_ic),
        "--lambda_jac", str(spec.lambda_jac),
        "--train_sim_roi", spec.train_sim_roi,
        "--roi_sim_alpha", str(spec.roi_sim_alpha),
        "--exp_name", spec.exp_id,
        "--save_root", str(tmp_root),
        "--val_interval", str(spec.val_interval),
        "--val_by_pair_type",
        "--save_freq", str(spec.epochs),
        "--max_keep_ckpt", "2",
        "--print_freq", "173",
    ]
    if spec.aug:
        cmd.append("--aug")
    if spec.balance_pair_types:
        cmd.append("--balance_pair_types")
    return cmd


def build_proposed_train_cmd(spec: ExperimentSpec, tmp_root: Path) -> List[str]:
    cmd = [
        str(PYTHON_EXE), "-m", "tm2d.proposed.trainer",
        "--mode", "train",
        "--train_dir", spec.train_manifest,
        "--val_dir", spec.val_manifest,
        "--save_root", str(tmp_root),
        "--exp_name", spec.exp_id,
        "--epochs", str(spec.epochs),
        "--batch_size", str(spec.batch_size),
        "--lr", str(spec.lr),
        "--seed", str(spec.seed),
        "--workers", "0",
        "--amp", "--cache_ram",
        "--lambda_dice", str(spec.lambda_dice),
        "--train_sim_roi", spec.train_sim_roi,
        "--val_interval", str(spec.val_interval),
        "--save_freq", str(spec.epochs),
        "--max_keep_ckpt", "2",
    ]
    if spec.triplet_manifest:
        cmd.extend(["--triplet_manifest", spec.triplet_manifest])
    elif float(spec.extra_args.get("lambda_trans", 0.5)) <= 0.0:
        cmd.append("--no_auto_mine_triplets")
    if spec.aug:
        cmd.append("--aug")
    if spec.balance_pair_types:
        cmd.append("--balance_pair_types")
    for k, v in spec.extra_args.items():
        if isinstance(v, bool):
            cmd.append(f"--{k}" if v else f"--no_{k}")
        elif v is not None:
            cmd.extend([f"--{k}", str(v)])
    return cmd


def copy_train_logs(tmp_exp_dir: Path, reg_exp_dir: Path):
    dst = reg_exp_dir / "train_logs"
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "metrics.csv", "metrics_pair_type.csv", "logfile.log"):
        src = tmp_exp_dir / fname
        if src.exists():
            shutil.copy2(src, dst / fname)


# =============================================================================
# Main Execution Engine for a Single ExperimentSpec
# =============================================================================
def execute_experiment(
    spec: ExperimentSpec,
    env: Dict[str, str],
    skip_done: bool = True,
    prune_ckpt: bool = True,
    dry_run: bool = False,
) -> Optional[Dict[str, Any]]:
    reg_exp_dir = REGISTRY_ROOT / spec.exp_id
    done_marker = reg_exp_dir / "DONE.ok"
    tmp_exp_dir = TMP_CKPT_ROOT / spec.exp_id

    if skip_done and done_marker.exists():
        print(f"[SKIP] {spec.exp_id} already verified (DONE.ok exists).")
        return None

    # Determine checkpoint selection rule (MASTER_PROTOCOL.md §3.1 & #12/#17)
    if spec.runner in ("identity", "classical_baseline"):
        effective_ckpt = spec.runner
        ckpt_selection_label = spec.runner
    elif spec.supervision == "unsupervised" or spec.lambda_dice <= 0.0:
        effective_ckpt = f"ep{spec.epochs:04d}.pth.tar"
        ckpt_selection_label = "last_epoch"
        if spec.train_sim_roi not in ("sector", "none"):
            raise ValueError(f"Track A purity violation in {spec.exp_id}: train_sim_roi={spec.train_sim_roi}")
    else:
        effective_ckpt = spec.ckpt_select
        ckpt_selection_label = "best_dice"

    print("\n" + "=" * 84)
    print(f"[START] {spec.exp_id} | stage={spec.stage} | runner={spec.runner} | sup={spec.supervision}")
    print(f"        model={spec.backbone}/{spec.model_key} | ckpt={effective_ckpt} ({ckpt_selection_label}) | "
          f"dice={spec.lambda_dice} | roi={spec.train_sim_roi} | seed={spec.seed} | keep={spec.keep_checkpoint}")
    print(f"        evals: clin={spec.run_clinical} | stress={spec.run_stress} | camus={spec.run_camus} | "
          f"cudc={spec.run_cardiacudc} | topo={spec.run_topo_audit}")
    print("=" * 84)

    if dry_run:
        if spec.runner == "tm2d_cli":
            print("DRY-RUN train:", " ".join(build_tm2d_train_cmd(spec, TMP_CKPT_ROOT)))
        elif spec.runner == "proposed":
            print("DRY-RUN train:", " ".join(build_proposed_train_cmd(spec, TMP_CKPT_ROOT)))
        elif spec.runner == "deep_baseline":
            print(f"DRY-RUN deep_baseline: model={spec.model_key} sim={spec.sim_loss} reg={spec.reg_type}({spec.lambda_reg}) "
                  f"ic={spec.lambda_ic} jac={spec.lambda_jac} triplets={spec.triplet_manifest} extra={spec.extra_args}")
        print("DRY-RUN registry:", reg_exp_dir)
        return None

    c_before, f_before = assert_disk_safe(f"before {spec.exp_id}")
    reg_exp_dir.mkdir(parents=True, exist_ok=True)

    train_sec = 0.0
    eval_sec = 0.0
    params_m = 0.0
    infer_ms_pair = 0.0
    infer_ms_std = 0.0
    final_ep_summary: Optional[Dict[str, Any]] = None
    aux_evals: Dict[str, Any] = {}
    prune_info: Dict[str, Any] = {"ckpt_pruned": False, "deleted_count": 0, "freed_mb": 0.0, "kept_checkpoint": None}

    if spec.runner == "identity":
        eval_cmd = [
            str(PYTHON_EXE), str(REPO_ROOT / "infer_TransMorph.py"),
            "--identity", "--test_dir", spec.test_manifest,
            "--out_dir", str(reg_exp_dir), "--save_fig", "--max_fig", str(spec.max_fig),
        ]
        eval_sec = run_subprocess(eval_cmd, env=env, log_file=reg_exp_dir / "eval_stdout.log")
        summary = verify_eval_outputs(reg_exp_dir, require_figs=True, min_figs=min(4, spec.max_fig))
        aux_evals = run_auxiliary_evals(spec, tmp_exp_dir, reg_exp_dir, effective_ckpt, env)

    elif spec.runner == "classical_baseline":
        summary, eval_sec, infer_ms_pair, infer_ms_std = run_classical_baseline_eval(spec, reg_exp_dir)
        aux_evals = run_auxiliary_evals(spec, tmp_exp_dir, reg_exp_dir, effective_ckpt, env)

    elif spec.runner == "deep_baseline":
        summary, train_sec, eval_sec, params_m, infer_ms_pair, infer_ms_std = run_deep_baseline_train_eval(
            spec, tmp_exp_dir, reg_exp_dir, effective_ckpt
        )
        if effective_ckpt == f"ep{spec.epochs:04d}.pth.tar":
            final_ep_summary = summary
        aux_evals = run_auxiliary_evals(spec, tmp_exp_dir, reg_exp_dir, effective_ckpt, env)
        if prune_ckpt:
            prune_info = prune_or_archive_checkpoints(tmp_exp_dir, reg_exp_dir, spec.keep_checkpoint, effective_ckpt)

    elif spec.runner == "tm2d_cli":
        if tmp_exp_dir.exists():
            shutil.rmtree(tmp_exp_dir, ignore_errors=True)
        train_cmd = build_tm2d_train_cmd(spec, TMP_CKPT_ROOT)
        train_sec = run_subprocess(train_cmd, env=env, log_file=reg_exp_dir / "train_stdout.log")
        copy_train_logs(tmp_exp_dir, reg_exp_dir)

        eval_cmd = [
            str(PYTHON_EXE), str(REPO_ROOT / "infer_TransMorph.py"),
            "--test_dir", spec.test_manifest,
            "--exp_dir", str(tmp_exp_dir),
            "--ckpt_name", effective_ckpt,
            "--out_dir", str(reg_exp_dir),
            "--save_fig", "--max_fig", str(spec.max_fig),
        ]
        eval_sec = run_subprocess(eval_cmd, env=env, log_file=reg_exp_dir / "eval_stdout.log")
        summary = verify_eval_outputs(reg_exp_dir, require_figs=True, min_figs=min(4, spec.max_fig))
        final_ckpt_name = f"ep{spec.epochs:04d}.pth.tar"
        if effective_ckpt == final_ckpt_name:
            final_ep_summary = summary
        elif spec.also_eval_final_ep and (tmp_exp_dir / "checkpoints" / final_ckpt_name).exists():
            fin_dir = reg_exp_dir / "eval_final_ep"
            fin_cmd = [
                str(PYTHON_EXE), str(REPO_ROOT / "infer_TransMorph.py"),
                "--test_dir", spec.test_manifest, "--exp_dir", str(tmp_exp_dir),
                "--ckpt_name", final_ckpt_name, "--out_dir", str(fin_dir),
            ]
            run_subprocess(fin_cmd, env=env, log_file=fin_dir / "eval_stdout.log")
            final_ep_summary = verify_eval_outputs(fin_dir, require_figs=False)

        params_m, infer_ms_pair, infer_ms_std = profile_tm2d_model(
            spec.backbone, spec.model_key, spec.flow_smooth_sigma
        )
        aux_evals = run_auxiliary_evals(spec, tmp_exp_dir, reg_exp_dir, effective_ckpt, env)
        if prune_ckpt:
            prune_info = prune_or_archive_checkpoints(tmp_exp_dir, reg_exp_dir, spec.keep_checkpoint, effective_ckpt)

    elif spec.runner == "proposed":
        if tmp_exp_dir.exists():
            shutil.rmtree(tmp_exp_dir, ignore_errors=True)
        train_cmd = build_proposed_train_cmd(spec, TMP_CKPT_ROOT)
        train_sec = run_subprocess(train_cmd, env=env, log_file=reg_exp_dir / "train_stdout.log")
        copy_train_logs(tmp_exp_dir, reg_exp_dir)

        eval_cmd = [
            str(PYTHON_EXE), "-m", "tm2d.proposed.trainer",
            "--mode", "eval",
            "--exp_dir", str(tmp_exp_dir),
            "--ckpt_name", effective_ckpt,
            "--test_dir", spec.test_manifest,
            "--out_dir", str(reg_exp_dir),
            "--save_fig",
            ("--save_gate_fig" if spec.max_fig >= 8 else "--no_save_gate_fig"),
            "--max_fig", str(spec.max_fig),
        ]
        eval_sec = run_subprocess(eval_cmd, env=env, log_file=reg_exp_dir / "eval_stdout.log")
        summary = verify_eval_outputs(reg_exp_dir, require_figs=True, min_figs=min(4, spec.max_fig))
        if effective_ckpt == f"ep{spec.epochs:04d}.pth.tar":
            final_ep_summary = summary
        params_m = float(summary.get("params_m", 0.0))
        infer_ms_pair = float(summary.get("latency_ms_mean", 0.0))
        infer_ms_std = float(summary.get("latency_ms_std", 0.0))

        aux_evals = run_auxiliary_evals(spec, tmp_exp_dir, reg_exp_dir, effective_ckpt, env)
        if prune_ckpt:
            prune_info = prune_or_archive_checkpoints(tmp_exp_dir, reg_exp_dir, spec.keep_checkpoint, effective_ckpt)

    else:
        raise ValueError(f"Unsupported runner: {spec.runner}")

    # Enrich summary.json with MASTER_PROTOCOL.md §4.3 provenance keys
    summary.update({
        "exp_id": spec.exp_id,
        "table_id": spec.stage,
        "track": "unsup" if spec.supervision in ("unsupervised", "classical", "identity") else spec.supervision,
        "method_name": spec.model_family,
        "method_family": spec.model_family,
        "fold": spec.split,
        "seed": spec.seed,
        "lambda_dice": spec.lambda_dice,
        "train_sim_roi": spec.train_sim_roi,
        "ckpt_selection": ckpt_selection_label,
        "ckpt_used": effective_ckpt,
        "params_m": params_m,
        "latency_ms_mean": infer_ms_pair,
        "latency_ms_std": infer_ms_std,
        "latency_profiled_isolated": True,
        "train_time_sec": round(train_sec, 2),
        "checkpoint_pruned": bool(prune_info["ckpt_pruned"]),
    })
    with open(reg_exp_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    c_after, f_after = assert_disk_safe(f"after {spec.exp_id}")

    meta = {
        "spec": asdict(spec),
        "effective_ckpt": effective_ckpt,
        "ckpt_selection": ckpt_selection_label,
        "params_m": params_m,
        "infer_ms_pair": infer_ms_pair,
        "infer_ms_std": infer_ms_std,
        "latency_profiled_isolated": True,
        "train_sec": round(train_sec, 2),
        "eval_sec": round(eval_sec, 2),
        "disk_before_gb": {"C": c_before, "F": f_before},
        "disk_after_gb": {"C": c_after, "F": f_after},
        "prune": prune_info,
        "aux_completed": list(aux_evals.keys()),
        "completed_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    with open(reg_exp_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    row = extract_master_row(
        spec=spec, summary=summary, final_ep_summary=final_ep_summary,
        aux_evals=aux_evals, effective_ckpt=effective_ckpt,
        params_m=params_m, infer_ms_pair=infer_ms_pair,
        train_sec=train_sec, eval_sec=eval_sec,
        ckpt_pruned=bool(prune_info["ckpt_pruned"]),
        free_f_gb=f_after, free_c_gb=c_after,
    )
    upsert_master_csv(row)

    with open(done_marker, "w", encoding="utf-8") as f:
        f.write(f"VERIFIED {meta['completed_at']}\n")

    print(
        f"[DONE] {spec.exp_id} | Dice={row['dice_after']:.4f} (LV={row['dice_lv']:.4f}, Myo={row['dice_myo']:.4f}) | "
        f"ED->ES={row['dice_ed_to_es']:.4f} ES->ED={row['dice_es_to_ed']:.4f} | "
        f"HD95={row['hd95_mm_after']:.2f}mm | FoldH={row['fold_pct_heart']:.4f}% | "
        f"ESProp={row['es_prop_dice']} EF_MAE={row['ef_mae_mask']} | "
        f"C4CH={row['camus4c_lv_myo']}/{row['camus4c_la']} C2CH={row['camus2c_lv_myo']}/{row['camus2c_la']} | "
        f"F_free={f_after:.2f}GB C_free={c_after:.2f}GB"
    )
    return row


def print_summary_table(exp_ids: List[str]):
    if not MASTER_CSV_PATH.exists():
        print("No master_results.csv yet.")
        return
    with open(MASTER_CSV_PATH, "r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (not exp_ids or r["exp_id"] in exp_ids)]
    if not rows:
        print("No matching rows in master_results.csv.")
        return

    header = (
        f"{'exp_id':28s} | {'Dice':6s} | {'ED->ES':6s} | {'ES->ED':6s} | {'HD95':5s} | {'SSIM':6s} | "
        f"{'FoldH%':7s} | {'ICE':5s} | {'ESProp':6s} | {'EFMAE':5s} | {'C4LV/M':6s} | {'C4LA':6s} | {'C2LV/M':6s} | {'C2LA':6s} | {'LatMs':6s}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in rows:
        def _f(k, fmt):
            v = r.get(k, "")
            return fmt.format(float(v)) if v not in ("", None) else "  N/A"
        print(
            f"{r['exp_id']:28s} | {_f('dice_after','{:6.4f}'):6s} | {_f('dice_ed_to_es','{:6.4f}'):6s} | "
            f"{_f('dice_es_to_ed','{:6.4f}'):6s} | {_f('hd95_mm_after','{:5.2f}'):5s} | {_f('ssim_after','{:6.4f}'):6s} | "
            f"{_f('fold_pct_heart','{:7.4f}'):7s} | {_f('ice_px','{:5.3f}'):5s} | "
            f"{_f('es_prop_dice','{:6.4f}'):6s} | {_f('ef_mae_mask','{:5.2f}'):5s} | "
            f"{_f('camus4c_lv_myo','{:6.4f}'):6s} | {_f('camus4c_la','{:6.4f}'):6s} | "
            f"{_f('camus2c_lv_myo','{:6.4f}'):6s} | {_f('camus2c_la','{:6.4f}'):6s} | {_f('infer_ms_pair','{:6.1f}'):6s}"
        )
    print("=" * len(header))


def parse_args():
    p = argparse.ArgumentParser("Sole GPU Experiment Orchestrator (2D Echocardiography Registration)")
    p.add_argument("--stage", type=str, default=None, help="Run all experiments in a stage (stage0, stage2a, stage2b, stage1, table2)")
    p.add_argument("--exps", type=str, nargs="*", default=None, help="Specific exp_id(s) to run sequentially")
    p.add_argument("--force", action="store_true", help="Re-run even if DONE.ok exists")
    p.add_argument("--no_prune_ckpt", action="store_true", help="Disable automatic post-eval checkpoint pruning")
    p.add_argument("--dry_run", action="store_true", help="Print plan without executing")
    p.add_argument("--list", action="store_true", help="List registered experiments and exit")
    p.add_argument("--show_table", action="store_true", help="Print master_results.csv table and exit")
    return p.parse_args()


def main():
    args = parse_args()
    all_specs = get_all_specs()

    if args.list:
        for eid, sp in all_specs.items():
            done = (REGISTRY_ROOT / eid / "DONE.ok").exists()
            print(f"{eid:32s} | stage={sp.stage:8s} | sup={sp.supervision:17s} | runner={sp.runner:18s} | done={done}")
        return

    if args.show_table:
        print_summary_table(args.exps or [])
        return

    selected: List[ExperimentSpec] = []
    if args.exps:
        for eid in args.exps:
            if eid not in all_specs:
                raise KeyError(f"Unknown exp_id '{eid}'. Available: {list(all_specs.keys())}")
            selected.append(all_specs[eid])
    elif args.stage:
        selected = [sp for sp in all_specs.values() if sp.stage == args.stage]
        if not selected:
            raise ValueError(f"No experiments found for stage='{args.stage}'")
    else:
        raise ValueError("Specify --stage <stage>, --exps <id...>, --list, or --show_table.")

    env = build_safe_env()
    REGISTRY_ROOT.mkdir(parents=True, exist_ok=True)
    TMP_CKPT_ROOT.mkdir(parents=True, exist_ok=True)

    for spec in selected:
        execute_experiment(
            spec=spec, env=env,
            skip_done=(not args.force),
            prune_ckpt=(not args.no_prune_ckpt),
            dry_run=args.dry_run,
        )

    if not args.dry_run:
        print_summary_table([s.exp_id for s in selected])


if __name__ == "__main__":
    main()
