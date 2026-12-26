#!/usr/bin/env python3
"""
Fault-Tolerant Multi-Process Colab Offload Orchestrator for TransMorph4Heart.

Exact parity with `paper_benchmark/run_suite.py` and `paper_benchmark/COLAB_AGY_HANDOFF.md`:
  - Priority 1 (Stage A-rem, 4 runs): t2_w04..w07 (Table 2 Weakly-Sup, lambda_dice=0.5, best_dice.pth.tar)
      * Archives ONLY `t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar` (~28 MB)
  - Priority 2 (Stage B, 12 runs): t3_a00_full_ref + t3_a01..a11 (Table 3 Pure Unsup, ep0020.pth.tar)
  - Priority 3 (Stage C, 35 runs): t4_f{0..4}_{identity,optflow_dis,sitk_diff_demons,vmdiff,tmdiff,lapirn,proposed_v3}

Features:
  - Strict CCF-A fairness: ALWAYS batch_size=16, epochs=20, lr=2e-4, cosine, seed=42, train_sim_roi="sector"
  - Subprocess-per-exp isolation: disjoint _tmp_ckpt/<exp_id> & results_local/<exp_id>, clean CUDA context
  - Tiered multi-process GPU packing with automatic OOM fallback (drops heavy concurrency -> 1 & retries)
  - Fast local SSD mirror (`/content/tm4heart/results_mirror/`) for 2-second zip rebuilds + crash-safe Drive sync
  - Writes `summary.json` and `DONE.ok` STRICTLY LAST to Google Drive FUSE
  - Serialized Drive sync, CSV upsert, and atomic `colab_all_remaining_results.zip` update after EVERY run
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# Canonical Linux Paths
# =============================================================================
WORK_ROOT = Path("/content/tm4heart")
REPO_ROOT = WORK_ROOT / "RaFD" / "TransMorph2D"
BENCH_ROOT = REPO_ROOT / "paper_benchmark"
FIVEFOLD_DATA_DIR = WORK_ROOT / "data" / "TED" / "TED_2D_5fold"
CANONICAL_DATA_DIR = FIVEFOLD_DATA_DIR / "canonical"
CAMUS_DATA_DIR = WORK_ROOT / "data" / "CAMUS_test"

LOCAL_REG_ROOT = WORK_ROOT / "results_local"
LOCAL_MIRROR_ROOT = WORK_ROOT / "results_mirror"
LOCAL_TMP_CKPT = WORK_ROOT / "_tmp_ckpt"
WORKER_LOG_DIR = WORK_ROOT / "worker_logs"
SYNC_LOCK_PATH = WORK_ROOT / ".drive_sync.lock"

RESULTS_DRIVE = Path("/content/drive/MyDrive/Colab-Notebooks/TransMorph4Heart/tm4heart_results")
MASTER_CSV_DRIVE = RESULTS_DRIVE / "master_results_colab.csv"
ALL_ZIP_DRIVE = RESULTS_DRIVE / "colab_all_remaining_results.zip"

ALLOWED_KEPT_CKPT_REL = "t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_colab_env() -> Dict[str, str]:
    for d in ("/content/.cache/torch", "/content/.cache/pip", "/content/.cache/matplotlib"):
        os.makedirs(d, exist_ok=True)
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env["TORCH_HOME"] = "/content/.cache/torch"
    env["PIP_CACHE_DIR"] = "/content/.cache/pip"
    env["MPLCONFIGDIR"] = "/content/.cache/matplotlib"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("NUMEXPR_NUM_THREADS", "2")
    prev_pp = env.get("PYTHONPATH", "")
    parts = [str(REPO_ROOT)] + ([prev_pp] if prev_pp and str(REPO_ROOT) not in prev_pp.split(os.pathsep) else [])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def get_linux_free_gb() -> Tuple[float, float]:
    content_gb = round(shutil.disk_usage("/content").free / (1024 ** 3), 2)
    drive_gb = round(shutil.disk_usage(str(RESULTS_DRIVE)).free / (1024 ** 3), 2) if RESULTS_DRIVE.exists() else 0.0
    return content_gb, drive_gb


def detect_gpu_info() -> Tuple[str, float, str]:
    """Return (gpu_name, total_vram_gb, short_host_tag)."""
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            name = props.name
            vram_gb = props.total_memory / (1024 ** 3)
            low = name.lower()
            if "a100" in low:
                tag = "google_colab_a100"
            elif "h100" in low:
                tag = "google_colab_h100"
            elif "l4" in low:
                tag = "google_colab_l4"
            elif "t4" in low:
                tag = "google_colab_t4"
            else:
                tag = "google_colab_gpu"
            return name, vram_gb, tag
    except Exception:
        pass
    return "CPU", 0.0, "google_colab_cpu"


def query_gpu_mem_mb() -> Tuple[int, int, int]:
    """Return (used_mb, total_mb, util_pct) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        u, t, g = [int(x.strip()) for x in out.split(",")]
        return u, t, g
    except Exception:
        return 0, 0, 0


# =============================================================================
# ExperimentSpec & Exact 51-Run Registry
# =============================================================================
@dataclass
class ExperimentSpec:
    exp_id: str
    stage: str
    split: str
    supervision: str
    runner: str
    model_family: str
    backbone: str
    model_key: str
    train_manifest: str
    val_manifest: str
    test_manifest: str
    cycles_manifest: str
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
    run_clinical: bool = False
    run_stress: bool = False
    run_camus: bool = False
    extra_args: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    tier: str = "light"  # "cpu", "light", "heavy"
    priority: int = 3


def _canonical_paths() -> Tuple[str, str, str, str, str]:
    tr = str(CANONICAL_DATA_DIR / "train_pairs.jsonl")
    va = str(CANONICAL_DATA_DIR / "val_pairs.jsonl")
    te = str(CANONICAL_DATA_DIR / "test_pairs.jsonl")
    cyc = str(CANONICAL_DATA_DIR / "test_cycles.jsonl")
    tri = str(CANONICAL_DATA_DIR / "train_triplets.jsonl")
    return tr, va, te, cyc, tri


def _v3_base_extra() -> Dict[str, Any]:
    return {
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


def build_all_51_specs() -> List[ExperimentSpec]:
    """Build exact 51 Colab Offload specs matching COLAB_AGY_HANDOFF.md & run_suite.py."""
    specs: List[ExperimentSpec] = []
    tr, va, te, cyc, tri = _canonical_paths()

    # -------------------------------------------------------------------------
    # Priority 1: Stage A-rem (4 remaining Table 2 Weakly-Supervised runs)
    # -------------------------------------------------------------------------
    specs.extend([
        ExperimentSpec(
            exp_id="t2_w04_transmorph_bspl", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="deep_baseline", model_family="TransMorph-BSpl-2D", backbone="basic", model_key="TransMorphBSpl2D",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.5, lambda_reg=1.0, lambda_ic=0.1, lambda_jac=10.0,
            max_fig=8, keep_checkpoint=False, ckpt_select="best_dice.pth.tar",
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): TransMorph-BSpl-2D",
            tier="light", priority=1,
        ),
        ExperimentSpec(
            exp_id="t2_w05_transmorph_small", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="tm2d_cli", model_family="TransMorph-Small (sigma=2.5)", backbone="basic", model_key="TransMorph-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=2.5, sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.5, lambda_reg=1.0,
            lambda_ic=0.1, lambda_jac=10.0, max_fig=8, keep_checkpoint=False, ckpt_select="best_dice.pth.tar",
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): TransMorph-Small (sigma=2.5+ssim_lncc+bending+ic+jac+bal+aug)",
            tier="light", priority=1,
        ),
        ExperimentSpec(
            exp_id="t2_w06_transmorph_diff", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="tm2d_cli", model_family="TransMorphDiff-Small", backbone="diff", model_key="TransMorphDiff-Small",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            flow_smooth_sigma=0.0, sim_loss="ssim_lncc", reg_type="grad", lambda_dice=0.5, lambda_reg=0.01,
            lambda_ic=0.1, lambda_jac=10.0, max_fig=8, keep_checkpoint=False, ckpt_select="best_dice.pth.tar",
            run_clinical=True, run_stress=True, run_camus=True,
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): TransMorphDiff-Small (ssim_lncc+bal+aug+ic+jac)",
            tier="light", priority=1,
        ),
        ExperimentSpec(
            exp_id="t2_w07_proposed_v3_weak", stage="stageA", split="canonical", supervision="weakly_supervised",
            runner="proposed", model_family="SpeckleCycleDiff (Ours)", backbone="proposed", model_key="SpeckleCycleDiff",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc, triplet_manifest=tri,
            epochs=20, batch_size=16, lr=2e-4, lambda_dice=0.5, train_sim_roi="sector",
            max_fig=8, keep_checkpoint=True, ckpt_select="best_dice.pth.tar",
            run_clinical=True, run_stress=True, run_camus=True,
            extra_args=_v3_base_extra(),
            notes="Table 2 Weakly-Sup (lambda_dice=0.5): SpeckleCycleDiff v3 (Ours, archived flagship checkpoint)",
            tier="heavy", priority=1,
        ),
    ])

    # -------------------------------------------------------------------------
    # Priority 2: Stage B (12 runs: t3_a00_full_ref + t3_a01..a11)
    # -------------------------------------------------------------------------
    specs.append(ExperimentSpec(
        exp_id="t3_a00_full_ref", stage="stageB", split="canonical", supervision="unsupervised",
        runner="proposed", model_family="SpeckleCycleDiff (Ours)", backbone="proposed", model_key="SpeckleCycleDiff",
        train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc, triplet_manifest=tri,
        epochs=20, batch_size=16, lr=2e-4, lambda_dice=0.0, train_sim_roi="sector",
        balance_pair_types=True, max_fig=4, keep_checkpoint=False,
        run_clinical=True, run_stress=True, run_camus=True,
        extra_args=_v3_base_extra(),
        notes="Table 3 Same-HW Full Reference: 100% identical to s1_proposed_v3_unsup (4-level Siamese Corr-SVF + DualBandGate + MIND/LNCC + Transitive)",
        tier="heavy", priority=2,
    ))

    def _ab(eid: str, note: str, overrides: Dict[str, Any], bal_pair: bool = True, tier: str = "heavy") -> ExperimentSpec:
        ex = _v3_base_extra()
        ex.update(overrides)
        return ExperimentSpec(
            exp_id=eid, stage="stageB", split="canonical", supervision="unsupervised",
            runner="proposed", model_family="SpeckleCycleDiff Ablation", backbone="proposed", model_key="SpeckleCycleDiff",
            train_manifest=tr, val_manifest=va, test_manifest=te, cycles_manifest=cyc,
            triplet_manifest=(tri if float(ex.get("lambda_trans", 0.0)) > 0 else None),
            epochs=20, batch_size=16, lr=2e-4, lambda_dice=0.0, train_sim_roi="sector",
            balance_pair_types=bal_pair, max_fig=4, keep_checkpoint=False,
            run_clinical=True, run_stress=True, run_camus=True,
            extra_args=ex, notes=note, tier=tier, priority=2,
        )

    specs.extend([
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
        _ab("t3_a09_no_trans", "Table 3 Ablation: disable transitive cycle consistency (lambda_trans=0)",
            {"lambda_trans": 0.0}, tier="light"),
        _ab("t3_a10_trans_nodetach", "Table 3 Ablation: transitive cycle without detach_short stop-grad",
            {"lambda_trans": 0.5, "detach_short": False}),
        _ab("t3_a11_no_balance", "Table 3 Ablation: disable pair & triplet type balanced sampling",
            {"balance_triplet_types": False}, bal_pair=False),
    ])

    # -------------------------------------------------------------------------
    # Priority 3: Stage C (35 Table 4 Stratified 5-Fold CV runs)
    # -------------------------------------------------------------------------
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
        fl, ftr, fva, fte, fcyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_identity", stage="stageC", split=fl, supervision="identity",
            runner="identity", model_family="Identity", backbone="identity", model_key="Identity",
            train_manifest=ftr, val_manifest=fva, test_manifest=fte, cycles_manifest=fcyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl}: Identity", tier="cpu", priority=3,
        ))
    for k in range(5):
        fl, ftr, fva, fte, fcyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_optflow_dis", stage="stageC", split=fl, supervision="classical",
            runner="classical_baseline", model_family="DIS Optical Flow", backbone="classical", model_key="optflow_dis",
            train_manifest=ftr, val_manifest=fva, test_manifest=fte, cycles_manifest=fcyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl}: DIS Optical Flow", tier="cpu", priority=3,
        ))
    for k in range(5):
        fl, ftr, fva, fte, fcyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_sitk_diff_demons", stage="stageC", split=fl, supervision="classical",
            runner="classical_baseline", model_family="SITK DiffDemons", backbone="classical", model_key="sitk_diff_demons",
            train_manifest=ftr, val_manifest=fva, test_manifest=fte, cycles_manifest=fcyc,
            epochs=0, aug=False, balance_pair_types=False, max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl}: SITK DiffDemons", tier="cpu", priority=3,
        ))
    for k in range(5):
        fl, ftr, fva, fte, fcyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_vmdiff_unsup", stage="stageC", split=fl, supervision="unsupervised",
            runner="deep_baseline", model_family="VoxelMorph-Diff-2D", backbone="diff", model_key="VoxelMorphDiff2D",
            train_manifest=ftr, val_manifest=fva, test_manifest=fte, cycles_manifest=fcyc,
            sim_loss="ssim_lncc", reg_type="grad", lambda_dice=0.0, lambda_reg=0.01, lambda_ic=0.1, lambda_jac=10.0,
            max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl} Pure Unsup: VoxelMorph-Diff-2D", tier="light", priority=3,
        ))
    for k in range(5):
        fl, ftr, fva, fte, fcyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_tmdiff_unsup", stage="stageC", split=fl, supervision="unsupervised",
            runner="tm2d_cli", model_family="TransMorphDiff-Small", backbone="diff", model_key="TransMorphDiff-Small",
            train_manifest=ftr, val_manifest=fva, test_manifest=fte, cycles_manifest=fcyc,
            flow_smooth_sigma=0.0, sim_loss="ssim_lncc", reg_type="grad", lambda_dice=0.0, lambda_reg=0.01,
            lambda_ic=0.1, lambda_jac=10.0, max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl} Pure Unsup: TransMorphDiff-Small", tier="light", priority=3,
        ))
    for k in range(5):
        fl, ftr, fva, fte, fcyc, _ = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_lapirn_unsup", stage="stageC", split=fl, supervision="unsupervised",
            runner="deep_baseline", model_family="LapIRN-2D", backbone="basic", model_key="LapIRN2D",
            train_manifest=ftr, val_manifest=fva, test_manifest=fte, cycles_manifest=fcyc,
            sim_loss="ssim_lncc", reg_type="bending", lambda_dice=0.0, lambda_reg=1.0, lambda_ic=0.1, lambda_jac=10.0,
            max_fig=2, keep_checkpoint=False, run_clinical=True,
            notes=f"Table 4 5-Fold CV {fl} Pure Unsup: LapIRN-2D", tier="light", priority=3,
        ))
    for k in range(5):
        fl, ftr, fva, fte, fcyc, ftri = _fpaths(k)
        specs.append(ExperimentSpec(
            exp_id=f"t4_f{k}_proposed_v3_unsup", stage="stageC", split=fl, supervision="unsupervised",
            runner="proposed", model_family="SpeckleCycleDiff (Ours)", backbone="proposed", model_key="SpeckleCycleDiff",
            train_manifest=ftr, val_manifest=fva, test_manifest=fte, cycles_manifest=fcyc, triplet_manifest=ftri,
            epochs=20, batch_size=16, lr=2e-4, lambda_dice=0.0, train_sim_roi="sector",
            max_fig=2, keep_checkpoint=False, run_clinical=True, extra_args=_v3_base_extra(),
            notes=f"Table 4 5-Fold CV {fl} Pure Unsup: SpeckleCycleDiff v3 (Ours)", tier="heavy", priority=3,
        ))

    assert len(specs) == 51, f"Expected 51 specs, got {len(specs)}"
    return specs


# =============================================================================
# Integrity Verification & Master CSV Schema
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


def verify_eval_outputs(out_dir: Path, require_figs: bool = True, min_figs: int = 2) -> Dict[str, Any]:
    for fname in REQUIRED_EVAL_FILES:
        fpath = out_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise ValueError(f"Integrity check FAILED: missing/empty {fpath}")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    num_cases = int(summary.get("num_cases", 0))
    if num_cases <= 0:
        raise ValueError(f"Integrity check FAILED: num_cases={num_cases}")
    overall = summary.get("overall", {})
    for k in REQUIRED_FINITE_KEYS:
        entry = overall.get(k)
        if not isinstance(entry, dict) or "mean" not in entry:
            raise ValueError(f"Integrity check FAILED: missing overall['{k}']")
        val = float(entry["mean"])
        if math.isnan(val) or math.isinf(val) or int(entry.get("count", 0)) <= 0:
            raise ValueError(f"Integrity check FAILED: overall['{k}'] invalid ({entry})")
    with open(out_dir / "case_metrics.csv", "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if len(rows) - 1 != num_cases:
        raise ValueError(f"Integrity check FAILED: case_metrics rows {len(rows) - 1} != {num_cases}")
    if require_figs:
        fig_dir = out_dir / "figures"
        pngs = [p for p in fig_dir.glob("*.png") if p.stat().st_size > 1024] if fig_dir.exists() else []
        if len(pngs) < min_figs:
            raise ValueError(f"Integrity check FAILED: expected >= {min_figs} PNGs in {fig_dir}, found {len(pngs)}")
    return summary


def is_exp_complete_on_drive(spec: ExperimentSpec) -> bool:
    d = RESULTS_DRIVE / spec.exp_id
    if not (d / "DONE.ok").exists():
        return False
    sp = d / "summary.json"
    if not sp.exists() or sp.stat().st_size == 0:
        return False
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if not data.get("overall"):
            return False
        if spec.run_clinical and not (d / "clinical_metrics.json").exists():
            return False
        if spec.run_stress and not (d / "stress_test.json").exists():
            return False
        if spec.run_camus:
            if not (d / "camus_4ch" / "camus_4c_summary.json").exists():
                return False
            if not (d / "camus_2ch" / "camus_4c_summary.json").exists():
                return False
        if spec.keep_checkpoint:
            ckpt_p = d / "checkpoints" / spec.ckpt_select
            if not ckpt_p.exists() or ckpt_p.stat().st_size < 1_000_000:
                return False
        return True
    except Exception:
        return False


# =============================================================================
# Subprocess & Runner Execution (Single Worker)
# =============================================================================
def run_subprocess(cmd: List[str], env: Dict[str, str], log_file: Optional[Path] = None, echo: bool = True) -> float:
    t0 = time.time()
    header = f"\n>>> CMD: {' '.join(cmd)}\n"
    if echo:
        sys.stdout.write(header)
        sys.stdout.flush()
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_file, "w", encoding="utf-8") if log_file is not None else None
    try:
        if lf is not None:
            lf.write(header)
        proc = subprocess.Popen(
            cmd, cwd=str(REPO_ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            if echo:
                sys.stdout.write(line)
            if lf is not None:
                lf.write(line)
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"Command failed (exit={ret}): {' '.join(cmd)}")
    finally:
        if lf is not None:
            lf.close()
    return time.time() - t0


def copy_train_logs(tmp_exp_dir: Path, reg_exp_dir: Path) -> None:
    dst = reg_exp_dir / "train_logs"
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "metrics.csv", "metrics_pair_type.csv", "logfile.log"):
        src = tmp_exp_dir / fname
        if src.exists():
            shutil.copy2(src, dst / fname)


def profile_adapter_latency(adapter: Any, device: Any, img_size=(256, 256), n_warmup=10, n_iters=50) -> Tuple[float, float, float]:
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


def profile_tm2d_model(backbone: str, model_key: str, flow_smooth_sigma: float) -> Tuple[float, float, float]:
    if backbone == "identity":
        return 0.0, 0.0, 0.0
    import torch
    from tm2d.registry import build_registration_system

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = build_registration_system(
        backbone=backbone, model_key=model_key, img_size=(256, 256),
        device=device, flow_smooth_sigma=flow_smooth_sigma,
    )
    res = profile_adapter_latency(adapter, device)
    del adapter
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def build_tm2d_train_cmd(spec: ExperimentSpec, tmp_root: Path) -> List[str]:
    cmd = [
        sys.executable, str(REPO_ROOT / "train_TransMorph.py"),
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
        sys.executable, "-m", "tm2d.proposed.trainer",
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


def run_deep_baseline_train_eval(
    spec: ExperimentSpec, tmp_exp_dir: Path, reg_exp_dir: Path, effective_ckpt: str
) -> Tuple[Dict[str, Any], float, float, float, float, float]:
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

    if spec.lambda_dice <= 0.0 and spec.train_sim_roi not in ("sector", "none"):
        raise ValueError(f"Track A GT-mask violation: lambda_dice={spec.lambda_dice}, roi={spec.train_sim_roi}")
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

        adapter = build_baseline_system(spec.model_key, img_size=(256, 256), device=device)
        n_params = sum(p.numel() for p in adapter.model.parameters())
        print(f"Model={spec.model_key} (backbone={adapter.backbone}) | Params={n_params:,}")

        cfg_dict = asdict(spec)
        cfg_dict["num_classes"] = num_classes
        cfg_dict["img_size"] = [256, 256]
        write_json(str(tmp_exp_dir / "config.json"), cfg_dict)

        sampler = None
        if spec.balance_pair_types:
            sampler, counts = build_balanced_pair_sampler(train_set)
            print(f"Pair-type balanced sampling: {counts}")

        train_loader = DataLoader(
            train_set, batch_size=spec.batch_size, shuffle=(sampler is None), sampler=sampler,
            num_workers=0, pin_memory=(device.type == "cuda"), drop_last=(len(train_set) >= spec.batch_size),
        )
        val_loader = DataLoader(
            val_set, batch_size=1, shuffle=False, num_workers=0,
            pin_memory=(device.type == "cuda"), drop_last=False,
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
            tr_stats = train_baseline_one_epoch(
                adapter, train_loader, optimizer, scaler,
                criterion_img, criterion_reg, criterion_ic, criterion_jac,
                step_cfg, device, epoch, spec.epochs, spec.lr,
            )
            ep_sec = time.time() - t_ep
            print(
                f"[Epoch {epoch:04d}/{spec.epochs:04d}] ({ep_sec:.1f}s) "
                f"loss={tr_stats['loss']:.5f} sim={tr_stats['sim_loss']:.5f} reg={tr_stats['reg_loss']:.5f} "
                f"|u|={tr_stats['disp_abs_mean_px']:.3f}px lr={tr_stats['lr']:.2e}"
            )
            val_overall, val_by_pt = None, {}
            do_val = (epoch % spec.val_interval == 0) or (epoch == spec.epochs)
            if do_val:
                ev = evaluate_loader(
                    adapter, val_loader, num_classes=num_classes, device=device,
                    save_fig_dir=None, epoch=epoch, print_examples=0,
                )
                val_overall, val_by_pt = ev["overall"], ev["by_pair_type"]
                print(
                    f"  [Val @ Ep {epoch:04d}] Dice {val_overall['dice_before']:.4f}->{val_overall['dice_after']:.4f} "
                    f"| HD95 {val_overall['hd95_mm_after']:.2f}mm | FoldH {val_overall['fold_ratio_heart']*100:.3f}%"
                )
                if spec.lambda_dice > 0.0 and not np.isnan(val_overall["dice_after"]) and val_overall["dice_after"] > best_dice:
                    best_dice = val_overall["dice_after"]
                    save_best_checkpoint(
                        {"epoch": epoch, "state_dict": adapter.model.state_dict(), "img_size": [256, 256],
                         "model_key": spec.model_key, "best_dice_after": best_dice, "args": cfg_dict},
                        str(ckpt_dir), "best_dice.pth.tar",
                    )
                if not np.isnan(val_overall["ssim_after"]) and val_overall["ssim_after"] > best_ssim:
                    best_ssim = val_overall["ssim_after"]
            if epoch == spec.epochs:
                save_history_checkpoint(
                    {"epoch": epoch, "state_dict": adapter.model.state_dict(), "img_size": [256, 256],
                     "model_key": spec.model_key, "best_dice_after": best_dice, "best_ssim_after": best_ssim, "args": cfg_dict},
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
        out_dir=str(reg_exp_dir), eval_res=eval_res,
        meta={
            "mode": f"baseline/{spec.model_key}", "checkpoint": str(ckpt_path),
            "test_dir": spec.test_manifest, "num_cases": len(test_set),
            "num_classes": num_classes, "seg_warp": "bilinear_onehot",
        },
    )
    eval_sec = time.time() - t_ev0
    summary = verify_eval_outputs(reg_exp_dir, require_figs=True, min_figs=spec.max_fig)
    params_m, lat_mean, lat_std = profile_adapter_latency(adapter, device)
    del adapter, optimizer, train_set, val_set, test_set
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, train_sec, eval_sec, params_m, lat_mean, lat_std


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
    spec: ExperimentSpec, tmp_exp_dir: Path, reg_exp_dir: Path, effective_ckpt: str, env: Dict[str, str]
) -> Dict[str, Any]:
    aux: Dict[str, Any] = {}
    cli_script = str(BENCH_ROOT / "clinical_eval.py")
    model_flags = _clinical_model_flags(spec, tmp_exp_dir, effective_ckpt)

    if spec.run_clinical:
        cmd = [
            sys.executable, cli_script, "--mode", "clinical",
            *model_flags,
            "--cycles_manifest", spec.cycles_manifest,
            "--out_dir", str(reg_exp_dir),
        ]
        run_subprocess(cmd, env=env, log_file=reg_exp_dir / "clinical_stdout.log")
        cpath = reg_exp_dir / "clinical_metrics.json"
        if not cpath.exists() or cpath.stat().st_size == 0:
            raise ValueError(f"Expected clinical_metrics.json missing: {cpath}")
        aux["clinical"] = json.loads(cpath.read_text(encoding="utf-8"))

    if spec.run_stress:
        cmd = [
            sys.executable, cli_script, "--mode", "stress",
            *model_flags,
            "--test_manifest", spec.test_manifest,
            "--out_dir", str(reg_exp_dir),
        ]
        run_subprocess(cmd, env=env, log_file=reg_exp_dir / "stress_stdout.log")
        spath = reg_exp_dir / "stress_test.json"
        if not spath.exists() or spath.stat().st_size == 0:
            raise ValueError(f"Expected stress_test.json missing: {spath}")
        aux["stress"] = json.loads(spath.read_text(encoding="utf-8"))

    if spec.run_camus:
        for tag, manifest_name in [
            ("camus_4ch", "camus_4ch_disjoint_ed_es.jsonl"),
            ("camus_2ch", "camus_2ch_ed_es.jsonl"),
        ]:
            mpath = CAMUS_DATA_DIR / manifest_name
            if not mpath.exists():
                raise FileNotFoundError(f"Missing CAMUS manifest: {mpath}")
            out_sub = reg_exp_dir / tag
            cmd = [
                sys.executable, cli_script, "--mode", "camus_4c",
                *model_flags,
                "--test_manifest", str(mpath),
                "--out_dir", str(out_sub),
            ]
            run_subprocess(cmd, env=env, log_file=out_sub / "camus_stdout.log")
            jpath = out_sub / "camus_4c_summary.json"
            if not jpath.exists() or jpath.stat().st_size == 0:
                raise ValueError(f"Expected camus_4c_summary.json missing: {jpath}")
            aux[tag] = json.loads(jpath.read_text(encoding="utf-8"))

    return aux


def prune_or_archive_checkpoints(
    tmp_exp_dir: Path, reg_exp_dir: Path, keep_checkpoint: bool, ckpt_select: str
) -> Dict[str, Any]:
    import torch

    ckpt_dir = tmp_exp_dir / "checkpoints"
    removed_files: List[str] = []
    removed_bytes = 0
    kept_path: Optional[str] = None

    if keep_checkpoint:
        src = ckpt_dir / ckpt_select
        if not src.exists():
            raise FileNotFoundError(f"Required kept checkpoint missing: {src}")
        dst_dir = reg_exp_dir / "checkpoints"
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / ckpt_select
        shutil.copy2(src, dst)
        # Verify archived checkpoint is genuinely loadable!
        loaded = torch.load(str(dst), map_location="cpu", weights_only=False)
        if "state_dict" not in loaded or len(loaded["state_dict"]) == 0:
            raise RuntimeError(f"Archived checkpoint invalid (no state_dict): {dst}")
        del loaded
        kept_path = str(dst)
        print(f"[CheckpointKeep VERIFIED] Archived & load-tested -> {dst} ({dst.stat().st_size / (1024**2):.2f} MB)")

    if tmp_exp_dir.exists():
        for p in tmp_exp_dir.rglob("*.pth*"):
            sz = p.stat().st_size
            p.unlink()
            removed_files.append(p.name)
            removed_bytes += sz
        shutil.rmtree(tmp_exp_dir, ignore_errors=True)

    stray = list(tmp_exp_dir.rglob("*.pth*")) if tmp_exp_dir.exists() else []
    if stray:
        raise RuntimeError(f"Checkpoint pruning incomplete! Remaining: {stray}")

    freed_mb = round(removed_bytes / (1024 ** 2), 2)
    print(f"[PruneDone] Deleted {len(removed_files)} temp checkpoint(s) ({freed_mb:.1f} MB freed) | kept={kept_path}")
    return {
        "ckpt_pruned": (not keep_checkpoint),
        "deleted_count": len(removed_files),
        "freed_mb": freed_mb,
        "kept_checkpoint": kept_path,
    }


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
    free_content_gb: float,
    free_drive_gb: float,
    timestamp: str,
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
        "train_sec": round(train_sec, 1),
        "eval_sec": round(eval_sec, 1),
        "ckpt_pruned": ckpt_pruned,
        "free_f_gb": free_content_gb,
        "free_c_gb": free_drive_gb,
        "timestamp": timestamp,
        "notes": spec.notes,
    }


def run_worker_single(spec: ExperimentSpec, isolated_latency: bool = False) -> None:
    """Execute one experiment completely into LOCAL_REG_ROOT/<exp_id> (no Drive writes)."""
    env = build_colab_env()
    _, _, host_tag = detect_gpu_info()

    if spec.runner in ("identity", "classical_baseline"):
        effective_ckpt = spec.runner
        ckpt_sel_label = spec.runner
    elif spec.supervision == "unsupervised" or spec.lambda_dice <= 0.0:
        effective_ckpt = f"ep{spec.epochs:04d}.pth.tar"
        ckpt_sel_label = "last_epoch"
        if spec.train_sim_roi not in ("sector", "none"):
            raise ValueError(f"Track A purity violation in {spec.exp_id}: train_sim_roi={spec.train_sim_roi}")
    else:
        effective_ckpt = spec.ckpt_select
        ckpt_sel_label = "best_dice"

    reg_exp_dir = LOCAL_REG_ROOT / spec.exp_id
    tmp_exp_dir = LOCAL_TMP_CKPT / spec.exp_id
    if reg_exp_dir.exists():
        shutil.rmtree(reg_exp_dir, ignore_errors=True)
    if tmp_exp_dir.exists():
        shutil.rmtree(tmp_exp_dir, ignore_errors=True)
    reg_exp_dir.mkdir(parents=True, exist_ok=True)
    LOCAL_TMP_CKPT.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print(f"[WORKER START] {spec.exp_id} | stage={spec.stage} | runner={spec.runner} | tier={spec.tier}")
    print(f"               ckpt={effective_ckpt} ({ckpt_sel_label}) | dice={spec.lambda_dice} | roi={spec.train_sim_roi} | keep={spec.keep_checkpoint}")
    print("=" * 84)

    train_sec, eval_sec = 0.0, 0.0
    params_m, infer_ms_pair, infer_ms_std = 0.0, 0.0, 0.0
    final_ep_summary: Optional[Dict[str, Any]] = None
    aux_evals: Dict[str, Any] = {}
    prune_info: Dict[str, Any] = {"ckpt_pruned": False, "deleted_count": 0, "freed_mb": 0.0, "kept_checkpoint": None}

    if spec.runner == "deep_baseline":
        summary, train_sec, eval_sec, params_m, infer_ms_pair, infer_ms_std = run_deep_baseline_train_eval(
            spec, tmp_exp_dir, reg_exp_dir, effective_ckpt
        )
        if effective_ckpt == f"ep{spec.epochs:04d}.pth.tar":
            final_ep_summary = summary
        aux_evals = run_auxiliary_evals(spec, tmp_exp_dir, reg_exp_dir, effective_ckpt, env)
        prune_info = prune_or_archive_checkpoints(tmp_exp_dir, reg_exp_dir, spec.keep_checkpoint, effective_ckpt)

    elif spec.runner == "tm2d_cli":
        train_cmd = build_tm2d_train_cmd(spec, LOCAL_TMP_CKPT)
        train_sec = run_subprocess(train_cmd, env=env, log_file=reg_exp_dir / "train_stdout.log")
        copy_train_logs(tmp_exp_dir, reg_exp_dir)
        eval_cmd = [
            sys.executable, str(REPO_ROOT / "infer_TransMorph.py"),
            "--test_dir", spec.test_manifest,
            "--exp_dir", str(tmp_exp_dir),
            "--ckpt_name", effective_ckpt,
            "--out_dir", str(reg_exp_dir),
            "--save_fig", "--max_fig", str(spec.max_fig),
        ]
        eval_sec = run_subprocess(eval_cmd, env=env, log_file=reg_exp_dir / "eval_stdout.log")
        summary = verify_eval_outputs(reg_exp_dir, require_figs=True, min_figs=spec.max_fig)
        if effective_ckpt == f"ep{spec.epochs:04d}.pth.tar":
            final_ep_summary = summary
        params_m, infer_ms_pair, infer_ms_std = profile_tm2d_model(spec.backbone, spec.model_key, spec.flow_smooth_sigma)
        aux_evals = run_auxiliary_evals(spec, tmp_exp_dir, reg_exp_dir, effective_ckpt, env)
        prune_info = prune_or_archive_checkpoints(tmp_exp_dir, reg_exp_dir, spec.keep_checkpoint, effective_ckpt)

    elif spec.runner == "proposed":
        train_cmd = build_proposed_train_cmd(spec, LOCAL_TMP_CKPT)
        train_sec = run_subprocess(train_cmd, env=env, log_file=reg_exp_dir / "train_stdout.log")
        copy_train_logs(tmp_exp_dir, reg_exp_dir)
        eval_cmd = [
            sys.executable, "-m", "tm2d.proposed.trainer",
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
        summary = verify_eval_outputs(reg_exp_dir, require_figs=True, min_figs=spec.max_fig)
        if effective_ckpt == f"ep{spec.epochs:04d}.pth.tar":
            final_ep_summary = summary
        params_m = float(summary.get("params_m", 0.0))
        infer_ms_pair = float(summary.get("latency_ms_mean", 0.0))
        infer_ms_std = float(summary.get("latency_ms_std", 0.0))
        aux_evals = run_auxiliary_evals(spec, tmp_exp_dir, reg_exp_dir, effective_ckpt, env)
        prune_info = prune_or_archive_checkpoints(tmp_exp_dir, reg_exp_dir, spec.keep_checkpoint, effective_ckpt)

    else:
        raise ValueError(f"Unsupported worker runner: {spec.runner}")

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
        "ckpt_selection": ckpt_sel_label,
        "ckpt_used": effective_ckpt,
        "params_m": params_m,
        "latency_ms_mean": infer_ms_pair,
        "latency_ms_std": infer_ms_std,
        "train_time_sec": round(train_sec, 2),
        "checkpoint_pruned": bool(prune_info["ckpt_pruned"]),
        "execution_host": host_tag,
    })
    (reg_exp_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    content_gb, drive_gb = get_linux_free_gb()
    completed_at = dt.datetime.now().isoformat(timespec="seconds")
    meta = {
        "spec": asdict(spec),
        "effective_ckpt": effective_ckpt,
        "ckpt_selection": ckpt_sel_label,
        "params_m": params_m,
        "infer_ms_pair": infer_ms_pair,
        "infer_ms_std": infer_ms_std,
        "latency_profiled_isolated": isolated_latency,
        "train_sec": round(train_sec, 2),
        "eval_sec": round(eval_sec, 2),
        "disk_after_gb": {"content": content_gb, "drive": drive_gb},
        "prune": prune_info,
        "aux_completed": list(aux_evals.keys()),
        "completed_at": completed_at,
        "execution_host": host_tag,
    }
    (reg_exp_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    row = extract_master_row(
        spec=spec, summary=summary, final_ep_summary=final_ep_summary,
        aux_evals=aux_evals, effective_ckpt=effective_ckpt,
        params_m=params_m, infer_ms_pair=infer_ms_pair,
        train_sec=train_sec, eval_sec=eval_sec,
        ckpt_pruned=bool(prune_info["ckpt_pruned"]),
        free_content_gb=content_gb, free_drive_gb=drive_gb,
        timestamp=completed_at,
    )
    (reg_exp_dir / "_master_row.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    (reg_exp_dir / "DONE.ok").write_text(f"VERIFIED {completed_at}\n", encoding="utf-8")
    print(f"[WORKER DONE] {spec.exp_id} | Dice={row['dice_after']:.4f} | ED->ES={row['dice_ed_to_es']:.4f} | FoldH={row['fold_pct_heart']:.4f}% | train={row['train_sec']}s")


# =============================================================================
# Coordinator: Serialized Drive Sync, Local Mirror, CSV Upsert & Zip Rebuild
# =============================================================================
def seed_local_mirror_from_drive() -> int:
    """Seed LOCAL_MIRROR_ROOT with already-completed folders from Drive ONCE for super-fast zip rebuilds."""
    LOCAL_MIRROR_ROOT.mkdir(parents=True, exist_ok=True)
    n_copied = 0
    if not RESULTS_DRIVE.exists():
        return 0
    for d in sorted(RESULTS_DRIVE.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        if d.name == "table4_5fold_stats" or (d / "summary.json").exists():
            dst = LOCAL_MIRROR_ROOT / d.name
            if not (dst / "DONE.ok").exists() and not (d.name == "table4_5fold_stats" and dst.exists()):
                if dst.exists():
                    shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(d, dst)
                n_copied += 1
    if MASTER_CSV_DRIVE.exists():
        shutil.copy2(MASTER_CSV_DRIVE, LOCAL_MIRROR_ROOT / "master_results_colab.csv")
    return n_copied


def upsert_master_csv(row: Dict[str, Any], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    found = False
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("exp_id") == row["exp_id"]:
                    rows.append({k: row.get(k, "") for k in MASTER_CSV_FIELDS})
                    found = True
                else:
                    rows.append({k: r.get(k, "") for k in MASTER_CSV_FIELDS})
    if not found:
        rows.append({k: row.get(k, "") for k in MASTER_CSV_FIELDS})
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MASTER_CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp_csv, csv_path)


def sync_exp_to_drive_and_mirror(spec: ExperimentSpec, local_exp_dir: Path) -> Tuple[Dict[str, Any], int, float]:
    """Serialized under flock: copy local_exp_dir -> Drive (summary.json & DONE.ok LAST), update CSV & zip."""
    SYNC_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SYNC_LOCK_PATH, "w") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        try:
            row_path = local_exp_dir / "_master_row.json"
            row = json.loads(row_path.read_text(encoding="utf-8"))
            row_path.unlink(missing_ok=True)  # Keep Drive clean of internal scratch file

            drive_exp_dir = RESULTS_DRIVE / spec.exp_id
            drive_exp_dir.mkdir(parents=True, exist_ok=True)
            deferred = {"summary.json", "DONE.ok"}
            all_files = sorted(p for p in local_exp_dir.rglob("*") if p.is_file())

            # Pass 1: copy all non-deferred files; guard against any unauthorized .pth*
            for src in all_files:
                rel = src.relative_to(local_exp_dir)
                full_rel = f"{spec.exp_id}/{rel.as_posix()}"
                if ".pth" in src.name.lower() and full_rel != ALLOWED_KEPT_CKPT_REL:
                    raise RuntimeError(f"Refusing to sync unauthorized checkpoint to Drive: {full_rel}")
                if len(rel.parts) == 1 and rel.name in deferred:
                    continue
                dst = drive_exp_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

            # Pass 2: write summary.json and DONE.ok STRICTLY LAST
            for name in ("summary.json", "DONE.ok"):
                src = local_exp_dir / name
                if src.exists():
                    shutil.copy2(src, drive_exp_dir / name)

            # Update local SSD mirror for ultra-fast zip building
            mirror_exp_dir = LOCAL_MIRROR_ROOT / spec.exp_id
            if mirror_exp_dir.exists():
                shutil.rmtree(mirror_exp_dir, ignore_errors=True)
            shutil.copytree(local_exp_dir, mirror_exp_dir)

            # Upsert master_results_colab.csv (local mirror + Drive)
            upsert_master_csv(row, LOCAL_MIRROR_ROOT / "master_results_colab.csv")
            upsert_master_csv(row, MASTER_CSV_DRIVE)

            # Rebuild colab_all_remaining_results.zip from local SSD mirror and atomically copy to Drive
            n_done, zip_mb = rebuild_all_results_zip_locked()

            # Remove transient local_exp_dir (mirror still holds clean copy)
            shutil.rmtree(local_exp_dir, ignore_errors=True)
            return row, n_done, zip_mb
        finally:
            fcntl.flock(lockf, fcntl.LOCK_UN)


def rebuild_all_results_zip_locked() -> Tuple[int, float]:
    """Rebuild colab_all_remaining_results.zip from LOCAL_MIRROR_ROOT and atomically update Drive."""
    local_tmp_zip = WORK_ROOT / "_colab_all_remaining_results.tmp.zip"
    if local_tmp_zip.exists():
        local_tmp_zip.unlink()

    # Sync table4_5fold_stats into mirror if present on Drive
    drive_stats = RESULTS_DRIVE / "table4_5fold_stats"
    mirror_stats = LOCAL_MIRROR_ROOT / "table4_5fold_stats"
    if drive_stats.exists():
        if mirror_stats.exists():
            shutil.rmtree(mirror_stats, ignore_errors=True)
        shutil.copytree(drive_stats, mirror_stats)

    completed_dirs = sorted(
        d for d in LOCAL_MIRROR_ROOT.iterdir()
        if d.is_dir() and not d.name.startswith(".") and (d / "summary.json").exists()
    )
    n_files = 0
    kept_pths: List[str] = []
    with zipfile.ZipFile(local_tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
        for d in completed_dirs:
            for p in sorted(d.rglob("*")):
                if not p.is_file():
                    continue
                arc = f"{d.name}/{p.relative_to(d).as_posix()}"
                if ".pth" in p.name.lower():
                    if arc != ALLOWED_KEPT_CKPT_REL:
                        continue
                    kept_pths.append(arc)
                zf.write(p, arcname=arc)
                n_files += 1
        mcsv = LOCAL_MIRROR_ROOT / "master_results_colab.csv"
        if mcsv.exists():
            zf.write(mcsv, arcname="master_results_colab.csv")
            n_files += 1
        if mirror_stats.exists():
            for p in sorted(mirror_stats.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=f"table4_5fold_stats/{p.relative_to(mirror_stats).as_posix()}")
                    n_files += 1

    drive_tmp_zip = RESULTS_DRIVE / ".colab_all_remaining_results.zip.tmp"
    shutil.copy2(local_tmp_zip, drive_tmp_zip)
    try:
        os.replace(drive_tmp_zip, ALL_ZIP_DRIVE)
    except OSError:
        shutil.copy2(local_tmp_zip, ALL_ZIP_DRIVE)
        if drive_tmp_zip.exists():
            drive_tmp_zip.unlink()
    local_tmp_zip.unlink(missing_ok=True)
    sz_mb = ALL_ZIP_DRIVE.stat().st_size / (1024 ** 2)
    print(f"[DriveZip] Updated {ALL_ZIP_DRIVE.name} | exps={len(completed_dirs)} | files={n_files} | kept_pths={kept_pths} | {sz_mb:.2f} MB")
    return len(completed_dirs), sz_mb


def _log_has_oom(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    try:
        txt = log_path.read_text(encoding="utf-8", errors="ignore").lower()
        return ("out of memory" in txt) or ("cuda out of memory" in txt) or ("cublas_status_alloc_failed" in txt)
    except Exception:
        return False


def run_coordinator(
    selected_specs: List[ExperimentSpec],
    light_workers: int,
    heavy_workers: int,
    isolated_exps: Optional[set] = None,
) -> None:
    isolated_exps = isolated_exps or set()
    RESULTS_DRIVE.mkdir(parents=True, exist_ok=True)
    LOCAL_REG_ROOT.mkdir(parents=True, exist_ok=True)
    LOCAL_TMP_CKPT.mkdir(parents=True, exist_ok=True)
    WORKER_LOG_DIR.mkdir(parents=True, exist_ok=True)

    gpu_name, vram_gb, host_tag = detect_gpu_info()
    print(f"=== Coordinator Start | GPU={gpu_name} ({vram_gb:.2f} GB, {host_tag}) | light_workers={light_workers} | heavy_workers={heavy_workers} ===")

    t_seed = time.time()
    n_seeded = seed_local_mirror_from_drive()
    print(f"[Mirror] Seeded {n_seeded} completed folder(s) from Drive into {LOCAL_MIRROR_ROOT} in {time.time() - t_seed:.1f}s")

    pending: List[ExperimentSpec] = []
    done_count = 0
    for sp in selected_specs:
        if is_exp_complete_on_drive(sp):
            done_count += 1
        else:
            pending.append(sp)
    print(f"[Queue] Total selected={len(selected_specs)} | Already DONE on Drive={done_count} | Pending={len(pending)}")
    if not pending:
        print("[Queue] Nothing pending!")
        return

    # Group pending into waves by (priority, tier) preserving Stage A -> Stage B -> Stage C order
    # Exception: isolated_exps always run with max_conc = 1
    env = build_colab_env()
    cur_light_conc = max(1, light_workers)
    cur_heavy_conc = max(1, heavy_workers)

    # Track retries per exp_id
    retries: Dict[str, int] = {}
    idx_q = 0
    # Active running workers: list of dicts {spec, proc, log_path, start_t, isolated}
    active: List[Dict[str, Any]] = []
    queue: List[ExperimentSpec] = list(pending)
    last_heartbeat = time.time()

    def est_vram_mb(sp: ExperimentSpec) -> int:
        if sp.exp_id == "t3_a10_trans_nodetach":
            return 14500
        if sp.tier == "heavy":
            return 10000
        return 4500

    def can_launch(next_spec: ExperimentSpec) -> bool:
        if not active:
            return True
        if next_spec.exp_id in isolated_exps:
            return False
        if any(a["isolated"] for a in active):
            return False
        # Do not mix heavy and light simultaneously if VRAM is tight (<30 GB)
        active_tiers = {a["spec"].tier for a in active}
        if vram_gb < 30.0 and active_tiers and (next_spec.tier not in active_tiers):
            return False
        n_heavy = sum(1 for a in active if a["spec"].tier == "heavy")
        n_light = sum(1 for a in active if a["spec"].tier != "heavy")
        if next_spec.tier == "heavy":
            if n_heavy >= cur_heavy_conc:
                return False
        else:
            if n_light >= cur_light_conc:
                return False
        if len(active) >= max(cur_light_conc, cur_heavy_conc):
            return False
        used_mb, tot_mb, _ = query_gpu_mem_mb()
        if tot_mb > 0:
            # A100 80GB explicit 70GB ceiling (71680 MiB); smaller GPUs scale proportionally
            vram_cap_mb = 71680 if tot_mb >= 75000 else int(tot_mb * 0.85)
            # Also enforce conservative predicted budget for recently launched workers (<35s old)
            now_t = time.time()
            warming_reserve_mb = sum(
                max(0, est_vram_mb(a["spec"]) - 2000)
                for a in active
                if (now_t - a["start_t"]) < 35.0
            )
            if used_mb + warming_reserve_mb + est_vram_mb(next_spec) > vram_cap_mb:
                return False
        return True

    def pop_next_launchable() -> Optional[ExperimentSpec]:
        if not queue:
            return None
        # Never skip past an isolated flagship run (keep Stage A -> B -> C strict around isolated runs)
        if queue[0].exp_id in isolated_exps:
            return queue.pop(0) if can_launch(queue[0]) else None
        for idx, cand in enumerate(queue):
            if cand.exp_id in isolated_exps:
                break
            if can_launch(cand):
                return queue.pop(idx)
        return None

    while queue or active:
        # Live 70GB VRAM ceiling guard for A100 80GB heavy packing
        if active and cur_heavy_conc > 4:
            u_chk, t_chk, _ = query_gpu_mem_mb()
            if t_chk >= 75000 and u_chk > 71680:
                cur_heavy_conc = 4
                print(f"[VRAM GUARD] Active VRAM {u_chk}/{t_chk}MB > 70GB -> auto-capping heavy concurrency to 4!")
                sys.stdout.flush()

        # Launch as many eligible workers as allowed
        while queue:
            sp = pop_next_launchable()
            if sp is None:
                break
            is_iso = sp.exp_id in isolated_exps
            log_path = WORKER_LOG_DIR / f"{sp.exp_id}.log"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", sp.exp_id]
            if is_iso:
                cmd.append("--isolated_latency")
            lf = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
            active.append({
                "spec": sp, "proc": proc, "log_file": lf, "log_path": log_path,
                "start_t": time.time(), "isolated": is_iso,
            })
            u_mb, t_mb, util = query_gpu_mem_mb()
            print(
                f"[LAUNCH] {sp.exp_id} (tier={sp.tier}, iso={is_iso}, pid={proc.pid}) | "
                f"active={len(active)} | queue_rem={len(queue)} | GPU={u_mb}/{t_mb}MB ({util}%)"
            )
            sys.stdout.flush()
            # Give newly launched worker time to load RAM cache & allocate initial training VRAM before next launch
            if queue and not is_iso:
                time.sleep(25 if sp.tier == "heavy" else 15)

        # Poll active workers
        still_active: List[Dict[str, Any]] = []
        for a in active:
            ret = a["proc"].poll()
            if ret is None:
                still_active.append(a)
                continue
            a["log_file"].close()
            sp: ExperimentSpec = a["spec"]
            elapsed = time.time() - a["start_t"]
            if ret == 0:
                local_exp_dir = LOCAL_REG_ROOT / sp.exp_id
                row, n_done, zip_mb = sync_exp_to_drive_and_mirror(sp, local_exp_dir)
                print(
                    f"[SYNCED {n_done:02d}/51] {sp.exp_id} ({elapsed/60:.1f}m) | "
                    f"Dice={row['dice_after']:.4f} (ED->ES={row['dice_ed_to_es']:.4f}) | "
                    f"HD95={row['hd95_mm_after']:.2f}mm | FoldH={row['fold_pct_heart']:.4f}% | "
                    f"ESProp={row['es_prop_dice']} EFMAE={row['ef_mae_mask']} | "
                    f"C4={row['camus4c_lv_myo']}/{row['camus4c_la']} C2={row['camus2c_lv_myo']}/{row['camus2c_la']} | "
                    f"zip={zip_mb:.1f}MB"
                )
                sys.stdout.flush()
            else:
                oom = _log_has_oom(a["log_path"])
                n_try = retries.get(sp.exp_id, 0) + 1
                retries[sp.exp_id] = n_try
                # Clean partial local artifacts
                shutil.rmtree(LOCAL_TMP_CKPT / sp.exp_id, ignore_errors=True)
                shutil.rmtree(LOCAL_REG_ROOT / sp.exp_id, ignore_errors=True)
                print(f"[WORKER FAIL] {sp.exp_id} exit={ret} (oom={oom}, try={n_try}) | log={a['log_path']}")
                # Tail last 20 lines of log for immediate visibility
                try:
                    tail = a["log_path"].read_text(encoding="utf-8", errors="ignore").splitlines()[-20:]
                    print("  --- tail ---\n  " + "\n  ".join(tail))
                except Exception:
                    pass
                if oom and n_try <= 3:
                    if sp.tier == "heavy" and cur_heavy_conc > 1:
                        cur_heavy_conc = 4 if cur_heavy_conc > 4 else (cur_heavy_conc - 1)
                        print(f"[OOM GUARD] Auto-dropping heavy concurrency -> {cur_heavy_conc} and retrying {sp.exp_id}!")
                    elif sp.tier == "light" and cur_light_conc > 1:
                        cur_light_conc = max(1, cur_light_conc - (2 if cur_light_conc > 4 else 1))
                        print(f"[OOM GUARD] Auto-dropping light concurrency -> {cur_light_conc} and retrying {sp.exp_id}!")
                    queue.insert(0, sp)
                elif n_try <= 1:
                    print(f"[RETRY] Retrying {sp.exp_id} once...")
                    queue.insert(0, sp)
                else:
                    raise RuntimeError(f"Experiment {sp.exp_id} failed permanently after {n_try} attempts (see {a['log_path']})")

        active = still_active

        # Periodic status heartbeat every 180s
        if active and (time.time() - last_heartbeat) >= 180:
            u_mb, t_mb, util = query_gpu_mem_mb()
            names = [f"{a['spec'].exp_id}({(time.time()-a['start_t'])/60:.1f}m)" for a in active]
            print(f"[HEARTBEAT] Active: {', '.join(names)} | Queue: {len(queue)} | GPU: {u_mb}/{t_mb}MB ({util}%)")
            sys.stdout.flush()
            last_heartbeat = time.time()

        if active:
            time.sleep(5)

    print("=== Coordinator Wave Complete! ===")


def main():
    p = argparse.ArgumentParser("Colab Multi-Process Offload Orchestrator")
    p.add_argument("--worker", type=str, default=None, help="Run a single exp_id in worker mode")
    p.add_argument("--isolated_latency", action="store_true", help="Mark latency_profiled_isolated=True")
    p.add_argument("--coordinator", action="store_true", help="Run parent coordinator")
    p.add_argument("--stages", type=str, nargs="*", default=None, help="Filter stages: stageA, stageB, stageC")
    p.add_argument("--exps", type=str, nargs="*", default=None, help="Filter specific exp_ids")
    p.add_argument("--light_workers", type=int, default=7, help="Max concurrent light GPU workers")
    p.add_argument("--heavy_workers", type=int, default=6, help="Max concurrent heavy GPU workers")
    p.add_argument("--isolated_exps", type=str, nargs="*", default=["t2_w07_proposed_v3_weak"], help="Exp IDs to run alone for clean latency")
    p.add_argument("--rebuild_zip_only", action="store_true", help="Rebuild colab_all_remaining_results.zip only")
    p.add_argument("--status", action="store_true", help="Print completion status of all 51 runs")
    args = p.parse_args()

    all_specs = build_all_51_specs()
    by_id = {s.exp_id: s for s in all_specs}

    if args.status:
        done = [s for s in all_specs if is_exp_complete_on_drive(s)]
        pend = [s for s in all_specs if not is_exp_complete_on_drive(s)]
        print(f"Status: {len(done)}/51 DONE | {len(pend)}/51 PENDING")
        for st in ("stageA", "stageB", "stageC"):
            st_all = [s for s in all_specs if s.stage == st]
            st_done = [s for s in st_all if is_exp_complete_on_drive(s)]
            st_pend = [s.exp_id for s in st_all if not is_exp_complete_on_drive(s)]
            print(f"  {st}: {len(st_done)}/{len(st_all)} done | pending={st_pend}")
        return

    if args.rebuild_zip_only:
        seed_local_mirror_from_drive()
        with open(SYNC_LOCK_PATH, "w") as lockf:
            fcntl.flock(lockf, fcntl.LOCK_EX)
            try:
                rebuild_all_results_zip_locked()
            finally:
                fcntl.flock(lockf, fcntl.LOCK_UN)
        return

    if args.worker:
        if args.worker not in by_id:
            raise KeyError(f"Unknown exp_id: {args.worker}")
        run_worker_single(by_id[args.worker], isolated_latency=args.isolated_latency)
        return

    if args.coordinator:
        selected = list(all_specs)
        if args.exps:
            selected = [by_id[e] for e in args.exps]
        elif args.stages:
            st_set = set(args.stages)
            selected = [s for s in all_specs if s.stage in st_set]
        run_coordinator(
            selected_specs=selected,
            light_workers=args.light_workers,
            heavy_workers=args.heavy_workers,
            isolated_exps=set(args.isolated_exps or []),
        )
        return

    p.print_help()


if __name__ == "__main__":
    main()
