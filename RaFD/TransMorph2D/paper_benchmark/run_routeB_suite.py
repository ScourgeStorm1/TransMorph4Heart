"""
Route B Decisive Causal, Modern-Baseline, and Multi-Center External GPU Suite
=============================================================================
Resumable, strictly sequential single-GPU (RTX 3080 16 GB) orchestrator for
Stage B2 (#95) addressing all blind peer-review findings:

  - Block 1 (6 runs, ~2.4h): Direct Seg baseline (UNetSeg2D), strong matched
    TransMorph-Small, modern CVPR-2024 CorrMLP2D, plug-in StopGrad Triplet
    Distillation on BOTH LapIRN-2D and CorrMLP-2D, and canonical LapIRN-2D
    checkpoint archival (+ CardiacUDC & 4-dir Topo Audit).
  - Block 2 (4 runs, ~4.2h): Promoted PhaseCycleDiff v3.1 (seed=42 archived
    checkpoint + CardiacUDC + 4-dir Topo + isolated RTX 3080 latency),
    exact Lie-group inverse `vel_only` (`post_smooth_disp=False`), Raw-SSIM
    control (`sim_loss=ssim, despeckle_sim_sigma=0.0`), and No-Corr v3.1
    (`use_corr_volume=False` + real RTX 3080 speedup).
  - Block 3 (9 runs): Complete v3.1 causal controls (no-trans, matched extra-pairs
    video-frame budget control, Xiao-2026 EMA shadow teacher decay=0.99,
    no-detach stop-grad, no-SVF, sigma sweep 1.0 & 3.5, and 3-seed stability
    seeds 123 & 2025).

Hard Guarantees:
  1. Zero writes to C:\\ (all caches/temp forced onto F:\\).
  2. Never touches or overwrites any of the 80 existing exp_ids in master_results.csv.
  3. Resumable via per-experiment `DONE.ok` markers under `results_registry/<exp_id>/`.
  4. Strict Evaluate-Then-Prune: runs TED + Clinical + Stress + CAMUS 4CH/2CH +
     CardiacUDC (284 China multi-center videos) + 4-Dir Topology Audit BEFORE
     pruning checkpoints (`_tmp_ckpt` emptied after every run).

Usage:
  F:\\conda_envs\\312base\\python.exe -u paper_benchmark\\run_routeB_suite.py --block 1 --dry_run
  F:\\conda_envs\\312base\\python.exe -u paper_benchmark\\run_routeB_suite.py --block 1
  F:\\conda_envs\\312base\\python.exe -u paper_benchmark\\run_routeB_suite.py --block all
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Hard Disk Guard BEFORE any heavy imports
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

REPO_ROOT = Path(r"F:\Project\TransMorph\TransMorph4Heart\RaFD\TransMorph2D").resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paper_benchmark.run_suite import (
    BENCH_ROOT,
    CARDIACUDC_MANIFEST,
    ExperimentSpec,
    MASTER_CSV_PATH,
    PYTHON_EXE,
    REGISTRY_ROOT,
    TMP_CKPT_ROOT,
    _canonical_paths,
    assert_disk_safe,
    build_safe_env,
    execute_experiment,
    run_subprocess,
)

# =============================================================================
# Promoted PhaseCycleDiff v3.1 Base Extra Args (Canonical Pure Unsup)
# =============================================================================
V31_BASE_EXTRA: Dict[str, Any] = {
    "use_corr_volume": True,
    "use_multiscale_pyramid": True,
    "use_dual_band_gate": False,
    "fixed_smooth_sigma": 2.5,
    "post_smooth_disp": True,
    "use_diffeomorphic_svf": True,
    "sim_loss": "ssim_lncc_mind",
    "despeckle_sim_sigma": 1.0,
    "lambda_trans": 0.5,
    "w_trans_flow": 0.30,
    "triplet_freq": 1,
    "triplet_batch_size": 8,
    "detach_short": True,
}


def _v31_spec(
    exp_id: str,
    block_stage: str,
    model_family: str,
    notes: str,
    overrides: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    keep_checkpoint: bool = False,
    max_fig: int = 4,
    epochs: int = 20,
) -> ExperimentSpec:
    tr, va, te, cyc, tri = _canonical_paths()
    ex = dict(V31_BASE_EXTRA)
    if overrides:
        ex.update(overrides)
    use_tri = float(ex.get("lambda_trans", 0.0)) > 0.0
    return ExperimentSpec(
        exp_id=exp_id,
        stage=block_stage,
        split="canonical",
        supervision="unsupervised",
        runner="proposed",
        model_family=model_family,
        backbone="proposed",
        model_key="SpeckleCycleDiff",
        train_manifest=tr,
        val_manifest=va,
        test_manifest=te,
        cycles_manifest=cyc,
        triplet_manifest=(tri if use_tri else None),
        seed=seed,
        epochs=epochs,
        batch_size=16,
        lr=2e-4,
        lambda_dice=0.0,
        train_sim_roi="sector",
        aug=True,
        balance_pair_types=True,
        val_interval=2,
        max_fig=max_fig,
        keep_checkpoint=keep_checkpoint,
        run_clinical=True,
        run_stress=True,
        run_camus=True,
        run_cardiacudc=True,
        run_topo_audit=True,
        extra_args=ex,
        notes=notes,
    )


def build_block1_specs(epochs: int = 20) -> List[ExperimentSpec]:
    """Block 1: Fast Killer Baselines & Plug-in Triplet Proof (5 registration specs + UNetSeg2D run first)."""
    tr, va, te, cyc, tri = _canonical_paths()
    return [
        # #2: Strong matched TransMorph-Small (no extra Gaussian smoothing; exact strong baseline loss recipe)
        ExperimentSpec(
            exp_id="rb_b05_transmorph_strong",
            stage="routeB_b1",
            split="canonical",
            supervision="unsupervised",
            runner="tm2d_cli",
            model_family="TransMorph-Small (Strong)",
            backbone="basic",
            model_key="TransMorph-Small",
            train_manifest=tr,
            val_manifest=va,
            test_manifest=te,
            cycles_manifest=cyc,
            epochs=epochs,
            batch_size=16,
            lr=2e-4,
            seed=42,
            flow_smooth_sigma=0.0,
            sim_loss="ssim_lncc",
            reg_type="bending",
            lambda_dice=0.0,
            lambda_reg=1.0,
            lambda_ic=0.1,
            lambda_jac=10.0,
            train_sim_roi="sector",
            aug=True,
            balance_pair_types=True,
            max_fig=4,
            keep_checkpoint=True,
            run_clinical=True,
            run_stress=True,
            run_camus=True,
            run_cardiacudc=True,
            run_topo_audit=True,
            notes="Route B Block 1: TransMorph-Small strong matched baseline (ssim_lncc+bending1.0+ic0.1+jac10+aug+bal)",
        ),
        # #3: Modern CVPR-2024 CorrMLP2D (diffeomorphic SVF, strong matched baseline recipe)
        ExperimentSpec(
            exp_id="rb_b03_corrmlp_2d",
            stage="routeB_b1",
            split="canonical",
            supervision="unsupervised",
            runner="deep_baseline",
            model_family="CorrMLP-2D",
            backbone="basic",
            model_key="CorrMLP2D",
            train_manifest=tr,
            val_manifest=va,
            test_manifest=te,
            cycles_manifest=cyc,
            epochs=epochs,
            batch_size=16,
            lr=2e-4,
            seed=42,
            sim_loss="ssim_lncc",
            reg_type="bending",
            lambda_dice=0.0,
            lambda_reg=1.0,
            lambda_ic=0.1,
            lambda_jac=10.0,
            train_sim_roi="sector",
            aug=True,
            balance_pair_types=True,
            max_fig=4,
            keep_checkpoint=True,
            run_clinical=True,
            run_stress=True,
            run_camus=True,
            run_cardiacudc=True,
            run_topo_audit=True,
            extra_args={"model_kwargs": {"use_svf": True}},
            notes="Route B Block 1: CorrMLP-2D (Meng CVPR 2024, 4-scale SVF, ssim_lncc+bending1.0+ic0.1+jac10+aug+bal)",
        ),
        # #4: LapIRN-2D + Plug-in StopGrad Phase-Transitive Triplets
        ExperimentSpec(
            exp_id="rb_b01_lapirn_trans_sg",
            stage="routeB_b1",
            split="canonical",
            supervision="unsupervised",
            runner="deep_baseline",
            model_family="LapIRN-2D + TransSG",
            backbone="basic",
            model_key="LapIRN2D",
            train_manifest=tr,
            val_manifest=va,
            test_manifest=te,
            cycles_manifest=cyc,
            triplet_manifest=tri,
            epochs=epochs,
            batch_size=16,
            lr=2e-4,
            seed=42,
            sim_loss="ssim_lncc",
            reg_type="bending",
            lambda_dice=0.0,
            lambda_reg=1.0,
            lambda_ic=0.1,
            lambda_jac=10.0,
            train_sim_roi="sector",
            aug=True,
            balance_pair_types=True,
            max_fig=4,
            keep_checkpoint=True,
            run_clinical=True,
            run_stress=True,
            run_camus=True,
            run_cardiacudc=True,
            run_topo_audit=True,
            extra_args={
                "lambda_trans": 0.50,
                "detach_short": True,
                "triplet_batch_size": 8,
                "triplet_freq": 1,
            },
            notes="Route B Block 1: LapIRN-2D + plug-in StopGrad Phase-Transitive Triplets (lambda_trans=0.50)",
        ),
        # #5: CorrMLP-2D + Plug-in StopGrad Phase-Transitive Triplets
        ExperimentSpec(
            exp_id="rb_b04_corrmlp_trans_sg",
            stage="routeB_b1",
            split="canonical",
            supervision="unsupervised",
            runner="deep_baseline",
            model_family="CorrMLP-2D + TransSG",
            backbone="basic",
            model_key="CorrMLP2D",
            train_manifest=tr,
            val_manifest=va,
            test_manifest=te,
            cycles_manifest=cyc,
            triplet_manifest=tri,
            epochs=epochs,
            batch_size=16,
            lr=2e-4,
            seed=42,
            sim_loss="ssim_lncc",
            reg_type="bending",
            lambda_dice=0.0,
            lambda_reg=1.0,
            lambda_ic=0.1,
            lambda_jac=10.0,
            train_sim_roi="sector",
            aug=True,
            balance_pair_types=True,
            max_fig=4,
            keep_checkpoint=True,
            run_clinical=True,
            run_stress=True,
            run_camus=True,
            run_cardiacudc=True,
            run_topo_audit=True,
            extra_args={
                "model_kwargs": {"use_svf": True},
                "lambda_trans": 0.50,
                "detach_short": True,
                "triplet_batch_size": 8,
                "triplet_freq": 1,
            },
            notes="Route B Block 1: CorrMLP-2D + plug-in StopGrad Phase-Transitive Triplets (lambda_trans=0.50)",
        ),
        # #6: Canonical LapIRN-2D (exact t1_u08_lapirn config) with archived checkpoint + CardiacUDC + 4-dir Topo Audit
        ExperimentSpec(
            exp_id="rb_b00_lapirn_ckpt",
            stage="routeB_b1",
            split="canonical",
            supervision="unsupervised",
            runner="deep_baseline",
            model_family="LapIRN-2D (Ckpt)",
            backbone="basic",
            model_key="LapIRN2D",
            train_manifest=tr,
            val_manifest=va,
            test_manifest=te,
            cycles_manifest=cyc,
            epochs=epochs,
            batch_size=16,
            lr=2e-4,
            seed=42,
            sim_loss="ssim_lncc",
            reg_type="bending",
            lambda_dice=0.0,
            lambda_reg=1.0,
            lambda_ic=0.1,
            lambda_jac=10.0,
            train_sim_roi="sector",
            aug=True,
            balance_pair_types=True,
            max_fig=4,
            keep_checkpoint=True,
            run_clinical=True,
            run_stress=True,
            run_camus=True,
            run_cardiacudc=True,
            run_topo_audit=True,
            notes="Route B Block 1: Canonical LapIRN-2D (exact t1_u08 config) archived for CardiacUDC + 4-dir Topo Audit",
        ),
        # #7: Fair matched-regularization LapIRN-2D control (lambda_reg=0.25, lambda_jac=5.0)
        ExperimentSpec(
            exp_id="rb_b07_lapirn_reg025",
            stage="routeB_b1",
            split="canonical",
            supervision="unsupervised",
            runner="deep_baseline",
            model_family="LapIRN-2D (reg=0.25)",
            backbone="basic",
            model_key="LapIRN2D",
            train_manifest=tr,
            val_manifest=va,
            test_manifest=te,
            cycles_manifest=cyc,
            epochs=epochs,
            batch_size=16,
            lr=2e-4,
            seed=42,
            sim_loss="ssim_lncc",
            reg_type="bending",
            lambda_dice=0.0,
            lambda_reg=0.25,
            lambda_ic=0.1,
            lambda_jac=5.0,
            train_sim_roi="sector",
            aug=True,
            balance_pair_types=True,
            max_fig=4,
            keep_checkpoint=False,
            run_clinical=True,
            run_stress=True,
            run_camus=True,
            run_cardiacudc=True,
            run_topo_audit=True,
            notes="Route B Block 1 (#101): LapIRN-2D matched-regularization control (lambda_reg=0.25, lambda_jac=5.0)",
        ),
        # #8: Fair matched-regularization CorrMLP-2D control (lambda_reg=0.25, lambda_jac=5.0)
        ExperimentSpec(
            exp_id="rb_b08_corrmlp_reg025",
            stage="routeB_b1",
            split="canonical",
            supervision="unsupervised",
            runner="deep_baseline",
            model_family="CorrMLP-2D (reg=0.25)",
            backbone="basic",
            model_key="CorrMLP2D",
            train_manifest=tr,
            val_manifest=va,
            test_manifest=te,
            cycles_manifest=cyc,
            epochs=epochs,
            batch_size=16,
            lr=2e-4,
            seed=42,
            sim_loss="ssim_lncc",
            reg_type="bending",
            lambda_dice=0.0,
            lambda_reg=0.25,
            lambda_ic=0.1,
            lambda_jac=5.0,
            train_sim_roi="sector",
            aug=True,
            balance_pair_types=True,
            max_fig=4,
            keep_checkpoint=False,
            run_clinical=True,
            run_stress=True,
            run_camus=True,
            run_cardiacudc=True,
            run_topo_audit=True,
            extra_args={"model_kwargs": {"use_svf": True}},
            notes="Route B Block 1 (#101): CorrMLP-2D matched-regularization control (lambda_reg=0.25, lambda_jac=5.0)",
        ),
    ]


def build_block2_specs(epochs: int = 20) -> List[ExperimentSpec]:
    """Block 2: Promoted v3.1 Core Science, Exact Lie-Group Inverse (vel_only), Raw-SSIM & No-Corr Latency."""
    return [
        _v31_spec(
            exp_id="rb_v01_v31_seed42_ckpt",
            block_stage="routeB_b2",
            model_family="PhaseCycleDiff v3.1 (Ours)",
            notes="Route B Block 2: Promoted v3.1 (seed=42, archived unsup ckpt + CardiacUDC + 4-dir Topo + RTX 3080 latency)",
            overrides={},
            seed=42,
            keep_checkpoint=True,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v02_v31_vel_only_sigma25",
            block_stage="routeB_b2",
            model_family="PhaseCycleDiff v3.1 (Vel-Only Approx Analytic Inv)",
            notes="Route B Block 2: v3.1 with post_smooth_disp=False (vel-only approximate analytical inverse)",
            overrides={"post_smooth_disp": False},
            seed=42,
            keep_checkpoint=True,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v03_v31_raw_ssim",
            block_stage="routeB_b2",
            model_family="PhaseCycleDiff v3.1 (Raw SSIM)",
            notes="Route B Block 2: v3.1 ablation with raw SSIM only (sim_loss=ssim, despeckle_sim_sigma=0.0)",
            overrides={"sim_loss": "ssim", "despeckle_sim_sigma": 0.0},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v04_v31_nocorr",
            block_stage="routeB_b2",
            model_family="PhaseCycleDiff v3.1 (No-Corr)",
            notes="Route B Block 2: v3.1 ablation with use_corr_volume=False (archived ckpt + real RTX 3080 speedup)",
            overrides={"use_corr_volume": False},
            seed=42,
            keep_checkpoint=True,
            epochs=epochs,
        ),
    ]


def build_block3_specs(epochs: int = 20) -> List[ExperimentSpec]:
    """Block 3: Complete v3.1 Causal Controls, Xiao-2026 EMA, Sigma Sweep, & 3-Seed Stability (all pruned)."""
    return [
        _v31_spec(
            exp_id="rb_v05_v31_notrans",
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (No-Trans)",
            notes="Route B Block 3: v3.1 causal control without transitive triplets (lambda_trans=0.0)",
            overrides={"lambda_trans": 0.0},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v06_v31_extra_pairs_matched",
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (Extra-Pairs Matched)",
            notes="Route B Block 3: v3.1 matched video-frame & compute control (triplet_mode=extra_pairs_only)",
            overrides={"triplet_mode": "extra_pairs_only"},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v07_v31_ema_teacher",
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (EMA Teacher 0.99)",
            notes="Route B Block 3: v3.1 head-to-head vs Xiao et al. ECCV 2026 (ema_teacher_decay=0.99)",
            overrides={"ema_teacher_decay": 0.99},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v08_v31_nodetach",
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (No-Detach)",
            notes="Route B Block 3: v3.1 without stop-grad on short teacher (detach_short=False)",
            overrides={"detach_short": False},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v09_v31_nosvf",
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (No-SVF)",
            notes="Route B Block 3: v3.1 without diffeomorphic SVF integration (use_diffeomorphic_svf=False)",
            overrides={"use_diffeomorphic_svf": False},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v10_v31_sigma10",
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (sigma=1.0)",
            notes="Route B Block 3: v3.1 sigma sensitivity sweep (fixed_smooth_sigma=1.0)",
            overrides={"fixed_smooth_sigma": 1.0},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v11_v31_sigma35",
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (sigma=3.5)",
            notes="Route B Block 3: v3.1 sigma sensitivity sweep (fixed_smooth_sigma=3.5)",
            overrides={"fixed_smooth_sigma": 3.5},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v12_v31_seed123",
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (seed=123)",
            notes="Route B Block 3: v3.1 multi-seed stability run (seed=123)",
            overrides={},
            seed=123,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _v31_spec(
            exp_id="rb_v13_v31_seed2025",
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (seed=2025)",
            notes="Route B Block 3: v3.1 multi-seed stability run (seed=2025)",
            overrides={},
            seed=2025,
            keep_checkpoint=False,
            epochs=epochs,
        ),
    ]


def run_unet_seg_step(
    env: Dict[str, str],
    skip_done: bool = True,
    dry_run: bool = False,
    epochs: int = 20,
) -> Optional[Dict[str, Any]]:
    """Run #1 in Block 1: `rb_b06_unet_seg_es` direct frame segmentation baseline."""
    exp_id = "rb_b06_unet_seg_es"
    out_dir = REGISTRY_ROOT / exp_id
    done_marker = out_dir / "DONE.ok"

    if skip_done and done_marker.exists():
        print(f"[SKIP] {exp_id} already verified (DONE.ok exists).")
        return None

    cmd = [
        str(PYTHON_EXE),
        str(BENCH_ROOT / "run_unet_seg_baseline.py"),
        "--mode", "train_eval",
        "--out_dir", str(out_dir),
        "--epochs", str(epochs),
        "--batch_size", "16",
        "--lr", "0.0002",
        "--seed", "42",
        "--cardiacudc_manifest", str(CARDIACUDC_MANIFEST),
    ]

    print("\n" + "=" * 84)
    print(f"[START] {exp_id} | stage=routeB_b1 | runner=unet_seg | sup=supervised_direct_seg")
    print(f"        model=UNetSeg2D | epochs={epochs} | keep=True | evals=TED+CAMUS+CardiacUDC")
    print("=" * 84)

    if dry_run:
        print("DRY-RUN cmd:", " ".join(cmd))
        print("DRY-RUN registry:", out_dir)
        return None

    assert_disk_safe(f"before {exp_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    elapsed = run_subprocess(cmd, env=env, log_file=out_dir / "unet_seg_stdout.log")

    summary_path = out_dir / "summary.json"
    ckpt_path = out_dir / "checkpoints" / "best_dice.pth.tar"
    if not summary_path.exists():
        raise ValueError(f"Integrity check FAILED: missing {summary_path}")
    if not ckpt_path.exists():
        raise ValueError(f"Integrity check FAILED: missing {ckpt_path}")

    with open(summary_path, "r", encoding="utf-8") as f:
        s = json.load(f)

    # Verify non-NaN metrics across TED, CAMUS 4CH/2CH, and CardiacUDC
    ted_es_dice = float(s["ted"]["es"]["dice"]["mean"])
    ted_ef_mae = float(s["ted"]["ef_direct_seg_vs_gt_mask"]["mae"])
    c4_dice = float(s["camus_4ch"]["dice_lv_myo"]["mean"])
    c2_dice = float(s["camus_2ch"]["dice_lv_myo"]["mean"])
    cu_lv = float(s["cardiacudc"]["overall"]["lv_dice_mean"])
    for label, v in [
        ("ted.es.dice", ted_es_dice),
        ("ted.ef_mae", ted_ef_mae),
        ("camus4ch.lv_myo", c4_dice),
        ("camus2ch.lv_myo", c2_dice),
        ("cardiacudc.lv", cu_lv),
    ]:
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"Integrity check FAILED for {exp_id}: {label}={v}")

    c_after, f_after = assert_disk_safe(f"after {exp_id}")
    completed_at = dt.datetime.now().isoformat(timespec="seconds")
    with open(done_marker, "w", encoding="utf-8") as f:
        f.write(f"VERIFIED {completed_at}\n")

    print(
        f"[DONE] {exp_id} ({elapsed:.1f}s) | TED ES={ted_es_dice:.4f}, EF_MAE={ted_ef_mae:.2f}% | "
        f"C4CH={c4_dice:.4f} (LA=N/A) | C2CH={c2_dice:.4f} | CUDC_LV={cu_lv:.4f} (3Ch=N/A) | "
        f"F_free={f_after:.2f}GB C_free={c_after:.2f}GB"
    )
    return s


def print_routeb_summary_table(exp_ids: List[str]):
    if not MASTER_CSV_PATH.exists():
        print("No master_results.csv yet.")
        return
    with open(MASTER_CSV_PATH, "r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (not exp_ids or r["exp_id"] in exp_ids)]
    if not rows:
        print("No matching Route B rows in master_results.csv.")
        return

    header = (
        f"{'exp_id':30s} | {'Dice':6s} | {'ED->ES':6s} | {'HD95':5s} | {'Fold1d':6s} | {'Fold4d':6s} | "
        f"{'AnInv':6s} | {'EFMAE':5s} | {'C4LM':6s} | {'C2LM':6s} | {'CUDC4':6s} | {'CUDC3':6s} | {'CUF4d':6s} | {'LatMs':5s}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in rows:
        def _f(k: str, fmt: str) -> str:
            v = r.get(k, "")
            return fmt.format(float(v)) if v not in ("", None) else "  N/A"
        print(
            f"{r['exp_id']:30s} | {_f('dice_after','{:6.4f}'):6s} | {_f('dice_ed_to_es','{:6.4f}'):6s} | "
            f"{_f('hd95_mm_after','{:5.2f}'):5s} | {_f('fold_pct_heart','{:6.3f}'):6s} | "
            f"{_f('topo_fold4d_heart_pct','{:6.3f}'):6s} | {_f('topo_analytic_inv_px','{:6.3f}'):6s} | "
            f"{_f('ef_mae_mask','{:5.2f}'):5s} | {_f('camus4c_lv_myo','{:6.4f}'):6s} | "
            f"{_f('camus2c_lv_myo','{:6.4f}'):6s} | {_f('cardiacudc_4ch','{:6.4f}'):6s} | "
            f"{_f('cardiacudc_unseen3ch','{:6.4f}'):6s} | {_f('cardiacudc_fold4d_pct','{:6.3f}'):6s} | "
            f"{_f('infer_ms_pair','{:5.1f}'):5s}"
        )
    print("=" * len(header))


def parse_args():
    p = argparse.ArgumentParser("Route B Sequential RTX 3080 Experiment Orchestrator")
    p.add_argument("--block", type=str, default="all", choices=["1", "2", "3", "all"],
                   help="Which Route B block to execute (1, 2, 3, or all)")
    p.add_argument("--exps", type=str, nargs="*", default=None,
                   help="Optional subset of Route B exp_id(s) to run (overrides --block)")
    p.add_argument("--epochs", type=int, default=20, help="Override epochs (default 20; use 1 only for smoke test)")
    p.add_argument("--force", action="store_true", help="Re-run even if DONE.ok exists")
    p.add_argument("--no_prune_ckpt", action="store_true", help="Keep all tmp checkpoints")
    p.add_argument("--dry_run", action="store_true", help="Print full execution plan without running")
    p.add_argument("--list", action="store_true", help="List all 19 Route B runs and completion status")
    p.add_argument("--show_table", action="store_true", help="Print Route B results table from master_results.csv")
    return p.parse_args()


def main():
    args = parse_args()
    b1_specs = build_block1_specs(epochs=args.epochs)
    b2_specs = build_block2_specs(epochs=args.epochs)
    b3_specs = build_block3_specs(epochs=args.epochs)
    all_reg_specs = b1_specs + b2_specs + b3_specs
    reg_by_id = {s.exp_id: s for s in all_reg_specs}
    all_ids = ["rb_b06_unet_seg_es"] + [s.exp_id for s in all_reg_specs]

    if args.list:
        done_u = (REGISTRY_ROOT / "rb_b06_unet_seg_es" / "DONE.ok").exists()
        print(f"{'rb_b06_unet_seg_es':30s} | block=1 | runner=unet_seg      | keep=True  | done={done_u}")
        for blk_num, blist in [(1, b1_specs), (2, b2_specs), (3, b3_specs)]:
            for sp in blist:
                done = (REGISTRY_ROOT / sp.exp_id / "DONE.ok").exists()
                print(f"{sp.exp_id:30s} | block={blk_num} | runner={sp.runner:13s} | keep={str(sp.keep_checkpoint):5s} | done={done}")
        return

    if args.show_table:
        print_routeb_summary_table(args.exps or [s.exp_id for s in all_reg_specs])
        return

    env = build_safe_env()
    REGISTRY_ROOT.mkdir(parents=True, exist_ok=True)
    TMP_CKPT_ROOT.mkdir(parents=True, exist_ok=True)

    run_unet = False
    selected_specs: List[ExperimentSpec] = []

    if args.exps:
        for eid in args.exps:
            if eid == "rb_b06_unet_seg_es":
                run_unet = True
            elif eid in reg_by_id:
                selected_specs.append(reg_by_id[eid])
            else:
                raise KeyError(f"Unknown Route B exp_id '{eid}'. Valid: {all_ids}")
    else:
        if args.block in ("1", "all"):
            run_unet = True
            selected_specs.extend(b1_specs)
        if args.block in ("2", "all"):
            selected_specs.extend(b2_specs)
        if args.block in ("3", "all"):
            selected_specs.extend(b3_specs)

    t_all0 = time.time()
    if run_unet:
        run_unet_seg_step(env=env, skip_done=(not args.force), dry_run=args.dry_run, epochs=args.epochs)

    for sp in selected_specs:
        execute_experiment(
            spec=sp,
            env=env,
            skip_done=(not args.force),
            prune_ckpt=(not args.no_prune_ckpt),
            dry_run=args.dry_run,
        )

    if not args.dry_run:
        print_routeb_summary_table([s.exp_id for s in selected_specs])
        print(f"\n[RouteB Suite Finished] Total wall-clock: {(time.time() - t_all0)/60.0:.1f} min")


if __name__ == "__main__":
    main()
