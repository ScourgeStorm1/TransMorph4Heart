"""
Linux Multi-Process Orchestrator for Route B Block 2 + Block 3 (13 Runs) on Google Colab
========================================================================================
Designed for Google Colab G4 (96 GB Blackwell sm_120) / H100 / A100 / L4 / T4 runtimes.

Zero edits to existing Windows repo scripts; 100% 1-to-1 protocol & CLI parity with
`paper_benchmark/run_routeB_suite.py` (`build_block2_specs` + `build_block3_specs`) and
`paper_benchmark/run_suite.py` (`execute_experiment` + `run_auxiliary_evals`).

Runs strictly in Block 2 -> Block 3 priority order (13 total Pure Unsupervised runs):
  - Block 2 (4 runs):
      1. rb_v01_v31_seed42_ckpt       (keep checkpoints/ep0020.pth.tar)
      2. rb_v02_v31_vel_only_sigma25  (post_smooth_disp=False; keep checkpoints/ep0020.pth.tar)
      3. rb_v03_v31_raw_ssim          (sim_loss=ssim, despeckle_sim_sigma=0.0; prune)
      4. rb_v04_v31_nocorr            (use_corr_volume=False; keep checkpoints/ep0020.pth.tar)
  - Block 3 (9 runs, all pruned after all 7 evals pass):
      5. rb_v05_v31_notrans           (lambda_trans=0.0, --no_auto_mine_triplets)
      6. rb_v06_v31_extra_pairs_matched (triplet_mode=extra_pairs_only)
      7. rb_v07_v31_ema_teacher       (ema_teacher_decay=0.99)
      8. rb_v08_v31_nodetach          (detach_short=False)
      9. rb_v09_v31_nosvf             (use_diffeomorphic_svf=False)
     10. rb_v10_v31_sigma10           (fixed_smooth_sigma=1.0)
     11. rb_v11_v31_sigma35           (fixed_smooth_sigma=3.5)
     12. rb_v12_v31_seed123           (seed=123)
     13. rb_v13_v31_seed2025          (seed=2025)

Locked Protocol (CCF-A / IEEE TMI Fairness):
  - epochs=20, batch_size=16, triplet_batch_size=8, lr=2e-4, lambda_dice=0.0,
    train_sim_roi="sector", ckpt_select="ep0020.pth.tar", --cache_ram --workers 0,
    BF16 backbone + mandatory FP32 STN/SVF/losses.
  - All 7 evaluations run BEFORE checkpoint pruning:
      (a) TED test (`summary.json`, `case_metrics.csv`, `summary_metrics.csv`,
          `summary_by_pair_type.csv`, `summary_by_quality.csv`, >=4 PNGs)
      (b) Clinical cycles (`clinical_metrics.json`, `clinical_cases.csv`)
      (c) Speckle stress (`stress_test.json`)
      (d) CAMUS 4CH (`camus_4ch/camus_4c_summary.json`, `camus_4c_cases.csv`)
      (e) CAMUS 2CH (`camus_2ch/camus_4c_summary.json`, `camus_4c_cases.csv`)
      (f) CardiacUDC China multi-center (`cardiacudc_eval/cardiacudc_metrics.json`,
          `cardiacudc_cases.csv`)
      (g) 4-Dir Topology & Analytic Inverse (`topo_audit/topo_audit.json`,
          `topo_audit_cases.csv`)

Usage:
  python3 paper_benchmark/colab_handoff_routeB/run_colab_routeB.py --dry_run
  python3 paper_benchmark/colab_handoff_routeB/run_colab_routeB.py --setup_manifests --work_root /content/tm4heart
  python3 -u paper_benchmark/colab_handoff_routeB/run_colab_routeB.py --work_root /content/tm4heart --drive_dir /content/drive/MyDrive/tm4heart_routeB_results --max_parallel auto
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# Cross-Platform Cache / Temp Hygiene (ZERO writes to C:\ on Windows; clean on Linux)
# =============================================================================
if os.name == "nt":
    for _k, _v in [
        ("PIP_CACHE_DIR", r"F:\pip_cache"),
        ("TEMP", r"F:\tmp"),
        ("TMP", r"F:\tmp"),
        ("TORCH_HOME", r"F:\torch_cache"),
        ("MPLCONFIGDIR", r"F:\tmp\matplotlib"),
    ]:
        os.environ[_k] = _v
        os.makedirs(_v, exist_ok=True)
else:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    for _k, _v in [
        ("PIP_CACHE_DIR", "/content/.cache/pip"),
        ("TORCH_HOME", "/content/.cache/torch"),
        ("MPLCONFIGDIR", "/content/.cache/matplotlib"),
    ]:
        if Path("/content").exists():
            os.environ.setdefault(_k, _v)
            os.makedirs(os.environ[_k], exist_ok=True)

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]  # .../RaFD/TransMorph2D
BENCH_ROOT = REPO_ROOT / "paper_benchmark"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# =============================================================================
# Locked Route B Block 2 + Block 3 Spec Definitions (100% parity w/ run_routeB_suite.py)
# =============================================================================
KEEP_CKPT_EXP_IDS = frozenset({
    "rb_v01_v31_seed42_ckpt",
    "rb_v02_v31_vel_only_sigma25",
    "rb_v04_v31_nocorr",
})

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


@dataclass
class RouteBSpec:
    exp_id: str
    block: int  # 2 or 3
    stage: str  # "routeB_b2" or "routeB_b3"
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
    triplet_manifest: Optional[str]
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
    max_fig: int = 4
    keep_checkpoint: bool = False
    ckpt_select: str = "ep0020.pth.tar"
    run_clinical: bool = True
    run_stress: bool = True
    run_camus: bool = True
    run_cardiacudc: bool = True
    run_topo_audit: bool = True
    extra_args: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""


def _resolve_canonical_paths(data_root: Path) -> Tuple[str, str, str, str, str]:
    """Return canonical train/val/test/cycles/triplets paths under data_root."""
    fivefold = data_root / "TED" / "TED_2D_5fold"
    canon = fivefold / "canonical"
    phases = data_root / "TED" / "TED_2D_phases"
    # Prefer canonical/{train,val,test}_pairs.jsonl (Colab materialized from pair_pool);
    # fall back to TED_2D_phases if running dry-run directly on Windows.
    if (canon / "train_pairs.jsonl").exists() or not (phases / "train_pairs.jsonl").exists():
        tr = str(canon / "train_pairs.jsonl")
        va = str(canon / "val_pairs.jsonl")
        te = str(canon / "test_pairs.jsonl")
    else:
        tr = str(phases / "train_pairs.jsonl")
        va = str(phases / "val_pairs.jsonl")
        te = str(phases / "test_pairs.jsonl")
    cyc = str(canon / "test_cycles.jsonl")
    tri = str(canon / "train_triplets.jsonl")
    return tr, va, te, cyc, tri


def _make_v31_spec(
    data_root: Path,
    exp_id: str,
    block: int,
    block_stage: str,
    model_family: str,
    notes: str,
    overrides: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    keep_checkpoint: bool = False,
    max_fig: int = 4,
    epochs: int = 20,
) -> RouteBSpec:
    tr, va, te, cyc, tri = _resolve_canonical_paths(data_root)
    ex = dict(V31_BASE_EXTRA)
    if overrides:
        ex.update(overrides)
    use_tri = float(ex.get("lambda_trans", 0.0)) > 0.0
    return RouteBSpec(
        exp_id=exp_id,
        block=block,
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
        ckpt_select=f"ep{epochs:04d}.pth.tar",
        run_clinical=True,
        run_stress=True,
        run_camus=True,
        run_cardiacudc=True,
        run_topo_audit=True,
        extra_args=ex,
        notes=notes,
    )


def build_block2_specs(data_root: Path, epochs: int = 20) -> List[RouteBSpec]:
    return [
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v01_v31_seed42_ckpt",
            block=2,
            block_stage="routeB_b2",
            model_family="PhaseCycleDiff v3.1 (Ours)",
            notes="Route B Block 2: Promoted v3.1 (seed=42, archived unsup ckpt + CardiacUDC + 4-dir Topo + RTX 3080 latency)",
            overrides={},
            seed=42,
            keep_checkpoint=True,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v02_v31_vel_only_sigma25",
            block=2,
            block_stage="routeB_b2",
            model_family="PhaseCycleDiff v3.1 (Vel-Only Approx Analytic Inv)",
            notes="Route B Block 2: v3.1 with post_smooth_disp=False (vel-only approximate analytical inverse)",
            overrides={"post_smooth_disp": False},
            seed=42,
            keep_checkpoint=True,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v03_v31_raw_ssim",
            block=2,
            block_stage="routeB_b2",
            model_family="PhaseCycleDiff v3.1 (Raw SSIM)",
            notes="Route B Block 2: v3.1 ablation with raw SSIM only (sim_loss=ssim, despeckle_sim_sigma=0.0)",
            overrides={"sim_loss": "ssim", "despeckle_sim_sigma": 0.0},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v04_v31_nocorr",
            block=2,
            block_stage="routeB_b2",
            model_family="PhaseCycleDiff v3.1 (No-Corr)",
            notes="Route B Block 2: v3.1 ablation with use_corr_volume=False (archived ckpt + real RTX 3080 speedup)",
            overrides={"use_corr_volume": False},
            seed=42,
            keep_checkpoint=True,
            epochs=epochs,
        ),
    ]


def build_block3_specs(data_root: Path, epochs: int = 20) -> List[RouteBSpec]:
    return [
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v05_v31_notrans",
            block=3,
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (No-Trans)",
            notes="Route B Block 3: v3.1 causal control without transitive triplets (lambda_trans=0.0)",
            overrides={"lambda_trans": 0.0},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v06_v31_extra_pairs_matched",
            block=3,
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (Extra-Pairs Matched)",
            notes="Route B Block 3: v3.1 matched video-frame & compute control (triplet_mode=extra_pairs_only)",
            overrides={"triplet_mode": "extra_pairs_only"},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v07_v31_ema_teacher",
            block=3,
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (EMA Teacher 0.99)",
            notes="Route B Block 3: v3.1 head-to-head vs Xiao et al. ECCV 2026 (ema_teacher_decay=0.99)",
            overrides={"ema_teacher_decay": 0.99},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v08_v31_nodetach",
            block=3,
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (No-Detach)",
            notes="Route B Block 3: v3.1 without stop-grad on short teacher (detach_short=False)",
            overrides={"detach_short": False},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v09_v31_nosvf",
            block=3,
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (No-SVF)",
            notes="Route B Block 3: v3.1 without diffeomorphic SVF integration (use_diffeomorphic_svf=False)",
            overrides={"use_diffeomorphic_svf": False},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v10_v31_sigma10",
            block=3,
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (sigma=1.0)",
            notes="Route B Block 3: v3.1 sigma sensitivity sweep (fixed_smooth_sigma=1.0)",
            overrides={"fixed_smooth_sigma": 1.0},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v11_v31_sigma35",
            block=3,
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (sigma=3.5)",
            notes="Route B Block 3: v3.1 sigma sensitivity sweep (fixed_smooth_sigma=3.5)",
            overrides={"fixed_smooth_sigma": 3.5},
            seed=42,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v12_v31_seed123",
            block=3,
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (seed=123)",
            notes="Route B Block 3: v3.1 multi-seed stability run (seed=123)",
            overrides={},
            seed=123,
            keep_checkpoint=False,
            epochs=epochs,
        ),
        _make_v31_spec(
            data_root=data_root,
            exp_id="rb_v13_v31_seed2025",
            block=3,
            block_stage="routeB_b3",
            model_family="PhaseCycleDiff v3.1 (seed=2025)",
            notes="Route B Block 3: v3.1 multi-seed stability run (seed=2025)",
            overrides={},
            seed=2025,
            keep_checkpoint=False,
            epochs=epochs,
        ),
    ]


def build_all_routeB_colab_specs(data_root: Path, epochs: int = 20) -> List[RouteBSpec]:
    """Return exact 13 runs in Block 2 -> Block 3 priority order."""
    return build_block2_specs(data_root, epochs=epochs) + build_block3_specs(data_root, epochs=epochs)


# =============================================================================
# Linux Manifest Setup: Unpack CardiacUDC_ext, Rewrite JSONLs, Materialize Canonical
# =============================================================================
_WIN_DATA_PREFIX_RE = re.compile(
    r"^[A-Za-z]:[\\/]+Project[\\/]+TransMorph[\\/]+data[\\/]+",
    flags=re.IGNORECASE,
)


def rewrite_win_data_path(raw_path: str, data_root: Path) -> str:
    """Rewrite Windows F:\\Project\\TransMorph\\data\\... path to <data_root>/... (POSIX)."""
    if not isinstance(raw_path, str):
        return raw_path
    root_posix = data_root.as_posix().rstrip("/")
    if _WIN_DATA_PREFIX_RE.match(raw_path):
        rel = _WIN_DATA_PREFIX_RE.sub("", raw_path).replace("\\", "/").lstrip("/")
        return f"{root_posix}/{rel}"
    norm = raw_path.replace("\\", "/")
    for marker in ("/TED/TED_2D_5fold/", "/CAMUS_test/", "/CardiacUDC_ext/"):
        if marker in norm:
            rel = norm.split(marker, 1)[1].lstrip("/")
            return f"{root_posix}{marker}{rel}"
    return norm


def setup_linux_manifests(
    work_root: Path,
    data_root: Path,
    drive_dir: Optional[Path] = None,
    verify_exists: bool = True,
) -> Dict[str, Any]:
    """
    Idempotent Linux Colab data & manifest preparation:
      1. Auto-extract `CardiacUDC_ext.zip` if `<data_root>/CardiacUDC_ext` missing.
      2. Rewrite Windows paths in ALL `.jsonl` under `TED_2D_5fold/`, `CAMUS_test/`, `CardiacUDC_ext/`.
      3. Materialize `TED_2D_5fold/canonical/{train,val,test}_pairs.jsonl` (68p/2769, 14p/56, 16p/64).
      4. Audit `paper_benchmark/clinical_eval.py` for Linux `os.name == "nt"` guard (read-only check!).
    """
    data_root.mkdir(parents=True, exist_ok=True)
    fivefold = data_root / "TED" / "TED_2D_5fold"
    camus = data_root / "CAMUS_test"
    cardiacudc = data_root / "CardiacUDC_ext"

    # 1. Auto-extract tm4heart_colab_bundle.zip (data/*) & CardiacUDC_ext.zip if not unpacked yet
    if not (fivefold / "all_cycles.jsonl").exists():
        bundle_cands = [
            Path("/content/tm4heart_colab_bundle.zip"),
            work_root / "tm4heart_colab_bundle.zip",
            Path("/content/drive/MyDrive/tm4heart_colab_bundle.zip"),
            Path("/content/drive/MyDrive/colab_package/tm4heart_colab_bundle.zip"),
        ]
        if drive_dir is not None:
            bundle_cands.extend([drive_dir / "tm4heart_colab_bundle.zip", drive_dir.parent / "tm4heart_colab_bundle.zip"])
        found_bundle = next((p for p in bundle_cands if p.exists()), None)
        if found_bundle is not None:
            print(f"[Setup] Extracting data/* from {found_bundle} -> {work_root} ...")
            with zipfile.ZipFile(found_bundle, "r") as zf:
                data_members = [m for m in zf.namelist() if m.startswith("data/")]
                zf.extractall(work_root, members=data_members)
    if not (cardiacudc / "cardiacudc_pairs.jsonl").exists():
        zip_cands = [
            Path("/content/CardiacUDC_ext.zip"),
            work_root / "CardiacUDC_ext.zip",
            Path("/content/drive/MyDrive/CardiacUDC_ext.zip"),
            Path("/content/drive/MyDrive/colab_package/CardiacUDC_ext.zip"),
        ]
        if drive_dir is not None:
            zip_cands.append(drive_dir / "CardiacUDC_ext.zip")
            zip_cands.append(drive_dir.parent / "CardiacUDC_ext.zip")
        found_zip = next((p for p in zip_cands if p.exists()), None)
        if found_zip is not None:
            print(f"[Setup] Extracting {found_zip} -> {data_root} ...")
            with zipfile.ZipFile(found_zip, "r") as zf:
                zf.extractall(data_root)
        else:
            raise FileNotFoundError(
                f"CardiacUDC_ext not found at {cardiacudc} and CardiacUDC_ext.zip not found in: "
                + ", ".join(str(p) for p in zip_cands)
            )

    for req_dir, label in [
        (fivefold, "TED_2D_5fold"),
        (camus, "CAMUS_test"),
        (cardiacudc, "CardiacUDC_ext"),
    ]:
        if not req_dir.exists():
            raise FileNotFoundError(f"Required dataset directory missing: {label} ({req_dir})")

    # 2. Rewrite ALL .jsonl manifests across TED_2D_5fold, CAMUS_test, and CardiacUDC_ext
    path_keys = (
        "npz_path", "seq_npz_path", "patient_npz_path",
        "pair_ab_path", "pair_bc_path", "pair_ac_path",
    )
    jsonl_files = (
        sorted(fivefold.rglob("*.jsonl"))
        + sorted(camus.rglob("*.jsonl"))
        + sorted(cardiacudc.rglob("*.jsonl"))
    )
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl manifests found under {data_root}")

    total_rows = 0
    paths_rewritten = 0
    missing: List[str] = []
    for jf in jsonl_files:
        out_lines: List[str] = []
        with open(jf, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                for k in path_keys:
                    if k in obj and isinstance(obj[k], str):
                        old_v = obj[k]
                        new_v = rewrite_win_data_path(old_v, data_root)
                        if new_v != old_v:
                            paths_rewritten += 1
                        obj[k] = new_v
                        if verify_exists and not Path(new_v).exists():
                            missing.append(f"{jf.name}:{k}={new_v}")
                out_lines.append(json.dumps(obj, ensure_ascii=False))
                total_rows += 1
        tmp = jf.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
        os.replace(tmp, jf)

    if missing:
        raise FileNotFoundError(
            f"Manifest path rewrite verification FAILED ({len(missing)} missing). First 10:\n  "
            + "\n  ".join(missing[:10])
        )

    # 3. Materialize exact canonical/{train,val,test}_pairs.jsonl (68p/2769, 14p/56, 16p/64)
    all_cyc_path = fivefold / "all_cycles.jsonl"
    if not all_cyc_path.exists():
        raise FileNotFoundError(f"Missing {all_cyc_path}")
    all_cyc = [json.loads(l) for l in all_cyc_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    split_pids = {
        sp: sorted(c["patient_id"] for c in all_cyc if c.get("canonical_split") == sp)
        for sp in ("Train", "Val", "Test")
    }
    pool_by_pid: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for k in range(5):
        for fn in ("train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl"):
            fp = fivefold / f"fold_{k}" / fn
            for l in fp.read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                o = json.loads(l)
                pool_by_pid.setdefault(o["patient_id"], {})[o["pair_name"]] = o

    canon_pts = {"ed_to_es", "es_to_ed", "ed_to_mid", "mid_to_es"}
    expected_counts = {"Train": (68, 2769), "Val": (14, 56), "Test": (16, 64)}
    canon_dir = fivefold / "canonical"
    canon_dir.mkdir(parents=True, exist_ok=True)
    for sp, out_name in [("Train", "train_pairs.jsonl"), ("Val", "val_pairs.jsonl"), ("Test", "test_pairs.jsonl")]:
        rows: List[Dict[str, Any]] = []
        for pid in split_pids[sp]:
            for pn in sorted(pool_by_pid.get(pid, {}).keys()):
                o = pool_by_pid[pid][pn]
                if sp == "Train" or o["pair_type"] in canon_pts:
                    if verify_exists and not Path(o["npz_path"]).exists():
                        raise FileNotFoundError(f"Canonical pool file missing: {o['npz_path']}")
                    rows.append(o)
        exp_p, exp_n = expected_counts[sp]
        if len(split_pids[sp]) != exp_p or len(rows) != exp_n:
            raise RuntimeError(
                f"Canonical {sp} mismatch: got {len(split_pids[sp])}p / {len(rows)} pairs, "
                f"expected {exp_p}p / {exp_n} pairs"
            )
        out_p = canon_dir / out_name
        tmp_p = out_p.with_suffix(".jsonl.tmp")
        tmp_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_p)

    # 4. Read-only audit of clinical_eval.py Windows F:\ guard
    clin_path = BENCH_ROOT / "clinical_eval.py"
    clin_guarded = False
    if clin_path.exists():
        ctxt = clin_path.read_text(encoding="utf-8")
        clin_guarded = ('if os.name == "nt":' in ctxt) or ("if os.name == 'nt':" in ctxt)
        if not clin_guarded and os.name != "nt":
            print(
                "[WARN] clinical_eval.py appears to have an unguarded Windows F:\\ block. "
                "Update your git checkout to the latest feat/speckle-cycle-diff-benchmark commit."
            )

    summary = {
        "jsonl_files": len(jsonl_files),
        "total_rows": total_rows,
        "paths_rewritten": paths_rewritten,
        "missing_files": 0,
        "canonical_counts": {"Train": 2769, "Val": 56, "Test": 64},
        "clinical_eval_linux_guarded": clin_guarded,
    }
    print(
        f"[Setup PASS] Rewrote & verified {summary['jsonl_files']} jsonls ({summary['total_rows']} rows, 0 missing) | "
        f"canonical pairs materialized (2769/56/64) | clinical_eval guarded={clin_guarded}"
    )
    return summary


# =============================================================================
# Exact Master CSV Schema (61 Columns — Exact Match to paper_benchmark/run_suite.py)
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

REQUIRED_EVAL_FILES = [
    "summary.json",
    "case_metrics.csv",
    "summary_metrics.csv",
    "summary_by_pair_type.csv",
    "summary_by_quality.csv",
]

REQUIRED_SEVEN_JSONS = [
    "summary.json",
    "clinical_metrics.json",
    "stress_test.json",
    "camus_4ch/camus_4c_summary.json",
    "camus_2ch/camus_4c_summary.json",
    "cardiacudc_eval/cardiacudc_metrics.json",
    "topo_audit/topo_audit.json",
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


def build_proposed_train_cmd(spec: RouteBSpec, tmp_root: Path, python_exe: Optional[str] = None) -> List[str]:
    """Build exact `tm2d.proposed.trainer --mode train` CLI matching `run_suite.py` L1521-1554."""
    py = python_exe or sys.executable
    cmd = [
        py, "-m", "tm2d.proposed.trainer",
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


def build_proposed_eval_cmd(
    spec: RouteBSpec, tmp_exp_dir: Path, reg_exp_dir: Path, effective_ckpt: str, python_exe: Optional[str] = None
) -> List[str]:
    py = python_exe or sys.executable
    return [
        py, "-m", "tm2d.proposed.trainer",
        "--mode", "eval",
        "--exp_dir", str(tmp_exp_dir),
        "--ckpt_name", effective_ckpt,
        "--test_dir", spec.test_manifest,
        "--out_dir", str(reg_exp_dir),
        "--save_fig",
        ("--save_gate_fig" if spec.max_fig >= 8 else "--no_save_gate_fig"),
        "--max_fig", str(spec.max_fig),
    ]


def build_worker_env(work_root: Path) -> Dict[str, str]:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    if os.name != "nt":
        cache_base = work_root / ".cache"
        for k, sub in [("TORCH_HOME", "torch"), ("PIP_CACHE_DIR", "pip"), ("MPLCONFIGDIR", "mpl")]:
            p = cache_base / sub
            p.mkdir(parents=True, exist_ok=True)
            env[k] = str(p)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + prev_pp if prev_pp else "")
    return env


def run_subprocess(cmd: List[str], env: Dict[str, str], log_file: Optional[Path] = None) -> float:
    t0 = time.time()
    print(f"\n>>> CMD: {' '.join(cmd)}", flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_file, "w", encoding="utf-8") if log_file is not None else None
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(REPO_ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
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


def verify_ted_eval_outputs(out_dir: Path, min_figs: int = 4) -> Dict[str, Any]:
    for fname in REQUIRED_EVAL_FILES:
        fpath = out_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise ValueError(f"Integrity check FAILED: missing/empty {fpath}")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    num_cases = int(summary.get("num_cases", 0))
    if num_cases != 64:
        raise ValueError(f"Integrity check FAILED: num_cases={num_cases} != 64 in {out_dir}")
    overall = summary.get("overall", {})
    for k in REQUIRED_FINITE_KEYS:
        entry = overall.get(k)
        if not isinstance(entry, dict) or "mean" not in entry:
            raise ValueError(f"Integrity check FAILED: missing overall['{k}']")
        val = float(entry["mean"])
        if math.isnan(val) or math.isinf(val) or int(entry.get("count", 0)) <= 0:
            raise ValueError(f"Integrity check FAILED: invalid overall['{k}']={entry}")
    with open(out_dir / "case_metrics.csv", "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if len(rows) - 1 != num_cases:
        raise ValueError(f"Integrity check FAILED: case_metrics rows {len(rows)-1} != {num_cases}")
    fig_dir = out_dir / "figures"
    pngs = [p for p in fig_dir.glob("*.png") if p.stat().st_size > 1024] if fig_dir.exists() else []
    if len(pngs) < min_figs:
        raise ValueError(f"Integrity check FAILED: expected >= {min_figs} PNGs in {fig_dir}, found {len(pngs)}")
    return summary


def is_exp_dir_complete(exp_dir: Path, keep_checkpoint: bool, ckpt_name: str = "ep0020.pth.tar") -> bool:
    """Verify DONE.ok + all 7 JSONs parse cleanly + expected checkpoint retention."""
    if not (exp_dir / "DONE.ok").exists():
        return False
    for rel in REQUIRED_SEVEN_JSONS:
        p = exp_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            return False
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not data:
                return False
        except Exception:
            return False
    if not (exp_dir / "case_metrics.csv").exists() or not (exp_dir / "train_logs" / "config.json").exists():
        return False
    if keep_checkpoint:
        ckpt = exp_dir / "checkpoints" / ckpt_name
        if not ckpt.exists() or ckpt.stat().st_size < 1024 * 1024:
            return False
    return True


def run_all_auxiliary_evals(
    spec: RouteBSpec,
    data_root: Path,
    tmp_exp_dir: Path,
    reg_exp_dir: Path,
    effective_ckpt: str,
    env: Dict[str, str],
) -> Dict[str, Any]:
    """Run all 6 clinical_eval.py auxiliary evaluations BEFORE checkpoint pruning."""
    aux: Dict[str, Any] = {}
    cli_script = str(BENCH_ROOT / "clinical_eval.py")
    model_flags = ["--proposed_exp_dir", str(tmp_exp_dir), "--ckpt_name", effective_ckpt]

    # (b) Clinical full-cycle tracking & EF
    cmd_clin = [
        sys.executable, cli_script, "--mode", "clinical", *model_flags,
        "--cycles_manifest", spec.cycles_manifest, "--out_dir", str(reg_exp_dir),
    ]
    run_subprocess(cmd_clin, env=env, log_file=reg_exp_dir / "clinical_stdout.log")
    cpath = reg_exp_dir / "clinical_metrics.json"
    if not cpath.exists():
        raise ValueError(f"Missing clinical_metrics.json: {cpath}")
    aux["clinical"] = json.loads(cpath.read_text(encoding="utf-8"))

    # (c) Speckle & shadow stress test
    cmd_stress = [
        sys.executable, cli_script, "--mode", "stress", *model_flags,
        "--test_manifest", spec.test_manifest, "--out_dir", str(reg_exp_dir),
    ]
    run_subprocess(cmd_stress, env=env, log_file=reg_exp_dir / "stress_stdout.log")
    spath = reg_exp_dir / "stress_test.json"
    if not spath.exists():
        raise ValueError(f"Missing stress_test.json: {spath}")
    aux["stress"] = json.loads(spath.read_text(encoding="utf-8"))

    # (d) + (e) CAMUS 4CH & 2CH zero-shot 4-class
    camus_dir = data_root / "CAMUS_test"
    for tag, mname in [("camus_4ch", "camus_4ch_disjoint_ed_es.jsonl"), ("camus_2ch", "camus_2ch_ed_es.jsonl")]:
        mpath = camus_dir / mname
        if not mpath.exists():
            raise FileNotFoundError(f"Missing CAMUS manifest: {mpath}")
        out_sub = reg_exp_dir / tag
        cmd_camus = [
            sys.executable, cli_script, "--mode", "camus_4c", *model_flags,
            "--test_manifest", str(mpath), "--out_dir", str(out_sub),
        ]
        run_subprocess(cmd_camus, env=env, log_file=out_sub / "camus_stdout.log")
        jpath = out_sub / "camus_4c_summary.json"
        if not jpath.exists():
            raise ValueError(f"Missing {jpath}")
        aux[tag] = json.loads(jpath.read_text(encoding="utf-8"))

    # (f) CardiacUDC China multi-center external zero-shot (284 videos / 568 pairs)
    cudc_manifest = data_root / "CardiacUDC_ext" / "cardiacudc_pairs.jsonl"
    if not cudc_manifest.exists():
        raise FileNotFoundError(f"Missing CardiacUDC manifest: {cudc_manifest}")
    out_cudc = reg_exp_dir / "cardiacudc_eval"
    cmd_cudc = [
        sys.executable, cli_script, "--mode", "cardiacudc", *model_flags,
        "--test_manifest", str(cudc_manifest), "--out_dir", str(out_cudc),
    ]
    run_subprocess(cmd_cudc, env=env, log_file=out_cudc / "cardiacudc_stdout.log")
    j_cudc = out_cudc / "cardiacudc_metrics.json"
    if not j_cudc.exists():
        raise ValueError(f"Missing {j_cudc}")
    c_data = json.loads(j_cudc.read_text(encoding="utf-8"))
    d4 = float(c_data.get("overall", {}).get("dice_4ch_after", {}).get("mean", float("nan")))
    if math.isnan(d4) or math.isinf(d4):
        raise ValueError(f"Integrity check FAILED: cardiacudc dice_4ch_after={d4}")
    aux["cardiacudc"] = c_data

    # (g) 4-Dir Topology & Analytic Inverse Audit
    out_topo = reg_exp_dir / "topo_audit"
    cmd_topo = [
        sys.executable, cli_script, "--mode", "topo_audit", *model_flags,
        "--test_manifest", spec.test_manifest, "--out_dir", str(out_topo),
    ]
    run_subprocess(cmd_topo, env=env, log_file=out_topo / "topo_audit_stdout.log")
    j_topo = out_topo / "topo_audit.json"
    if not j_topo.exists():
        raise ValueError(f"Missing {j_topo}")
    t_data = json.loads(j_topo.read_text(encoding="utf-8"))
    f4d = float(t_data.get("overall", {}).get("fold_pct_heart_4dir", {}).get("mean", float("nan")))
    if math.isnan(f4d) or math.isinf(f4d):
        raise ValueError(f"Integrity check FAILED: topo_audit fold_pct_heart_4dir={f4d}")
    aux["topo_audit"] = t_data

    return aux


def prune_or_archive_checkpoints(
    tmp_exp_dir: Path, reg_exp_dir: Path, keep_checkpoint: bool, ckpt_select: str
) -> Dict[str, Any]:
    ckpt_dir = tmp_exp_dir / "checkpoints"
    removed_files: List[str] = []
    removed_bytes = 0
    kept_path: Optional[str] = None

    if keep_checkpoint:
        src = ckpt_dir / ckpt_select
        if not src.exists():
            raise FileNotFoundError(f"Required retained checkpoint missing: {src}")
        dst_dir = reg_exp_dir / "checkpoints"
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / ckpt_select
        shutil.copy2(src, dst)
        if dst.stat().st_size < 1024 * 1024:
            raise ValueError(f"Archived checkpoint suspiciously small ({dst.stat().st_size} B): {dst}")
        kept_path = str(dst)
        print(f"[CheckpointKeep] Archived -> {dst} ({dst.stat().st_size / (1024**2):.1f} MB)", flush=True)

    if tmp_exp_dir.exists():
        for p in tmp_exp_dir.rglob("*.pth*"):
            sz = p.stat().st_size
            p.unlink()
            removed_files.append(p.name)
            removed_bytes += sz
        shutil.rmtree(tmp_exp_dir, ignore_errors=True)

    stray_tmp = list(tmp_exp_dir.rglob("*.pth*")) if tmp_exp_dir.exists() else []
    if stray_tmp:
        raise RuntimeError(f"Checkpoint pruning incomplete in tmp: {stray_tmp}")
    if not keep_checkpoint:
        stray_reg = list(reg_exp_dir.rglob("*.pth*"))
        if stray_reg:
            raise RuntimeError(f"Unexpected checkpoint in pruned reg_exp_dir: {stray_reg}")

    freed_mb = round(removed_bytes / (1024 ** 2), 2)
    print(f"[PruneDone] Deleted {len(removed_files)} tmp ckpt(s) ({freed_mb:.1f} MB) | kept={kept_path}", flush=True)
    return {
        "ckpt_pruned": (not keep_checkpoint),
        "deleted_count": len(removed_files),
        "freed_mb": freed_mb,
        "kept_checkpoint": kept_path,
    }


def extract_master_row_from_dir(spec: RouteBSpec, reg_exp_dir: Path, work_free_gb: float, drive_free_gb: float) -> Dict[str, Any]:
    """Recompute exact 61-column master_results.csv row from verified artifacts."""
    summary = json.loads((reg_exp_dir / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((reg_exp_dir / "run_meta.json").read_text(encoding="utf-8"))
    clin = json.loads((reg_exp_dir / "clinical_metrics.json").read_text(encoding="utf-8"))
    stress = json.loads((reg_exp_dir / "stress_test.json").read_text(encoding="utf-8"))
    c4 = json.loads((reg_exp_dir / "camus_4ch" / "camus_4c_summary.json").read_text(encoding="utf-8"))
    c2 = json.loads((reg_exp_dir / "camus_2ch" / "camus_4c_summary.json").read_text(encoding="utf-8"))
    cudc = json.loads((reg_exp_dir / "cardiacudc_eval" / "cardiacudc_metrics.json").read_text(encoding="utf-8"))
    topo = json.loads((reg_exp_dir / "topo_audit" / "topo_audit.json").read_text(encoding="utf-8"))

    ov = summary["overall"]
    by_pt = summary.get("by_pair_type", {})
    tr_c = clin.get("tracking", {})
    ef_c = clin.get("ef_direct_vs_gt_mask", {})
    st_c = stress.get("conditions", {})
    c4_o = c4.get("overall", {})
    c2_o = c2.get("overall", {})
    cu_o = cudc.get("overall", {})
    tp_o = topo.get("overall", {})

    effective_ckpt = str(meta.get("effective_ckpt", spec.ckpt_select))
    params_m = float(meta.get("params_m", summary.get("params_m", 0.0)))
    infer_ms = float(meta.get("infer_ms_pair", summary.get("latency_ms_mean", 0.0)))
    train_sec = float(meta.get("train_sec", summary.get("train_time_sec", 0.0)))
    eval_sec = float(meta.get("eval_sec", 0.0))
    ckpt_pruned = bool(meta.get("prune", {}).get("ckpt_pruned", not spec.keep_checkpoint))

    return {
        "exp_id": spec.exp_id,
        "stage": spec.stage,
        "split": spec.split,
        "supervision": spec.supervision,
        "model_family": spec.model_family,
        "backbone": spec.backbone,
        "model_key": spec.model_key,
        "params_m": round(params_m, 4),
        "infer_ms_pair": round(infer_ms, 3),
        "ckpt_used": effective_ckpt,
        "dice_before": round(_m(ov, "dice_before"), 6),
        "dice_after": round(_m(ov, "dice_after"), 6),
        "delta_dice": round(_m(ov, "delta_dice"), 6),
        "dice_lv": round(_m(ov, "dice_c1_after"), 6),
        "dice_myo": round(_m(ov, "dice_c2_after"), 6),
        "dice_ed_to_es": round(_m(by_pt.get("ed_to_es", {}), "dice_after"), 6),
        "dice_es_to_ed": round(_m(by_pt.get("es_to_ed", {}), "dice_after"), 6),
        "dice_ed_to_mid": round(_m(by_pt.get("ed_to_mid", {}), "dice_after"), 6),
        "dice_mid_to_es": round(_m(by_pt.get("mid_to_es", {}), "dice_after"), 6),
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
        "final_ep_dice_after": round(_m(ov, "dice_after"), 6),
        "final_ep_fold_pct_heart": round(_m(ov, "fold_ratio_heart") * 100.0, 5),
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
        "free_f_gb": round(work_free_gb, 2),
        "free_c_gb": round(drive_free_gb, 2),
        "timestamp": str(meta.get("completed_at", dt.datetime.now().isoformat(timespec="seconds"))),
        "notes": spec.notes,
    }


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


# =============================================================================
# Single-Experiment Worker Execution (`--single_exp <exp_id>`)
# =============================================================================
def run_single_experiment(
    spec: RouteBSpec,
    work_root: Path,
    data_root: Path,
    latency_isolated: bool,
) -> None:
    if spec.lambda_dice <= 0.0 and spec.train_sim_roi not in ("sector", "none"):
        raise ValueError(f"Track A purity violation in {spec.exp_id}: train_sim_roi={spec.train_sim_roi}")

    effective_ckpt = f"ep{spec.epochs:04d}.pth.tar"
    tmp_root = work_root / "_tmp_ckpt"
    tmp_exp_dir = tmp_root / spec.exp_id
    reg_root = work_root / "results_local"
    reg_exp_dir = reg_root / spec.exp_id
    env = build_worker_env(work_root)

    if tmp_exp_dir.exists():
        shutil.rmtree(tmp_exp_dir, ignore_errors=True)
    if reg_exp_dir.exists():
        shutil.rmtree(reg_exp_dir, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    reg_exp_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    print("\n" + "=" * 84, flush=True)
    print(f"[WORKER START] {spec.exp_id} | block={spec.block} | seed={spec.seed} | keep={spec.keep_checkpoint} | gpu={gpu_name}", flush=True)
    print("=" * 84, flush=True)

    # 1. Train
    train_cmd = build_proposed_train_cmd(spec, tmp_root)
    train_sec = run_subprocess(train_cmd, env=env, log_file=reg_exp_dir / "train_stdout.log")

    # Copy train_logs immediately
    dst_logs = reg_exp_dir / "train_logs"
    dst_logs.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "metrics.csv", "metrics_pair_type.csv", "logfile.log"):
        src = tmp_exp_dir / fn
        if src.exists():
            shutil.copy2(src, dst_logs / fn)

    # 2. Eval (a): TED Canonical 64 pairs
    eval_cmd = build_proposed_eval_cmd(spec, tmp_exp_dir, reg_exp_dir, effective_ckpt)
    eval_sec = run_subprocess(eval_cmd, env=env, log_file=reg_exp_dir / "eval_stdout.log")
    summary = verify_ted_eval_outputs(reg_exp_dir, min_figs=min(4, spec.max_fig))
    params_m = float(summary.get("params_m", 0.0))
    infer_ms_pair = float(summary.get("latency_ms_mean", 0.0))
    infer_ms_std = float(summary.get("latency_ms_std", 0.0))

    # 3. Evals (b)-(g): Clinical, Stress, CAMUS 4CH/2CH, CardiacUDC, 4-Dir Topo Audit BEFORE pruning!
    aux_evals = run_all_auxiliary_evals(spec, data_root, tmp_exp_dir, reg_exp_dir, effective_ckpt, env)

    # 4. Retain ONLY rb_v01, rb_v02, rb_v04 ep0020.pth.tar; prune ALL others immediately!
    prune_info = prune_or_archive_checkpoints(tmp_exp_dir, reg_exp_dir, spec.keep_checkpoint, effective_ckpt)

    # 5. Enrich summary.json + write run_meta.json + DONE.ok
    summary.update({
        "exp_id": spec.exp_id,
        "table_id": spec.stage,
        "track": "unsup",
        "method_name": spec.model_family,
        "method_family": spec.model_family,
        "fold": spec.split,
        "seed": spec.seed,
        "lambda_dice": spec.lambda_dice,
        "train_sim_roi": spec.train_sim_roi,
        "ckpt_selection": "last_epoch",
        "ckpt_used": effective_ckpt,
        "params_m": params_m,
        "latency_ms_mean": infer_ms_pair,
        "latency_ms_std": infer_ms_std,
        "latency_profiled_isolated": bool(latency_isolated),
        "train_time_sec": round(train_sec, 2),
        "checkpoint_pruned": bool(prune_info["ckpt_pruned"]),
        "execution_host": "google_colab",
        "gpu_name": gpu_name,
    })
    (reg_exp_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    work_free_gb = round(shutil.disk_usage(str(work_root)).free / (1024 ** 3), 2)
    completed_at = dt.datetime.now().isoformat(timespec="seconds")
    meta = {
        "spec": asdict(spec),
        "effective_ckpt": effective_ckpt,
        "ckpt_selection": "last_epoch",
        "params_m": params_m,
        "infer_ms_pair": infer_ms_pair,
        "infer_ms_std": infer_ms_std,
        "latency_profiled_isolated": bool(latency_isolated),
        "train_sec": round(train_sec, 2),
        "eval_sec": round(eval_sec, 2),
        "disk_after_gb": {"work": work_free_gb},
        "prune": prune_info,
        "aux_completed": list(aux_evals.keys()),
        "completed_at": completed_at,
        "execution_host": "google_colab",
        "gpu_name": gpu_name,
    }
    (reg_exp_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify all 7 JSONs before writing DONE.ok!
    for rel in REQUIRED_SEVEN_JSONS:
        p = reg_exp_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            raise ValueError(f"Post-run check FAILED: missing {p}")
        json.loads(p.read_text(encoding="utf-8"))

    (reg_exp_dir / "DONE.ok").write_text(f"VERIFIED {completed_at}\n", encoding="utf-8")
    print(f"[WORKER DONE] {spec.exp_id} | train={train_sec:.1f}s | eval={eval_sec:.1f}s | work_free={work_free_gb:.2f}GB", flush=True)


# =============================================================================
# Crash-Safe Drive Sync, Zip Builder, & GPU Auto-Concurrency
# =============================================================================
def detect_auto_max_parallel() -> Tuple[int, str, float]:
    """GPU-VRAM-aware default concurrency matching #109."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 1, "CPU", 0.0
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        name = props.name
        if vram_gb >= 88.0:
            n = 5  # G4 96 GB Blackwell
        elif vram_gb >= 70.0:
            n = 4  # H100 / A100-80GB
        elif vram_gb >= 36.0:
            n = 3  # A100-40GB
        elif vram_gb >= 20.0:
            n = 2  # L4 24GB
        else:
            n = 1  # T4 16GB or smaller
        return n, name, round(vram_gb, 2)
    except Exception:
        return 1, "Unknown", 0.0


def sync_exp_to_drive_crash_safe(local_exp_dir: Path, drive_exp_dir: Path, keep_checkpoint: bool) -> None:
    """Copy verified exp_dir to Google Drive writing summary.json & DONE.ok STRICTLY LAST."""
    drive_exp_dir.mkdir(parents=True, exist_ok=True)
    deferred = {"summary.json", "DONE.ok"}
    all_files = sorted(p for p in local_exp_dir.rglob("*") if p.is_file())
    for src in all_files:
        if ".pth" in src.name.lower() and not keep_checkpoint:
            raise RuntimeError(f"Refusing to sync forbidden checkpoint to Drive: {src}")
        rel = src.relative_to(local_exp_dir)
        if len(rel.parts) == 1 and rel.name in deferred:
            continue
        dst = drive_exp_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    for name in ("summary.json", "DONE.ok"):
        src = local_exp_dir / name
        if src.exists():
            shutil.copy2(src, drive_exp_dir / name)


def build_final_results_zip(
    all_specs: List[RouteBSpec],
    work_root: Path,
    drive_dir: Path,
    master_csv_path: Path,
) -> Path:
    """Pack all 13 verified dirs + 3 archived checkpoints + CSV into colab_routeB_13runs_results.zip."""
    local_tmp_zip = work_root / "_colab_routeB_13runs_results.tmp.zip"
    if local_tmp_zip.exists():
        local_tmp_zip.unlink()

    out_zip = drive_dir / "colab_routeB_13runs_results.zip"
    n_files = 0
    kept_ckpts: List[str] = []
    with zipfile.ZipFile(local_tmp_zip, "w", allowZip64=True) as zf:
        for sp in all_specs:
            d = drive_dir / sp.exp_id
            if not is_exp_dir_complete(d, sp.keep_checkpoint, sp.ckpt_select):
                raise RuntimeError(f"Cannot build final archive: {sp.exp_id} incomplete at {d}")
            for p in sorted(d.rglob("*")):
                if not p.is_file():
                    continue
                is_pth = ".pth" in p.name.lower()
                if is_pth and not sp.keep_checkpoint:
                    raise RuntimeError(f"Stray checkpoint found on pruned run {sp.exp_id}: {p}")
                arc = f"{sp.exp_id}/{p.relative_to(d).as_posix()}"
                if is_pth:
                    kept_ckpts.append(arc)
                    zf.write(p, arcname=arc, compress_type=zipfile.ZIP_STORED)
                else:
                    zf.write(p, arcname=arc, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
                n_files += 1
        if master_csv_path.exists():
            zf.write(master_csv_path, arcname="master_results_routeB_colab.csv", compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
            n_files += 1

    with zipfile.ZipFile(local_tmp_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"CRC check failed on final results zip: {bad}")

    expected_kept = {f"{sp.exp_id}/checkpoints/{sp.ckpt_select}" for sp in all_specs if sp.keep_checkpoint}
    if set(kept_ckpts) != expected_kept:
        raise RuntimeError(f"Archived checkpoints mismatch: got {kept_ckpts}, expected {sorted(expected_kept)}")

    drive_tmp_zip = drive_dir / ".colab_routeB_13runs_results.zip.tmp"
    shutil.copy2(local_tmp_zip, drive_tmp_zip)
    try:
        os.replace(drive_tmp_zip, out_zip)
    except OSError:
        shutil.copy2(local_tmp_zip, out_zip)
        if drive_tmp_zip.exists():
            drive_tmp_zip.unlink()
    local_tmp_zip.unlink(missing_ok=True)

    sz_mb = out_zip.stat().st_size / (1024 ** 2)
    print(f"\n[FinalZip PASS] {out_zip} | exps=13 | files={n_files} | ckpts={len(kept_ckpts)} | size={sz_mb:.2f} MB", flush=True)
    return out_zip


def _log_indicates_oom(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    txt = log_path.read_text(encoding="utf-8", errors="replace").lower()
    return any(tok in txt for tok in (
        "cuda out of memory", "outofmemoryerror", "cublas_status_alloc_failed", "cuda error: out of memory",
    ))


# =============================================================================
# Parent Multi-Process Coordinator
# =============================================================================
def run_coordinator(args: argparse.Namespace) -> None:
    work_root = Path(args.work_root)
    data_root = Path(args.data_root) if args.data_root else (work_root / "data")
    drive_dir = Path(args.drive_dir)

    if args.setup_manifests and not args.dry_run:
        setup_linux_manifests(work_root, data_root, drive_dir=drive_dir, verify_exists=True)
        if args.setup_only:
            return
    elif not args.dry_run and not (data_root / "TED" / "TED_2D_5fold" / "canonical" / "train_pairs.jsonl").exists():
        # Auto-run manifest setup when canonical pairs not yet materialized
        setup_linux_manifests(work_root, data_root, drive_dir=drive_dir, verify_exists=True)

    all_specs = build_all_routeB_colab_specs(data_root, epochs=args.epochs)
    by_id = {s.exp_id: s for s in all_specs}

    if args.exp_ids:
        selected: List[RouteBSpec] = []
        for eid in args.exp_ids:
            if eid not in by_id:
                raise KeyError(f"Unknown Route B Block 2/3 exp_id '{eid}'. Valid: {list(by_id.keys())}")
            selected.append(by_id[eid])
    elif args.only_block is not None:
        selected = [s for s in all_specs if s.block == args.only_block]
    else:
        selected = list(all_specs)

    # Resolve max_parallel
    if str(args.max_parallel).lower() == "auto":
        max_parallel, gpu_name, vram_gb = detect_auto_max_parallel()
    else:
        max_parallel = max(1, int(args.max_parallel))
        _, gpu_name, vram_gb = detect_auto_max_parallel()

    print("=" * 92)
    print(f"[Route B Colab Orchestrator] GPU={gpu_name} ({vram_gb:.1f} GB) | max_parallel={max_parallel} | selected={len(selected)}/13")
    print(f"  work_root : {work_root}")
    print(f"  data_root : {data_root}")
    print(f"  drive_dir : {drive_dir}")
    print("=" * 92)

    if args.dry_run:
        tmp_root = work_root / "_tmp_ckpt"
        for i, sp in enumerate(selected, start=1):
            cmd = build_proposed_train_cmd(sp, tmp_root)
            print(f"\n[{i:02d}/{len(selected):02d}] {sp.exp_id} | block={sp.block} | seed={sp.seed} | keep={sp.keep_checkpoint}")
            print(f"  train_cmd: {' '.join(cmd)}")
            print(f"  evals    : TED(64) + Clinical(16) + Stress(5x64) + CAMUS4CH(200) + CAMUS2CH(200) + CardiacUDC(568) + Topo4D(64)")
        print(f"\n[DRY-RUN COMPLETE] {len(selected)} specs verified (0 files modified, 0 training launched).")
        return

    drive_dir.mkdir(parents=True, exist_ok=True)
    local_reg_root = work_root / "results_local"
    logs_dir = work_root / "logs"
    local_reg_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    master_csv_path = drive_dir / "master_results_routeB_colab.csv"

    def _free_gb() -> Tuple[float, float]:
        w_gb = shutil.disk_usage(str(work_root)).free / (1024 ** 3)
        d_gb = shutil.disk_usage(str(drive_dir)).free / (1024 ** 3)
        return round(w_gb, 2), round(d_gb, 2)

    # Pre-scan already completed runs (on Drive or local_reg_root)
    pending: List[RouteBSpec] = []
    done_ids: set = set()
    for sp in selected:
        d_drive = drive_dir / sp.exp_id
        d_local = local_reg_root / sp.exp_id
        if not args.force and is_exp_dir_complete(d_drive, sp.keep_checkpoint, sp.ckpt_select):
            print(f"[SKIP] {sp.exp_id} already verified on Drive.")
            w_gb, d_gb = _free_gb()
            upsert_master_csv(extract_master_row_from_dir(sp, d_drive, w_gb, d_gb), master_csv_path)
            done_ids.add(sp.exp_id)
        elif not args.force and is_exp_dir_complete(d_local, sp.keep_checkpoint, sp.ckpt_select):
            print(f"[MIRROR] {sp.exp_id} verified locally -> syncing to Drive...")
            sync_exp_to_drive_crash_safe(d_local, d_drive, sp.keep_checkpoint)
            w_gb, d_gb = _free_gb()
            upsert_master_csv(extract_master_row_from_dir(sp, d_drive, w_gb, d_gb), master_csv_path)
            done_ids.add(sp.exp_id)
        else:
            pending.append(sp)

    total_target = len(selected)
    t_start_all = time.time()
    finished_this_session = 0
    oom_retry_queue: List[RouteBSpec] = []
    failed_permanent: List[Tuple[str, str]] = []

    def _spawn_worker(sp: RouteBSpec, cur_parallel: int) -> Tuple[subprocess.Popen, Path, Any]:
        log_path = logs_dir / f"{sp.exp_id}.log"
        lf = open(log_path, "w", encoding="utf-8")
        cmd = [
            sys.executable, "-u", str(SCRIPT_PATH),
            "--single_exp", sp.exp_id,
            "--work_root", str(work_root),
            "--data_root", str(data_root),
            "--drive_dir", str(drive_dir),
            "--epochs", str(args.epochs),
        ]
        if cur_parallel == 1:
            cmd.append("--latency_isolated")
        print(f"[LAUNCH] {sp.exp_id} (block={sp.block}, seed={sp.seed}, keep={sp.keep_checkpoint}) -> log: {log_path}", flush=True)
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=build_worker_env(work_root), stdout=lf, stderr=subprocess.STDOUT)
        return proc, log_path, lf

    def _on_worker_success(sp: RouteBSpec) -> None:
        nonlocal finished_this_session
        d_local = local_reg_root / sp.exp_id
        d_drive = drive_dir / sp.exp_id
        if not is_exp_dir_complete(d_local, sp.keep_checkpoint, sp.ckpt_select):
            raise RuntimeError(f"Worker exited 0 but outputs incomplete for {sp.exp_id}")
        sync_exp_to_drive_crash_safe(d_local, d_drive, sp.keep_checkpoint)
        w_gb, d_gb = _free_gb()
        row = extract_master_row_from_dir(sp, d_drive, w_gb, d_gb)
        upsert_master_csv(row, master_csv_path)
        done_ids.add(sp.exp_id)
        finished_this_session += 1
        elapsed_m = (time.time() - t_start_all) / 60.0
        rem = total_target - len(done_ids)
        eta_m = (elapsed_m / finished_this_session) * rem if finished_this_session > 0 else 0.0
        print(
            f"[{len(done_ids):02d}/{total_target:02d} DONE | elapsed {elapsed_m:.1f}m | ETA {eta_m:.1f}m] "
            f"{sp.exp_id} | Dice={row['dice_after']:.4f} | ED->ES={row['dice_ed_to_es']:.4f} | "
            f"EF_MAE={row['ef_mae_mask']} | CUDC4={row['cardiacudc_4ch']} | Fold4d={row['topo_fold4d_heart_pct']}% | "
            f"keep={sp.keep_checkpoint}",
            flush=True,
        )

    def _run_pool(queue: List[RouteBSpec], concurrency: int, allow_oom_defer: bool) -> None:
        active: Dict[str, Tuple[RouteBSpec, subprocess.Popen, Path, Any]] = {}
        q = list(queue)
        while q or active:
            while q and len(active) < concurrency:
                sp = q.pop(0)
                proc, lp, lf = _spawn_worker(sp, concurrency)
                active[sp.exp_id] = (sp, proc, lp, lf)
            time.sleep(3.0)
            for eid in list(active.keys()):
                sp, proc, lp, lf = active[eid]
                rc = proc.poll()
                if rc is None:
                    continue
                lf.close()
                del active[eid]
                if rc == 0:
                    _on_worker_success(sp)
                elif allow_oom_defer and concurrency > 1 and _log_indicates_oom(lp):
                    print(f"[OOM-RETRY] {eid} hit CUDA OOM under max_parallel={concurrency}; deferring for serial retry!", flush=True)
                    shutil.rmtree(work_root / "_tmp_ckpt" / eid, ignore_errors=True)
                    shutil.rmtree(local_reg_root / eid, ignore_errors=True)
                    oom_retry_queue.append(sp)
                else:
                    tail = ""
                    if lp.exists():
                        tail = "\n".join(lp.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
                    print(f"[FAIL] {eid} exited rc={rc}. Last 20 lines of {lp}:\n{tail}", flush=True)
                    failed_permanent.append((eid, f"rc={rc} (see {lp})"))

    if pending:
        _run_pool(pending, concurrency=max_parallel, allow_oom_defer=True)

    # Automatic single serial retry for any OOM-deferred runs
    if oom_retry_queue:
        print(f"\n[OOM-SERIAL-PASS] Retrying {len(oom_retry_queue)} OOM-deferred run(s) serially (max_parallel=1)...", flush=True)
        _run_pool(oom_retry_queue, concurrency=1, allow_oom_defer=False)

    if failed_permanent:
        raise RuntimeError(f"Route B Colab run had {len(failed_permanent)} permanent failure(s): {failed_permanent}")

    # Check if ALL 13 runs are complete on Drive -> build final archive & print loud disconnect banner!
    all_13_done = all(is_exp_dir_complete(drive_dir / s.exp_id, s.keep_checkpoint, s.ckpt_select) for s in all_specs)
    if all_13_done:
        final_zip = build_final_results_zip(all_specs, work_root, drive_dir, master_csv_path)
        total_min = (time.time() - t_start_all) / 60.0
        print("\n" + "#" * 92)
        print("#  ALL 13/13 ROUTE B BLOCK 2+3 RUNS COMPLETE, VERIFIED & ARCHIVED ON GOOGLE DRIVE!        #")
        print(f"#  Results Zip : {final_zip}")
        print(f"#  Master CSV  : {master_csv_path}")
        print(f"#  3 Kept Ckpts: rb_v01_v31_seed42_ckpt, rb_v02_v31_vel_only_sigma25, rb_v04_v31_nocorr   #")
        print(f"#  Session Time: {total_min:.1f} min                                                              #")
        print("#  >>> ACTION REQUIRED: DISCONNECT & DELETE COLAB RUNTIME NOW TO SAVE COMPUTE UNITS! <<<  #")
        print("#" * 92 + "\n", flush=True)
    else:
        n_complete_all = sum(1 for s in all_specs if is_exp_dir_complete(drive_dir / s.exp_id, s.keep_checkpoint, s.ckpt_select))
        print(f"\n[Partial Session Complete] {n_complete_all}/13 total Route B runs complete on Drive ({drive_dir}).", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Colab G4/A100/H100 Multi-Process Route B Block 2+3 Orchestrator (13 Runs)")
    p.add_argument("--work_root", type=str, default="/content/tm4heart" if os.name != "nt" else r"F:\tmp\colab_routeB_work",
                   help="Fast local SSD working directory")
    p.add_argument("--data_root", type=str, default=None,
                   help="Dataset root containing TED/TED_2D_5fold, CAMUS_test, CardiacUDC_ext (default: <work_root>/data)")
    p.add_argument("--drive_dir", type=str, default="/content/drive/MyDrive/tm4heart_routeB_results" if os.name != "nt" else r"F:\tmp\colab_routeB_drive",
                   help="Persistent Google Drive results directory")
    p.add_argument("--max_parallel", type=str, default="auto",
                   help="'auto' (G4:5, H100/A100-80:4, A100-40:3, L4:2, T4:1) or integer >= 1")
    p.add_argument("--only_block", type=int, default=None, choices=[2, 3],
                   help="Run only Block 2 (4 runs) or Block 3 (9 runs)")
    p.add_argument("--exp_ids", type=str, nargs="*", default=None,
                   help="Run only specific exp_id(s) from rb_v01..rb_v13")
    p.add_argument("--epochs", type=int, default=20, help="Locked protocol epochs (default 20)")
    p.add_argument("--setup_manifests", action="store_true",
                   help="Rewrite Windows JSONL paths & materialize canonical/{train,val,test}_pairs.jsonl before running")
    p.add_argument("--setup_only", action="store_true", help="Exit immediately after --setup_manifests")
    p.add_argument("--force", action="store_true", help="Re-run even if DONE.ok exists on Drive")
    p.add_argument("--dry_run", action="store_true", help="Print exact 13-run plan without executing")
    # Internal single-worker mode spawned by parent coordinator
    p.add_argument("--single_exp", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--latency_isolated", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.single_exp:
        work_root = Path(args.work_root)
        data_root = Path(args.data_root) if args.data_root else (work_root / "data")
        specs = {s.exp_id: s for s in build_all_routeB_colab_specs(data_root, epochs=args.epochs)}
        if args.single_exp not in specs:
            raise KeyError(f"Unknown --single_exp '{args.single_exp}'")
        run_single_experiment(
            spec=specs[args.single_exp],
            work_root=work_root,
            data_root=data_root,
            latency_isolated=bool(args.latency_isolated),
        )
        return
    run_coordinator(args)


if __name__ == "__main__":
    main()
