"""
Safe Local Merge-Back & Adversarial Integrity Validator for Colab Route B (13 Runs)
===================================================================================
Safely validates and merges `colab_routeB_13runs_results.zip` (or an unpacked directory)
into local `paper_benchmark/results_registry/` and upserts `master_results.csv`.

Hard Guarantees:
  1. ZERO writes to `C:\\` (all temp extraction strictly under `F:\\tmp\\routeB_merge_tmp`).
  2. Strict allow-list: ONLY accepts the exact 13 Route B Block 2+3 `exp_id`s (`rb_v01`..`rb_v13`).
  3. ZERO overwrite of any existing local `results_registry/<exp_id>/` or any existing row in
     `master_results.csv` (protects all 80+ completed Stage 0/1/2/3/4 + Route B Block 1 runs!).
  4. Validates 13/13 `DONE.ok`, all 7 JSONs, exact CSV row/patient counts, 0 NaNs/Infs, locked
     protocol config (`epochs=20, bs=16, lr=2e-4, lambda_dice=0.0, roi=sector, ep0020.pth.tar`,
     exact seed 42/123/2025), and exact 3 archived checkpoints (`rb_v01`, `rb_v02`, `rb_v04`) with
     0 stray `.pth*` on the other 10 runs!
  5. Recomputes exact 61-column `master_results.csv` rows directly from the verified JSONs and
     writes a timestamped backup of `master_results.csv` before atomic upsert.

Usage:
  F:\\conda_envs\\312base\\python.exe paper_benchmark\\colab_handoff_routeB\\merge_routeB_colab_results.py --source F:\\Project\\TransMorph\\colab_package\\colab_routeB_13runs_results.zip --dry_run
  F:\\conda_envs\\312base\\python.exe paper_benchmark\\colab_handoff_routeB\\merge_routeB_colab_results.py --source F:\\Project\\TransMorph\\colab_package\\colab_routeB_13runs_results.zip
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Hard Disk Guard: ZERO writes to C:\ on Windows
if os.name == "nt":
    for _k, _v in [
        ("PIP_CACHE_DIR", r"F:\pip_cache"),
        ("TEMP", r"F:\tmp"),
        ("TMP", r"F:\tmp"),
        ("MPLCONFIGDIR", r"F:\tmp\matplotlib"),
    ]:
        os.environ[_k] = _v
        os.makedirs(_v, exist_ok=True)

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]  # .../RaFD/TransMorph2D
DEFAULT_REGISTRY = REPO_ROOT / "paper_benchmark" / "results_registry"
DEFAULT_SOURCES = [
    Path(r"F:\Project\TransMorph\colab_package\colab_routeB_13runs_results.zip"),
    Path(r"F:\Project\TransMorph\colab_routeB_13runs_results.zip"),
]

# Exact expected 13 Route B Block 2 + Block 3 exp_ids & expected seeds/retention
EXPECTED_ROUTEB_13: Dict[str, Dict[str, Any]] = {
    "rb_v01_v31_seed42_ckpt":         {"block": 2, "stage": "routeB_b2", "seed": 42,   "keep_ckpt": True},
    "rb_v02_v31_vel_only_sigma25":    {"block": 2, "stage": "routeB_b2", "seed": 42,   "keep_ckpt": True},
    "rb_v03_v31_raw_ssim":            {"block": 2, "stage": "routeB_b2", "seed": 42,   "keep_ckpt": False},
    "rb_v04_v31_nocorr":              {"block": 2, "stage": "routeB_b2", "seed": 42,   "keep_ckpt": True},
    "rb_v05_v31_notrans":             {"block": 3, "stage": "routeB_b3", "seed": 42,   "keep_ckpt": False},
    "rb_v06_v31_extra_pairs_matched": {"block": 3, "stage": "routeB_b3", "seed": 42,   "keep_ckpt": False},
    "rb_v07_v31_ema_teacher":         {"block": 3, "stage": "routeB_b3", "seed": 42,   "keep_ckpt": False},
    "rb_v08_v31_nodetach":            {"block": 3, "stage": "routeB_b3", "seed": 42,   "keep_ckpt": False},
    "rb_v09_v31_nosvf":               {"block": 3, "stage": "routeB_b3", "seed": 42,   "keep_ckpt": False},
    "rb_v10_v31_sigma10":             {"block": 3, "stage": "routeB_b3", "seed": 42,   "keep_ckpt": False},
    "rb_v11_v31_sigma35":             {"block": 3, "stage": "routeB_b3", "seed": 42,   "keep_ckpt": False},
    "rb_v12_v31_seed123":             {"block": 3, "stage": "routeB_b3", "seed": 123,  "keep_ckpt": False},
    "rb_v13_v31_seed2025":            {"block": 3, "stage": "routeB_b3", "seed": 2025, "keep_ckpt": False},
}

REQUIRED_SEVEN_JSONS = [
    "summary.json",
    "clinical_metrics.json",
    "stress_test.json",
    "camus_4ch/camus_4c_summary.json",
    "camus_2ch/camus_4c_summary.json",
    "cardiacudc_eval/cardiacudc_metrics.json",
    "topo_audit/topo_audit.json",
]

REQUIRED_CSV_ROW_COUNTS = [
    ("case_metrics.csv", 64),
    ("clinical_cases.csv", 16),
    ("camus_4ch/camus_4c_cases.csv", 200),
    ("camus_2ch/camus_4c_cases.csv", 200),
    # Raw upstream evaluation preserves all 284 published CardiacUDC videos (568 pairs);
    # `compile_routeB_tables.py` deterministically filters upstream bitwise-duplicate
    # `Site_R_126/patient-90-4` to yield the strictly deduplicated N=283 (566 pairs) publication cohort.
    ("cardiacudc_eval/cardiacudc_cases.csv", 568),
    ("topo_audit/topo_audit_cases.csv", 64),
]

REQUIRED_FINITE_TED_KEYS = [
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
    "cardiacudc_4ch", "cardiacudc_lv", "cardiacudc_unseen3ch", "cardiacudc_fold4d_pct", "cardiacudc_fac_mae",
    "topo_fold4d_heart_pct", "topo_analytic_inv_px",
    "train_sec", "eval_sec", "ckpt_pruned", "free_f_gb", "free_c_gb",
    "timestamp", "notes",
]


def _m(bundle: Dict[str, Any], key: str, default: float = float("nan")) -> float:
    entry = bundle.get(key)
    return float(entry["mean"]) if isinstance(entry, dict) and "mean" in entry else default


def _opt_round(val: Any, digits: int = 4) -> Any:
    if val is None or val == "":
        return ""
    try:
        fv = float(val)
        return "" if (math.isnan(fv) or math.isinf(fv)) else round(fv, digits)
    except (TypeError, ValueError):
        return ""


def _is_finite(val: Any) -> bool:
    try:
        fv = float(val)
        return not (math.isnan(fv) or math.isinf(fv))
    except (TypeError, ValueError):
        return False


def validate_routeB_exp_dir(exp_dir: Path, exp_id: str) -> Tuple[List[str], Dict[str, Any]]:
    """Adversarial integrity check on one incoming Route B exp_id directory."""
    errs: List[str] = []
    spec_ref = EXPECTED_ROUTEB_13[exp_id]

    if not (exp_dir / "DONE.ok").exists():
        errs.append("Missing DONE.ok")
    for fn in ("summary_metrics.csv", "summary_by_pair_type.csv", "summary_by_quality.csv", "run_meta.json", "train_logs/config.json"):
        if not (exp_dir / fn).exists():
            errs.append(f"Missing {fn}")

    loaded: Dict[str, Any] = {}
    for rel in REQUIRED_SEVEN_JSONS:
        p = exp_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            errs.append(f"Missing/empty JSON: {rel}")
            continue
        try:
            loaded[rel] = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            errs.append(f"Corrupt JSON {rel}: {e}")

    for rel, expected_rows in REQUIRED_CSV_ROW_COUNTS:
        p = exp_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            errs.append(f"Missing/empty CSV: {rel}")
            continue
        with open(p, "r", encoding="utf-8", newline="") as f:
            n_rows = max(0, sum(1 for _ in csv.reader(f)) - 1)
        if n_rows != expected_rows:
            # Note: CardiacUDC raw eval retains all 284 videos (568 rows); deduplication to N=283
            # (excluding upstream duplicate Site_R_126/patient-90-4) occurs in compile_routeB_tables.py.
            errs.append(f"CSV {rel} has {n_rows} rows != expected {expected_rows}")

    fig_dir = exp_dir / "figures"
    pngs = [p for p in fig_dir.glob("*.png") if p.stat().st_size > 1024] if fig_dir.exists() else []
    if len(pngs) < 4:
        errs.append(f"Expected >= 4 valid PNGs in figures/, found {len(pngs)}")

    # Checkpoint policy check
    pths = sorted(p.relative_to(exp_dir).as_posix() for p in exp_dir.rglob("*.pth*"))
    if spec_ref["keep_ckpt"]:
        expected_p = "checkpoints/ep0020.pth.tar"
        if pths != [expected_p]:
            errs.append(f"Checkpoint mismatch for retained run: found {pths}, expected [{expected_p}]")
        elif (exp_dir / expected_p).stat().st_size < 1024 * 1024:
            errs.append(f"Retained checkpoint too small: {(exp_dir / expected_p).stat().st_size} bytes")
    else:
        if pths:
            errs.append(f"Stray checkpoint(s) on pruned run: {pths}")

    # Locked protocol config truth check
    cfg_path = exp_dir / "train_logs" / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if int(cfg.get("epochs", -1)) != 20:
                errs.append(f"config.epochs={cfg.get('epochs')} != 20")
            if int(cfg.get("batch_size", -1)) != 16:
                errs.append(f"config.batch_size={cfg.get('batch_size')} != 16")
            if abs(float(cfg.get("lr", -1.0)) - 2e-4) > 1e-9:
                errs.append(f"config.lr={cfg.get('lr')} != 2e-4")
            if float(cfg.get("lambda_dice", -1.0)) != 0.0:
                errs.append(f"Track A purity violation: config.lambda_dice={cfg.get('lambda_dice')}")
            if str(cfg.get("train_sim_roi", "")) not in ("sector", "none"):
                errs.append(f"Track A purity violation: config.train_sim_roi={cfg.get('train_sim_roi')}")
            if int(cfg.get("seed", -1)) != int(spec_ref["seed"]):
                errs.append(f"config.seed={cfg.get('seed')} != expected {spec_ref['seed']}")
        except Exception as e:
            errs.append(f"Failed parsing train_logs/config.json: {e}")
    else:
        errs.append("Missing authoritative train_logs/config.json")

    # Metric finiteness checks across all 7 JSONs
    if "summary.json" in loaded:
        s = loaded["summary.json"]
        if str(s.get("ckpt_used", "")) != "ep0020.pth.tar":
            errs.append(f"summary.ckpt_used={s.get('ckpt_used')} != ep0020.pth.tar")
        ov = s.get("overall", {})
        for k in REQUIRED_FINITE_TED_KEYS:
            if not _is_finite(_m(ov, k)):
                errs.append(f"Non-finite/missing summary.overall[{k}]")
    if "clinical_metrics.json" in loaded:
        tr = loaded["clinical_metrics.json"].get("tracking", {})
        ef = loaded["clinical_metrics.json"].get("ef_direct_vs_gt_mask", {})
        for lbl, v in [
            ("clinical.es_prop_dice", _m(tr, "es_prop_dice")),
            ("clinical.cycle_mean_dice", _m(tr, "cycle_mean_dice")),
            ("clinical.closure_drift_mm", _m(tr, "closure_drift_mm")),
            ("clinical.ef_mae", ef.get("mae")),
        ]:
            if not _is_finite(v):
                errs.append(f"Non-finite/missing {lbl}")
    if "stress_test.json" in loaded:
        conds = loaded["stress_test.json"].get("conditions", {})
        for ck in ("speckle_0.00", "speckle_0.15", "speckle_0.30", "speckle_0.45", "shadow_gain"):
            if not _is_finite(conds.get(ck, {}).get("dice_mean")):
                errs.append(f"Non-finite/missing stress.conditions[{ck}].dice_mean")
    for tag_rel in ("camus_4ch/camus_4c_summary.json", "camus_2ch/camus_4c_summary.json"):
        if tag_rel in loaded:
            co = loaded[tag_rel].get("overall", {})
            if not _is_finite(_m(co, "dice_lv_myo_after")) or not _is_finite(_m(co, "dice_la_after")):
                errs.append(f"Non-finite/missing CAMUS metrics in {tag_rel}")
    if "cardiacudc_eval/cardiacudc_metrics.json" in loaded:
        cu = loaded["cardiacudc_eval/cardiacudc_metrics.json"].get("overall", {})
        for ck in ("dice_4ch_after", "dice_lv_after", "dice_unseen_3ch_after", "fold_pct_heart_4dir"):
            if not _is_finite(_m(cu, ck)):
                errs.append(f"Non-finite/missing cardiacudc.overall[{ck}]")
        if not _is_finite(cu.get("lv_fac_mae_vs_gt")):
            errs.append("Non-finite/missing cardiacudc.overall[lv_fac_mae_vs_gt]")
    if "topo_audit/topo_audit.json" in loaded:
        to = loaded["topo_audit/topo_audit.json"].get("overall", {})
        if not _is_finite(_m(to, "fold_pct_heart_4dir")):
            errs.append("Non-finite/missing topo_audit.overall[fold_pct_heart_4dir]")

    return errs, loaded


def build_master_row(exp_id: str, exp_dir: Path, loaded: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute exact 61-column master_results.csv row directly from verified JSONs."""
    spec_ref = EXPECTED_ROUTEB_13[exp_id]
    summary = loaded["summary.json"]
    meta = json.loads((exp_dir / "run_meta.json").read_text(encoding="utf-8"))
    clin = loaded["clinical_metrics.json"]
    stress = loaded["stress_test.json"]
    c4 = loaded["camus_4ch/camus_4c_summary.json"]
    c2 = loaded["camus_2ch/camus_4c_summary.json"]
    cudc = loaded["cardiacudc_eval/cardiacudc_metrics.json"]
    topo = loaded["topo_audit/topo_audit.json"]

    ov = summary["overall"]
    by_pt = summary.get("by_pair_type", {})
    tr_c = clin.get("tracking", {})
    ef_c = clin.get("ef_direct_vs_gt_mask", {})
    st_c = stress.get("conditions", {})
    c4_o = c4.get("overall", {})
    c2_o = c2.get("overall", {})
    cu_o = cudc.get("overall", {})
    tp_o = topo.get("overall", {})

    f_free = round(shutil.disk_usage("F:\\").free / (1024 ** 3), 2) if os.name == "nt" else 0.0
    c_free = round(shutil.disk_usage("C:\\").free / (1024 ** 3), 2) if os.name == "nt" else 0.0

    spec_dict = meta.get("spec", {})
    return {
        "exp_id": exp_id,
        "stage": str(spec_dict.get("stage", spec_ref["stage"])),
        "split": str(spec_dict.get("split", "canonical")),
        "supervision": str(spec_dict.get("supervision", "unsupervised")),
        "model_family": str(spec_dict.get("model_family", summary.get("method_family", exp_id))),
        "backbone": str(spec_dict.get("backbone", "proposed")),
        "model_key": str(spec_dict.get("model_key", "SpeckleCycleDiff")),
        "params_m": round(float(meta.get("params_m", summary.get("params_m", 0.0))), 4),
        "infer_ms_pair": round(float(meta.get("infer_ms_pair", summary.get("latency_ms_mean", 0.0))), 3),
        "ckpt_used": str(summary.get("ckpt_used", "ep0020.pth.tar")),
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
        "es_prop_dice": _opt_round(_m(tr_c, "es_prop_dice"), 4),
        "cycle_mean_dice": _opt_round(_m(tr_c, "cycle_mean_dice"), 4),
        "closure_drift_mm": _opt_round(_m(tr_c, "closure_drift_mm"), 3),
        "ef_mae_mask": _opt_round(ef_c.get("mae"), 3),
        "ef_pearson_r": _opt_round(ef_c.get("pearson_r"), 4),
        "stress_s030_dice": _opt_round(st_c.get("speckle_0.30", {}).get("dice_mean"), 4),
        "stress_shadow_dice": _opt_round(st_c.get("shadow_gain", {}).get("dice_mean"), 4),
        "camus4c_lv_myo": _opt_round(_m(c4_o, "dice_lv_myo_after"), 4),
        "camus4c_la": _opt_round(_m(c4_o, "dice_la_after"), 4),
        "camus2c_lv_myo": _opt_round(_m(c2_o, "dice_lv_myo_after"), 4),
        "camus2c_la": _opt_round(_m(c2_o, "dice_la_after"), 4),
        "cardiacudc_4ch": _opt_round(_m(cu_o, "dice_4ch_after"), 4),
        "cardiacudc_lv": _opt_round(_m(cu_o, "dice_lv_after"), 4),
        "cardiacudc_unseen3ch": _opt_round(_m(cu_o, "dice_unseen_3ch_after"), 4),
        "cardiacudc_fold4d_pct": _opt_round(_m(cu_o, "fold_pct_heart_4dir"), 4),
        "cardiacudc_fac_mae": _opt_round(cu_o.get("lv_fac_mae_vs_gt"), 3),
        "topo_fold4d_heart_pct": _opt_round(_m(tp_o, "fold_pct_heart_4dir"), 4),
        "topo_analytic_inv_px": _opt_round(_m(tp_o, "analytic_inv_res_heart_px"), 4),
        "train_sec": round(float(meta.get("train_sec", 0.0)), 1),
        "eval_sec": round(float(meta.get("eval_sec", 0.0)), 1),
        "ckpt_pruned": (not spec_ref["keep_ckpt"]),
        "free_f_gb": f_free,
        "free_c_gb": c_free,
        "timestamp": str(meta.get("completed_at", dt.datetime.now().isoformat(timespec="seconds"))),
        "notes": str(spec_dict.get("notes", "")),
    }


def upsert_master_csv_preserving_existing(new_rows: Dict[str, Dict[str, Any]], master_csv: Path, allow_overwrite_rb: bool) -> Tuple[int, int]:
    """Upsert ONLY validated rb_v01..rb_v13 rows while preserving every existing local row untouched."""
    existing_rows: List[Dict[str, Any]] = []
    existing_ids: set = set()
    if master_csv.exists():
        with open(master_csv, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                eid = r.get("exp_id", "")
                if eid in new_rows and not allow_overwrite_rb:
                    raise RuntimeError(f"Refusing to overwrite existing master_results.csv row '{eid}'!")
                if eid in new_rows and allow_overwrite_rb:
                    existing_rows.append({k: new_rows[eid].get(k, "") for k in MASTER_CSV_FIELDS})
                else:
                    existing_rows.append({k: r.get(k, "") for k in MASTER_CSV_FIELDS})
                existing_ids.add(eid)

    added = 0
    for eid in EXPECTED_ROUTEB_13:
        if eid in new_rows and eid not in existing_ids:
            existing_rows.append({k: new_rows[eid].get(k, "") for k in MASTER_CSV_FIELDS})
            added += 1

    # Timestamped backup before atomic replace
    if master_csv.exists():
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        bak = master_csv.with_name(f"master_results.csv.bak_{ts}")
        shutil.copy2(master_csv, bak)
        print(f"[Backup] Saved pre-merge snapshot -> {bak}")

    tmp_csv = master_csv.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MASTER_CSV_FIELDS)
        w.writeheader()
        w.writerows(existing_rows)
    os.replace(tmp_csv, master_csv)
    return len(existing_rows), added


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Safe Local Merge-Back & Validator for Colab Route B Block 2+3 (13 Runs)")
    p.add_argument("--source", type=str, default=None,
                   help="Path to colab_routeB_13runs_results.zip or unpacked folder")
    p.add_argument("--registry_dir", type=str, default=str(DEFAULT_REGISTRY),
                   help="Local results_registry directory (default: paper_benchmark/results_registry)")
    p.add_argument("--master_csv", type=str, default=None,
                   help="Local master_results.csv path (default: <registry_dir>/master_results.csv)")
    p.add_argument("--dry_run", action="store_true",
                   help="Run full validation without modifying results_registry/ or master_results.csv")
    p.add_argument("--allow_partial", action="store_true",
                   help="Allow validating/merging fewer than 13 runs (default strictly requires 13/13)")
    p.add_argument("--force_overwrite_routeB", action="store_true",
                   help="Allow overwriting existing rb_v01..rb_v13 dirs ONLY (NEVER touches other local runs)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    src = Path(args.source) if args.source else next((p for p in DEFAULT_SOURCES if p.exists()), None)
    if src is None or not src.exists():
        raise FileNotFoundError(
            "Colab Route B results archive not found. Pass --source <path/to/colab_routeB_13runs_results.zip>"
        )

    registry_dir = Path(args.registry_dir)
    master_csv = Path(args.master_csv) if args.master_csv else (registry_dir / "master_results.csv")
    tmp_extract: Optional[Path] = None

    try:
        if src.is_file() and src.suffix.lower() == ".zip":
            tmp_base = Path(r"F:\tmp") if os.name == "nt" else Path("/tmp")
            tmp_extract = tmp_base / f"routeB_merge_tmp_{os.getpid()}"
            if tmp_extract.exists():
                shutil.rmtree(tmp_extract)
            tmp_extract.mkdir(parents=True, exist_ok=True)
            print(f"[Unzip] Verifying CRC & extracting {src} -> {tmp_extract} ...")
            with zipfile.ZipFile(src, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise RuntimeError(f"Zip CRC error on entry: {bad}")
                zf.extractall(tmp_extract)
            src_root = tmp_extract
        elif src.is_dir():
            src_root = src
        else:
            raise ValueError(f"Unsupported --source path: {src}")

        # Discover incoming exp_id dirs
        incoming_dirs = {
            d.name: d for d in sorted(src_root.iterdir())
            if d.is_dir() and not d.name.startswith(".") and (d / "summary.json").exists()
        }
        unexpected = sorted(set(incoming_dirs.keys()) - set(EXPECTED_ROUTEB_13.keys()))
        if unexpected:
            raise RuntimeError(f"SECURITY GUARD: unexpected exp_id(s) in archive (not in rb_v01..rb_v13): {unexpected}")

        missing = [eid for eid in EXPECTED_ROUTEB_13 if eid not in incoming_dirs]
        if missing and not args.allow_partial:
            raise RuntimeError(f"Incomplete Route B archive: missing {len(missing)}/13 exp_id(s): {missing}")

        print(f"[Validate] Auditing {len(incoming_dirs)}/13 incoming Route B runs...")
        all_errs: Dict[str, List[str]] = {}
        new_rows: Dict[str, Dict[str, Any]] = {}
        kept_ckpts = 0
        for eid in EXPECTED_ROUTEB_13:
            if eid not in incoming_dirs:
                continue
            errs, loaded = validate_routeB_exp_dir(incoming_dirs[eid], eid)
            dst_dir = registry_dir / eid
            if dst_dir.exists() and not args.force_overwrite_routeB:
                errs.append(f"Target already exists in local registry (refusing overwrite): {dst_dir}")
            if errs:
                all_errs[eid] = errs
            else:
                new_rows[eid] = build_master_row(eid, incoming_dirs[eid], loaded)
                if EXPECTED_ROUTEB_13[eid]["keep_ckpt"]:
                    kept_ckpts += 1

        if all_errs:
            print("\n[VALIDATION FAILED]")
            for eid, elist in all_errs.items():
                print(f"  {eid}:")
                for e in elist:
                    print(f"    - {e}")
            raise SystemExit(1)

        # Print crisp summary preview
        print("\n[VALIDATION PASS] All incoming runs passed 7-JSON, CSV, Track-A, and checkpoint audits!")
        print(f"{'exp_id':30s} | {'Dice':6s} | {'ED->ES':6s} | {'EFMAE':5s} | {'CUDC4':6s} | {'Fold4d':6s} | {'AnInv':6s} | {'Ckpt':6s}")
        print("-" * 88)
        for eid in EXPECTED_ROUTEB_13:
            if eid not in new_rows:
                continue
            r = new_rows[eid]
            ck = "KEPT" if EXPECTED_ROUTEB_13[eid]["keep_ckpt"] else "pruned"
            print(
                f"{eid:30s} | {r['dice_after']:6.4f} | {r['dice_ed_to_es']:6.4f} | "
                f"{str(r['ef_mae_mask']):>5s} | {str(r['cardiacudc_4ch']):>6s} | "
                f"{str(r['topo_fold4d_heart_pct']):>6s} | {str(r['topo_analytic_inv_px']):>6s} | {ck:6s}"
            )
        print(f"Archived checkpoints verified: {kept_ckpts}/3 (rb_v01, rb_v02, rb_v04)")

        if args.dry_run:
            print("\n[DRY-RUN COMPLETE] Zero files modified in results_registry/ or master_results.csv.")
            return

        # Live merge: copy each validated dir cleanly & upsert master_results.csv
        registry_dir.mkdir(parents=True, exist_ok=True)
        for eid in EXPECTED_ROUTEB_13:
            if eid not in new_rows:
                continue
            dst_dir = registry_dir / eid
            if dst_dir.exists() and args.force_overwrite_routeB:
                shutil.rmtree(dst_dir)
            shutil.copytree(incoming_dirs[eid], dst_dir)

        total_rows, added = upsert_master_csv_preserving_existing(
            new_rows, master_csv, allow_overwrite_rb=bool(args.force_overwrite_routeB)
        )
        print(f"\n[MERGE COMPLETE] Merged {len(new_rows)} Route B runs -> {registry_dir}")
        print(f"[MASTER CSV] {master_csv} now has {total_rows} total rows (+{added} new; all existing local runs preserved).")
    finally:
        if tmp_extract is not None and tmp_extract.exists():
            shutil.rmtree(tmp_extract, ignore_errors=True)


if __name__ == "__main__":
    main()
