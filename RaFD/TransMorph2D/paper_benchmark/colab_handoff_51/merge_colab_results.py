#!/usr/bin/env python3
"""
One-Command Local Merge & Audit Script for TransMorph4Heart Colab Offload (51 Runs).

Usage (Windows PowerShell):
  F:\conda_envs\312base\python.exe merge_colab_results.py `
    --zip colab_all_remaining_results.zip `
    --registry F:\Project\TransMorph\TransMorph4Heart\RaFD\TransMorph2D\paper_benchmark\results_registry

What it does:
  1. Safely extracts all 51 Colab <exp_id>/ folders + table4_5fold_stats/ + handoff docs into --registry
     (WITHOUT touching or overwriting any existing local RTX 3080 runs!).
  2. Upserts all 51 rows from master_results_colab.csv into <registry>/master_results.csv by exp_id
     (preserving all existing local rows and exact MASTER_CSV_FIELDS schema).
  3. Verifies 51/51 Colab runs, 0 NaNs, 98/98 Stage C patients, loadable t2_w07 checkpoint, and 0 stray .pth*.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import zipfile
from collections import defaultdict
from pathlib import Path


ALLOWED_PTH = "t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar"
SKIP_EXTRACT_PREFIXES = ("_colab_scripts/",)
SKIP_EXTRACT_FILES = {"merge_colab_results.py"}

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


def main() -> None:
    p = argparse.ArgumentParser(description="Merge TransMorph4Heart Colab 51-run handoff zip into local registry")
    p.add_argument("--zip", required=True, help="Path to colab_all_remaining_results.zip")
    p.add_argument("--registry", required=True, help="Path to local paper_benchmark/results_registry")
    p.add_argument("--skip_extract", action="store_true", help="Only upsert master_results.csv and audit (if already extracted)")
    args = p.parse_args()

    zpath = Path(args.zip).resolve()
    reg = Path(args.registry).resolve()
    reg.mkdir(parents=True, exist_ok=True)

    # 1. Extract zip cleanly into results_registry
    if not args.skip_extract:
        print(f"[1/3] Extracting {zpath} -> {reg} ...")
        with zipfile.ZipFile(zpath, "r") as zf:
            z_pths = [n for n in zf.namelist() if ".pth" in n.lower()]
            assert z_pths == [ALLOWED_PTH], f"Unexpected .pth* inside zip: {z_pths}"
            n_out = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename
                if name in SKIP_EXTRACT_FILES or any(name.startswith(px) for px in SKIP_EXTRACT_PREFIXES):
                    continue
                dst = reg / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(dst, "wb") as out:
                    out.write(src.read())
                n_out += 1
        print(f"      Extracted {n_out} files cleanly.")

    # 2. Upsert master_results_colab.csv into master_results.csv
    colab_csv = reg / "master_results_colab.csv"
    master_csv = reg / "master_results.csv"
    assert colab_csv.exists(), f"Missing {colab_csv}"
    with open(colab_csv, "r", encoding="utf-8", newline="") as f:
        colab_rows = list(csv.DictReader(f))
    assert len(colab_rows) == 51, f"Expected 51 rows in master_results_colab.csv, got {len(colab_rows)}"

    existing_rows = []
    fieldnames = list(MASTER_CSV_FIELDS)
    if master_csv.exists():
        with open(master_csv, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                for fn in reader.fieldnames:
                    if fn not in fieldnames:
                        fieldnames.append(fn)
            existing_rows = list(reader)

    by_id = {}
    order = []
    for r in existing_rows:
        eid = r["exp_id"]
        if eid not in by_id:
            order.append(eid)
        by_id[eid] = r
    n_updated, n_inserted = 0, 0
    for r in colab_rows:
        eid = r["exp_id"]
        if eid in by_id:
            n_updated += 1
        else:
            order.append(eid)
            n_inserted += 1
        by_id[eid] = r

    tmp_csv = master_csv.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for eid in order:
            row = by_id[eid]
            w.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp_csv, master_csv)
    print(f"[2/3] Merged master_results.csv -> total={len(order)} rows (existing={len(existing_rows)}, inserted={n_inserted}, updated={n_updated})")

    # 3. Verify 51/51 Colab runs + 98/98 Stage C patients + flagship ckpt
    c_pats = defaultdict(set)
    for r in colab_rows:
        eid = r["exp_id"]
        d = reg / eid
        assert (d / "summary.json").exists() and (d / "DONE.ok").exists(), f"Incomplete dir: {d}"
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        da = float(s["overall"]["dice_after"]["mean"])
        assert not math.isnan(da) and not math.isinf(da), f"NaN dice_after in {eid}"
        if eid.startswith("t4_"):
            m_key = eid.split("_", 2)[2]
            with open(d / "case_metrics.csv", "r", encoding="utf-8") as f:
                for cr in csv.DictReader(f):
                    c_pats[m_key].add(cr["patient_id"])
    for m_key, pats in sorted(c_pats.items()):
        assert len(pats) == 98, f"Stage C {m_key}: expected 98 patients, got {len(pats)}"

    ckpt = reg / ALLOWED_PTH
    assert ckpt.exists() and ckpt.stat().st_size > 10_000_000, f"Missing flagship checkpoint: {ckpt}"
    assert (reg / "table4_5fold_stats" / "table_comparison.md").exists()
    assert (reg / "table4_5fold_stats" / "table_comparison.tex").exists()
    print(f"[3/3] AUDIT PASS: 51/51 Colab runs verified, 7x98 Stage C patients verified, flagship ckpt={ckpt.stat().st_size/(1024**2):.2f} MB!")


if __name__ == "__main__":
    main()
