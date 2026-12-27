"""
Clinical Downstream Evaluation, Statistical Significance Testing, Robustness Stress Testing,
and Publication Table Exporter (Markdown + LaTeX) for 2D Echocardiography Registration.

Implements MASTER_PROTOCOL.md Sections 5, 6, and 7:
  1. --mode stats    : Patient-level (primary) & pair-level (secondary) paired Wilcoxon signed-rank
                       tests with Holm-Bonferroni correction, 95% bootstrap CIs, Cliff's delta,
                       5-fold CV aggregation (verifying exact 98 patients), and MD + LaTeX tables.
  2. --mode clinical : Full-cycle sequential frame-to-frame tracking (ED -> ES -> ED_end) with exact
                       backward-warp composition, cycle closure drift (mm), exact per-axis (dH, dW)
                       ASE/EACVI Single-Plane 4CH Area-Length LV Ejection Fraction (EF MAE, RMSE,
                       Pearson r, ICC(2,1), Bland-Altman Bias/LoA), FAC & Endocardial Perimeter Strain.
  3. --mode stress   : Deterministic synthetic multiplicative Gamma/Rayleigh speckle corruption
                       (sigma_s in {0.0, 0.15, 0.30, 0.45}) + localized acoustic shadow/gain stress test.
  4. --mode self_test: Analytic mathematical verification of backward-warp composition, per-axis physical
                       area/length/EF/perimeter on synthetic anisotropic ellipses, ICC, Holm-Bonferroni,
                       and smoke test on existing Quantitative_Results_TED runs.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.ndimage import gaussian_filter

# Force disk guard env vars onto F:\ on Windows (override Windows pre-set C:\Users\...\Temp!)
if os.name == "nt":
    for _k, _v in [
        ("TEMP", r"F:\tmp"),
        ("TMP", r"F:\tmp"),
        ("PIP_CACHE_DIR", r"F:\pip_cache"),
        ("TORCH_HOME", r"F:\torch_cache"),
        ("MPLCONFIGDIR", r"F:\tmp\mpl"),
    ]:
        os.environ[_k] = _v
        Path(_v).mkdir(parents=True, exist_ok=True)

REPO_2D = Path(__file__).resolve().parents[1]
if str(REPO_2D) not in sys.path:
    sys.path.insert(0, str(REPO_2D))

from tm2d.coords import seg_to_onehot, warp_with_pixel_flow
from tm2d.data import CAMUSInferDataset, extract_spacing_hw, meta_first
from tm2d.io_utils import ensure_dir, resolve_checkpoint, write_json
from tm2d.metrics import (
    get_heart_bg_masks,
    inverse_consistency_error,
    jacobian_determinant_2d,
    jacobian_determinant_4dir_2d,
    jacobian_stats,
    local_ncc_metric,
    seg_metrics_multiclass,
)
from tm2d.registry import build_registration_system

try:
    from contourpy import contour_generator
    CONTOURPY_AVAILABLE = True
except ImportError:
    CONTOURPY_AVAILABLE = False

try:
    from pytorch_msssim import SSIM
except ImportError:
    SSIM = None


# =========================================================
# 1. Exact Mathematical Utilities (Composition & Physical Geometry)
# =========================================================
def compose_backward_flows_px(
    u_prev_px: torch.Tensor,
    u_step_px: torch.Tensor,
) -> torch.Tensor:
    """
    Exact backward-warping flow composition in pixel units [B, 2, H, W] (ch0=dH, ch1=dW).

    If warp(I_0, u_prev) ~= I_{t-1} and warp(I_{t-1}, u_step) ~= I_t, then:
      I_t(x) ~= I_{t-1}(x + u_step(x)) ~= I_0(x + u_step(x) + u_prev(x + u_step(x)))
    Hence:
      u_comp(x) = u_step(x) + warp(u_prev, u_step)(x)
    Computed strictly in FP32.
    """
    with torch.amp.autocast(device_type=u_prev_px.device.type, enabled=False):
        prev_f = u_prev_px.float()
        step_f = u_step_px.float()
        warped_prev = warp_with_pixel_flow(prev_f, step_f, mode="bilinear", padding_mode="border")
        return step_f + warped_prev


def warp_seg_with_pixel_flow(
    seg: torch.Tensor,
    disp_px: torch.Tensor,
    num_classes: int = 3,
    method: str = "bilinear_onehot",
) -> torch.Tensor:
    """Warp integer segmentation [B, 1, H, W] with FP32 pixel displacement [B, 2, H, W]."""
    with torch.amp.autocast(device_type=disp_px.device.type, enabled=False):
        if method == "bilinear_onehot":
            oh = seg_to_onehot(seg, num_classes)
            soft = warp_with_pixel_flow(oh, disp_px, mode="bilinear", padding_mode="border")
            return torch.argmax(soft, dim=1, keepdim=True).long()
        if method == "nearest":
            return warp_with_pixel_flow(seg.float(), disp_px, mode="nearest", padding_mode="border").round().long()
        raise ValueError(f"Unsupported seg warp method: {method}")


def compute_physical_perimeter_mm(mask_bool: np.ndarray, spacing_hw: Tuple[float, float]) -> float:
    """
    Exact physical boundary perimeter (mm) of a binary 2D mask using per-axis (dH_mm, dW_mm).
    Uses sub-pixel marching-squares iso-0.5 contour via contourpy when available, with exact
    physical vertex scaling (row * dH_mm, col * dW_mm).
    """
    dh, dw = float(spacing_hw[0]), float(spacing_hw[1])
    if mask_bool.sum() < 4:
        return float("nan")

    padded = np.pad(mask_bool.astype(np.float64), pad_width=3, mode="constant", constant_values=0.0)
    if CONTOURPY_AVAILABLE:
        # Sub-pixel physical anti-aliasing removes discrete marching-squares staircase bias (+8% -> <1%)
        sig_h = float(np.clip(0.7 / max(dh, 1e-6), 0.8, 1.8))
        sig_w = float(np.clip(0.7 / max(dw, 1e-6), 0.8, 1.8))
        smooth = gaussian_filter(padded, sigma=(sig_h, sig_w))
        cg = contour_generator(z=smooth)
        lines = cg.lines(0.5)
        if not lines:
            return float("nan")
        # Use longest closed contour (LV endocardium) to ignore isolated single-pixel speckle islands
        best_len = 0.0
        for pts in lines:
            if len(pts) < 2:
                continue
            # contourpy returns (x=col, y=row)
            dx = np.diff(pts[:, 0]) * dw
            dy = np.diff(pts[:, 1]) * dh
            seg_len = float(np.sum(np.sqrt(dx * dx + dy * dy)))
            if seg_len > best_len:
                best_len = seg_len
        return best_len if best_len > 0 else float("nan")

    # Fallback: Crofton-corrected 4-neighbor physical edge perimeter
    v_edges = np.abs(np.diff(padded, axis=0)).sum() * dw
    h_edges = np.abs(np.diff(padded, axis=1)).sum() * dh
    return float((v_edges + h_edges) * (math.pi / 4.0))


def compute_lv_geometry_4ch(
    seg_2d: np.ndarray,
    spacing_hw: Tuple[float, float],
    lv_class: int = 1,
) -> Dict[str, float]:
    """
    Compute exact physical 4CH LV cavity geometry using patient-specific per-axis (dH_mm, dW_mm):
      - Area A (mm^2) = N_LV * dH_mm * dW_mm
      - Long-axis length L (mm) = extent along principal eigenvector in physical (r*dH, c*dW) coords
      - Single-plane 4CH Area-Length volume V (mL) = (8 * A^2 / (3 * pi * L)) / 1000
      - Endocardial perimeter P (mm)
    """
    dh, dw = float(spacing_hw[0]), float(spacing_hw[1])
    lv_mask = (seg_2d == lv_class)
    n_px = int(lv_mask.sum())
    if n_px < 10 or dh <= 0 or dw <= 0:
        return {
            "area_mm2": float("nan"),
            "length_mm": float("nan"),
            "volume_ml": float("nan"),
            "perimeter_mm": float("nan"),
        }

    area_mm2 = float(n_px) * dh * dw
    ys, xs = np.nonzero(lv_mask)
    pts = np.stack([ys.astype(np.float64) * dh, xs.astype(np.float64) * dw], axis=1)  # [N, 2] mm
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major_vec = eigvecs[:, np.argmax(eigvals)]
    proj = centered @ major_vec
    # Add one physical step along major_vec to cover pixel centers to pixel edges cleanly
    step_mm = float(math.sqrt((major_vec[0] * dh) ** 2 + (major_vec[1] * dw) ** 2))
    length_mm = float(proj.max() - proj.min()) + step_mm
    if length_mm <= 1e-6:
        volume_ml = float("nan")
    else:
        volume_mm3 = (8.0 * area_mm2 * area_mm2) / (3.0 * math.pi * length_mm)
        volume_ml = volume_mm3 / 1000.0

    perim_mm = compute_physical_perimeter_mm(lv_mask, spacing_hw)
    return {
        "area_mm2": float(area_mm2),
        "length_mm": float(length_mm),
        "volume_ml": float(volume_ml),
        "perimeter_mm": float(perim_mm),
    }


def compute_ef_and_strain(
    ed_geom: Dict[str, float],
    es_geom: Dict[str, float],
) -> Dict[str, float]:
    """Compute Single-Plane 4CH Area-Length EF (%), FAC (%), and Endocardial Perimeter Strain (%)."""
    v_ed, v_es = ed_geom["volume_ml"], es_geom["volume_ml"]
    a_ed, a_es = ed_geom["area_mm2"], es_geom["area_mm2"]
    p_ed, p_es = ed_geom["perimeter_mm"], es_geom["perimeter_mm"]

    ef_pct = ((v_ed - v_es) / v_ed) * 100.0 if (np.isfinite(v_ed) and np.isfinite(v_es) and v_ed > 1e-6) else float("nan")
    fac_pct = ((a_ed - a_es) / a_ed) * 100.0 if (np.isfinite(a_ed) and np.isfinite(a_es) and a_ed > 1e-6) else float("nan")
    peri_strain_pct = ((p_es - p_ed) / p_ed) * 100.0 if (np.isfinite(p_ed) and np.isfinite(p_es) and p_ed > 1e-6) else float("nan")
    return {
        "ef_pct": float(ef_pct),
        "fac_pct": float(fac_pct),
        "peri_strain_pct": float(peri_strain_pct),
        "edv_ml": float(v_ed),
        "esv_ml": float(v_es),
    }


def compute_icc_2_1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Two-way random-effects, single-measure absolute agreement ICC(2,1) (Shrout & Fleiss 1979).
    """
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    x = np.stack([y_true[mask], y_pred[mask]], axis=1).astype(np.float64)
    n, k = x.shape
    if n < 3:
        return float("nan")
    mean_total = x.mean()
    row_means = x.mean(axis=1, keepdims=True)
    col_means = x.mean(axis=0, keepdims=True)
    ss_rows = k * float(np.sum((row_means - mean_total) ** 2))
    ss_cols = n * float(np.sum((col_means - mean_total) ** 2))
    ss_err = float(np.sum((x - row_means - col_means + mean_total) ** 2))

    ms_r = ss_rows / max(n - 1, 1)
    ms_c = ss_cols / max(k - 1, 1)
    ms_e = ss_err / max((n - 1) * (k - 1), 1)
    denom = ms_r + (k - 1) * ms_e + (k * (ms_c - ms_e)) / float(n)
    if abs(denom) < 1e-12:
        return float("nan")
    return float((ms_r - ms_e) / denom)


def compute_agreement_stats(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """MAE, RMSE, Pearson r/p, ICC(2,1), and Bland-Altman Bias & 95% LoA."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask].astype(np.float64)
    yp = y_pred[mask].astype(np.float64)
    n = int(yt.size)
    if n < 2:
        return {k: float("nan") for k in ("n", "mae", "rmse", "pearson_r", "pearson_p", "icc_2_1", "ba_bias", "ba_sd", "ba_loa_low", "ba_loa_high")}

    diff = yp - yt
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        r_val, p_val = stats.pearsonr(yt, yp)
    else:
        r_val, p_val = float("nan"), float("nan")

    return {
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "pearson_r": float(r_val),
        "pearson_p": float(p_val),
        "icc_2_1": compute_icc_2_1(yt, yp),
        "ba_bias": bias,
        "ba_sd": sd,
        "ba_loa_low": float(bias - 1.96 * sd),
        "ba_loa_high": float(bias + 1.96 * sd),
    }


# =========================================================
# 2. Statistical Testing Engine (Wilcoxon + Holm-Bonferroni + Bootstrap CI)
# =========================================================
def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Exact Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: (1.0 if np.isnan(kv[1]) else kv[1]))
    adj = [float("nan")] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if np.isnan(p):
            adj[orig_idx] = float("nan")
            continue
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def cliffs_delta_paired(a: np.ndarray, b: np.ndarray) -> float:
    """Non-parametric Cliff's delta effect size in [-1, 1] (>0 means a > b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return float("nan")
    diff_mat = a[:, None] - b[None, :]
    greater = np.sum(diff_mat > 0)
    less = np.sum(diff_mat < 0)
    return float((greater - less) / float(a.size * b.size))


def paired_wilcoxon_and_ci(
    ref_vals: np.ndarray,
    cmp_vals: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Two-sided paired Wilcoxon signed-rank test + bootstrap 95% CI on mean(ref - cmp)
    + Cliff's delta effect size.
    """
    mask = np.isfinite(ref_vals) & np.isfinite(cmp_vals)
    a = ref_vals[mask].astype(np.float64)
    b = cmp_vals[mask].astype(np.float64)
    n = int(a.size)
    if n == 0:
        return {
            "n": 0, "ref_mean": float("nan"), "cmp_mean": float("nan"),
            "mean_diff": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"),
            "wilcoxon_stat": float("nan"), "p_raw": float("nan"), "cliffs_delta": float("nan"),
        }

    diff = a - b
    mean_diff = float(np.mean(diff))
    if np.all(np.abs(diff) < 1e-12):
        w_stat, p_raw = 0.0, 1.0
    else:
        try:
            res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            w_stat, p_raw = float(res.statistic), float(res.pvalue)
        except ValueError:
            w_stat, p_raw = 0.0, 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n": n,
        "ref_mean": float(np.mean(a)),
        "cmp_mean": float(np.mean(b)),
        "mean_diff": mean_diff,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "wilcoxon_stat": w_stat,
        "p_raw": p_raw,
        "cliffs_delta": cliffs_delta_paired(a, b),
    }


def load_case_metrics_df(exp_dirs: Sequence[Path], verify_disjoint_patients: bool = False) -> pd.DataFrame:
    """
    Load one or more `case_metrics.csv` files (e.g., 1 canonical run or 5 CV folds).
    If verify_disjoint_patients=True (5-fold CV), asserts zero patient overlap across folds!
    """
    dfs = []
    seen_patients = set()
    for d in exp_dirs:
        csv_p = Path(d) / "case_metrics.csv"
        if not csv_p.exists():
            raise FileNotFoundError(f"Missing case_metrics.csv in {d}")
        df = pd.read_csv(csv_p)
        if verify_disjoint_patients:
            pids = set(df["patient_id"].astype(str).unique())
            overlap = seen_patients & pids
            if overlap:
                raise ValueError(f"Patient leakage across folds in {d}: {sorted(overlap)[:5]}")
            seen_patients |= pids
        df["_source_dir"] = str(d)
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)
    return full.sort_values("pair_name").reset_index(drop=True)


def run_stats_comparison(
    model_dirs: Dict[str, List[Path]],
    ref_model: str,
    out_dir: Path,
    metrics: Sequence[str] = (
        "dice_after", "dice_c1_after", "dice_c2_after",
        "hd95_mm_after", "assd_mm_after",
        "ssim_after", "lncc_after",
        "fold_ratio", "fold_ratio_heart", "log_jac_std", "ice_heart_px",
    ),
    is_5fold: bool = False,
    drop_latency: bool = False,
) -> Dict[str, object]:
    """
    Compare multiple models against `ref_model` with patient-level (primary) and pair-level (secondary)
    Wilcoxon signed-rank tests + Holm-Bonferroni correction, and export JSON + Markdown + LaTeX tables.
    Latency is set to NaN when `drop_latency=True` or when `run_meta.json` reports
    `latency_profiled_isolated == False` (timings not measured in isolation are not comparable).
    """
    ensure_dir(str(out_dir))
    if ref_model not in model_dirs:
        raise KeyError(f"ref_model '{ref_model}' not found in model_dirs: {list(model_dirs.keys())}")

    dfs: Dict[str, pd.DataFrame] = {}
    metas: Dict[str, Dict[str, object]] = {}
    latency_dropped: Dict[str, str] = {}
    for mname, dirs in model_dirs.items():
        dfs[mname] = load_case_metrics_df(dirs, verify_disjoint_patients=is_5fold)
        sum_p = Path(dirs[0]) / "summary.json"
        if sum_p.exists():
            with open(sum_p, "r", encoding="utf-8") as f:
                metas[mname] = json.load(f)
        else:
            metas[mname] = {}
        rm_p = Path(dirs[0]) / "run_meta.json"
        isolated = True
        if rm_p.exists():
            try:
                isolated = bool(json.loads(rm_p.read_text(encoding="utf-8")).get("latency_profiled_isolated", True))
            except Exception:
                isolated = True
        if drop_latency or not isolated:
            metas[mname] = dict(metas[mname])
            metas[mname]["latency_ms_mean"] = float("nan")
            latency_dropped[mname] = "drop_latency=True" if drop_latency else "latency_profiled_isolated=False"

    if is_5fold:
        for mname, df in dfs.items():
            n_pat = df["patient_id"].nunique()
            if n_pat != 98:
                print(f"[Warn] 5-fold CV model '{mname}' has {n_pat} unique patients (expected 98)")

    # Aggregate summary table per model (pair-level & patient-level & pair_type subsets)
    summary_rows: List[Dict[str, object]] = []
    for mname, df in dfs.items():
        row: Dict[str, object] = {
            "method": mname,
            "n_pairs": int(len(df)),
            "n_patients": int(df["patient_id"].nunique()),
            "params_m": metas[mname].get("params_m", float("nan")),
            "latency_ms": metas[mname].get("latency_ms_mean", float("nan")),
        }
        for mk in metrics:
            if mk in df.columns:
                vals = df[mk].astype(float).dropna()
                row[f"{mk}_mean"] = float(vals.mean()) if len(vals) else float("nan")
                row[f"{mk}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else float("nan"))
        for pt in ("ed_to_es", "es_to_ed", "ed_to_mid", "mid_to_es"):
            sub = df[df["pair_type"] == pt]
            row[f"dice_{pt}"] = float(sub["dice_after"].mean()) if len(sub) else float("nan")
            row[f"hd95_{pt}"] = float(sub["hd95_mm_after"].mean()) if len(sub) else float("nan")
        summary_rows.append(row)

    # Paired Wilcoxon tests vs ref_model
    comparators = [m for m in model_dirs.keys() if m != ref_model]
    stat_tests: Dict[str, Dict[str, Dict[str, object]]] = {"patient_level": {}, "pair_level": {}}

    ref_df = dfs[ref_model]
    ref_pat = ref_df.groupby("patient_id")[list(metrics)].mean()

    for level in ("patient_level", "pair_level"):
        for mk in metrics:
            if mk not in ref_df.columns:
                continue
            raw_ps = []
            per_cmp = {}
            for cmp_name in comparators:
                cmp_df = dfs[cmp_name]
                if level == "patient_level":
                    cmp_pat = cmp_df.groupby("patient_id")[list(metrics)].mean()
                    common = ref_pat.index.intersection(cmp_pat.index)
                    a = ref_pat.loc[common, mk].to_numpy(dtype=np.float64)
                    b = cmp_pat.loc[common, mk].to_numpy(dtype=np.float64)
                else:
                    merged = pd.merge(
                        ref_df[["pair_name", mk]],
                        cmp_df[["pair_name", mk]],
                        on="pair_name",
                        suffixes=("_ref", "_cmp"),
                    )
                    a = merged[f"{mk}_ref"].to_numpy(dtype=np.float64)
                    b = merged[f"{mk}_cmp"].to_numpy(dtype=np.float64)
                res = paired_wilcoxon_and_ci(a, b)
                per_cmp[cmp_name] = res
                raw_ps.append(res["p_raw"])

            adj_ps = holm_bonferroni(raw_ps)
            for cmp_name, p_adj in zip(comparators, adj_ps):
                per_cmp[cmp_name]["p_holm"] = p_adj
                per_cmp[cmp_name]["sig"] = (
                    "***" if p_adj < 0.001 else ("**" if p_adj < 0.01 else ("*" if p_adj < 0.05 else "ns"))
                )
            stat_tests[level][mk] = per_cmp

    payload = {
        "ref_model": ref_model,
        "is_5fold": bool(is_5fold),
        "latency_dropped": latency_dropped,
        "summary": summary_rows,
        "wilcoxon_tests": stat_tests,
    }
    write_json(str(out_dir / "stats_summary.json"), payload)
    _export_markdown_and_latex_tables(summary_rows, stat_tests, ref_model, out_dir)
    return payload


def _fmt_sig(stat_tests: Dict, level: str, metric: str, method: str, ref_model: str) -> str:
    if method == ref_model:
        return ""
    entry = stat_tests.get(level, {}).get(metric, {}).get(method)
    if not entry:
        return ""
    sig = entry.get("sig", "")
    return "" if sig in ("", "ns") else sig


def _export_markdown_and_latex_tables(
    summary_rows: List[Dict[str, object]],
    stat_tests: Dict[str, Dict[str, Dict[str, object]]],
    ref_model: str,
    out_dir: Path,
):
    """Export clean Markdown and booktabs LaTeX comparison tables."""
    # Determine best & second-best indices per column
    col_specs = [
        ("dice_after_mean", True, "{:.4f}"),
        ("dice_c1_after_mean", True, "{:.4f}"),
        ("dice_c2_after_mean", True, "{:.4f}"),
        ("dice_ed_to_es", True, "{:.4f}"),
        ("dice_es_to_ed", True, "{:.4f}"),
        ("hd95_mm_after_mean", False, "{:.2f}"),
        ("assd_mm_after_mean", False, "{:.2f}"),
        ("ssim_after_mean", True, "{:.4f}"),
        ("lncc_after_mean", True, "{:.4f}"),
        ("fold_ratio_heart_mean", False, "{:.3f}"),  # x100 below
        ("log_jac_std_mean", False, "{:.3f}"),
        ("ice_heart_px_mean", False, "{:.3f}"),
    ]

    # Markdown Table
    md_lines = [
        f"# Quantitative Registration Comparison (Reference: `{ref_model}`)",
        "",
        "*Note: `Mean±SD` reports pair-level sample SD (`ddof=1`); `p_Holm` reports patient-level paired two-sided Wilcoxon signed-rank tests (`N_pat`) with Holm-Bonferroni correction.*",
        "",
        "| Method | N_pat | Dice ↑ | LV ↑ | Myo ↑ | ED→ES ↑ | ES→ED ↑ | HD95 (mm) ↓ | ASSD (mm) ↓ | SSIM ↑ | LNCC ↑ | Fold%_H ↓ | logJacStd ↓ | ICE_H (px) ↓ | p_Holm (Dice, Pat) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        m = str(r["method"])
        p_info = stat_tests.get("patient_level", {}).get("dice_after", {}).get(m)
        p_str = "ref" if m == ref_model else (f"{p_info['p_holm']:.2e} ({p_info['sig']})" if p_info else "—")
        fh = r.get("fold_ratio_heart_mean", float("nan"))
        fh_pct = fh * 100.0 if np.isfinite(fh) else float("nan")
        md_lines.append(
            f"| {m} | {r['n_patients']} | "
            f"{r.get('dice_after_mean', float('nan')):.4f}±{r.get('dice_after_std', float('nan')):.4f} | "
            f"{r.get('dice_c1_after_mean', float('nan')):.4f} | "
            f"{r.get('dice_c2_after_mean', float('nan')):.4f} | "
            f"{r.get('dice_ed_to_es', float('nan')):.4f} | "
            f"{r.get('dice_es_to_ed', float('nan')):.4f} | "
            f"{r.get('hd95_mm_after_mean', float('nan')):.2f} | "
            f"{r.get('assd_mm_after_mean', float('nan')):.2f} | "
            f"{r.get('ssim_after_mean', float('nan')):.4f} | "
            f"{r.get('lncc_after_mean', float('nan')):.4f} | "
            f"{fh_pct:.3f}% | "
            f"{r.get('log_jac_std_mean', float('nan')):.3f} | "
            f"{r.get('ice_heart_px_mean', float('nan')):.3f} | "
            f"{p_str} |"
        )
    (out_dir / "table_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX Booktabs Table
    best_vals = {}
    for key, higher_better, _ in col_specs:
        vals = [r.get(key, float("nan")) for r in summary_rows]
        finite = [v for v in vals if np.isfinite(v)]
        if finite:
            best_vals[key] = max(finite) if higher_better else min(finite)

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Quantitative 2D echocardiography registration performance on TED 4CH (pair-level mean $\pm$ sample SD, \texttt{ddof=1}). Best values in \textbf{bold}. Significance vs.\ reference (" + ref_model.replace("_", r"\_") + r") by patient-level two-sided Wilcoxon signed-rank test with Holm--Bonferroni correction: $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccccc}",
        r"\toprule",
        r"Method & Dice $\uparrow$ & LV $\uparrow$ & Myo $\uparrow$ & ED$\rightarrow$ES $\uparrow$ & ES$\rightarrow$ED $\uparrow$ & HD95 (mm) $\downarrow$ & ASSD (mm) $\downarrow$ & SSIM $\uparrow$ & LNCC $\uparrow$ & Fold\%$_H$ $\downarrow$ & $\log|J|$ std $\downarrow$ & ICE$_H$ (px) $\downarrow$ \\",
        r"\midrule",
    ]
    for r in summary_rows:
        m = str(r["method"])
        m_esc = m.replace("_", r"\_")
        sig = _fmt_sig(stat_tests, "patient_level", "dice_after", m, ref_model)
        sig_tex = f"$^{{{sig}}}$" if sig else ""

        def _cell(key: str, fmt: str, scale: float = 1.0, suffix: str = "") -> str:
            v = r.get(key, float("nan"))
            if not np.isfinite(v):
                return "--"
            s = fmt.format(v * scale) + suffix
            if key in best_vals and abs(v - best_vals[key]) < 1e-9:
                return r"\textbf{" + s + "}"
            return s

        cells = [
            m_esc,
            _cell("dice_after_mean", "{:.4f}", suffix=sig_tex),
            _cell("dice_c1_after_mean", "{:.4f}"),
            _cell("dice_c2_after_mean", "{:.4f}"),
            _cell("dice_ed_to_es", "{:.4f}"),
            _cell("dice_es_to_ed", "{:.4f}"),
            _cell("hd95_mm_after_mean", "{:.2f}"),
            _cell("assd_mm_after_mean", "{:.2f}"),
            _cell("ssim_after_mean", "{:.4f}"),
            _cell("lncc_after_mean", "{:.4f}"),
            _cell("fold_ratio_heart_mean", "{:.3f}", scale=100.0),
            _cell("log_jac_std_mean", "{:.3f}"),
            _cell("ice_heart_px_mean", "{:.3f}"),
        ]
        tex.append(" & ".join(cells) + r" \\")
    tex.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    (out_dir / "table_comparison.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


# =========================================================
# 3. Pluggable Model Loader (Identity / tm2d / Baselines / Proposed)
# =========================================================
def _extract_disp_inv(out: object, adapter: object = None) -> Optional[torch.Tensor]:
    inv = getattr(out, "disp_inv_px", None)
    if inv is None and hasattr(out, "aux") and isinstance(getattr(out, "aux"), dict):
        inv = out.aux.get("disp_inv_px")
    if inv is None and adapter is not None:
        inv = getattr(adapter, "last_disp_inv_px", None)
    return inv.float() if inv is not None else None


def build_register_fn(
    device: torch.device,
    identity: bool = False,
    exp_dir: Optional[str] = None,
    ckpt_name: Optional[str] = None,
    backbone: Optional[str] = None,
    model_key: Optional[str] = None,
    flow_smooth_sigma: Optional[float] = None,
    baseline_name: Optional[str] = None,
    proposed_exp_dir: Optional[str] = None,
    return_inverse: bool = False,
) -> Tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], Dict[str, object]]:
    """
    Returns `register_fn(moving [1,1,H,W], fixed [1,1,H,W]) -> disp_px [1,2,H,W]` (FP32)
    plus provenance metadata dict. Works uniformly for Identity, tm2d models, @baselines, and @method-dev!
    When `return_inverse=True`, also attaches `meta["forward_with_inv_fn"]` returning `(disp_px, disp_inv_px_or_None)`.
    """
    if identity:
        def _id_fn(m: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
            return torch.zeros((m.size(0), 2, m.size(2), m.size(3)), device=m.device, dtype=torch.float32)
        meta: Dict[str, object] = {"mode": "identity"}
        if return_inverse:
            meta["forward_with_inv_fn"] = lambda m, f: (_id_fn(m, f), _id_fn(m, f))
        return _id_fn, meta

    if baseline_name is not None:
        from tm2d.baselines.factory import (
            build_baseline_system,
            canonical_baseline_name,
            is_classical_baseline,
            run_classical_baseline,
        )
        canon = canonical_baseline_name(baseline_name)
        if is_classical_baseline(canon):
            def _cls_fn(m: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
                m_np = m[0, 0].detach().cpu().numpy().astype(np.float32)
                f_np = f[0, 0].detach().cpu().numpy().astype(np.float32)
                d_np = run_classical_baseline(canon, m_np, f_np)
                return torch.from_numpy(np.ascontiguousarray(d_np, dtype=np.float32)).unsqueeze(0).to(m.device)
            meta = {"mode": f"classical/{canon}"}
            if return_inverse:
                meta["forward_with_inv_fn"] = lambda m, f: (_cls_fn(m, f), None)
            return _cls_fn, meta

        # Deep baseline checkpoint
        ckpt_path = exp_dir if (exp_dir and os.path.isfile(exp_dir)) else resolve_checkpoint(exp_dir, ckpt_name)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        img_sz = tuple(ckpt.get("img_size", ckpt.get("args", {}).get("img_size", [256, 256]))) if isinstance(ckpt, dict) else (256, 256)
        adapter = build_baseline_system(canon, img_size=img_sz, device=device)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        adapter.model.load_state_dict(sd)
        adapter.model.eval()
        @torch.no_grad()
        def _deep_b_fn(m: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
            return adapter.forward(m, f).disp_px.float()
        @torch.no_grad()
        def _deep_b_inv_fn(m: torch.Tensor, f: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            out = adapter.forward(m, f)
            return out.disp_px.float(), _extract_disp_inv(out, adapter)
        meta = {"mode": f"baseline/{canon}", "checkpoint": ckpt_path}
        if return_inverse:
            meta["forward_with_inv_fn"] = _deep_b_inv_fn
        return _deep_b_fn, meta

    if proposed_exp_dir is not None:
        from tm2d.proposed.speckle_diff import build_proposed_adapter
        ckpt_path = proposed_exp_dir if os.path.isfile(proposed_exp_dir) else resolve_checkpoint(proposed_exp_dir, ckpt_name)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model_kwargs = dict(ckpt.get("model_kwargs", {})) if isinstance(ckpt, dict) else {}
        img_sz = tuple(ckpt.get("img_size", [256, 256])) if isinstance(ckpt, dict) else (256, 256)
        adapter = build_proposed_adapter(img_size=img_sz, device=device, return_inverse=return_inverse, **model_kwargs)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        adapter.model.load_state_dict(sd)
        adapter.model.eval()
        @torch.no_grad()
        def _prop_fn(m: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
            return adapter.forward(m, f).disp_px.float()
        @torch.no_grad()
        def _prop_inv_fn(m: torch.Tensor, f: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            out = adapter.forward(m, f)
            return out.disp_px.float(), _extract_disp_inv(out, adapter)
        meta = {"mode": "proposed/SpeckleCycleDiff", "checkpoint": ckpt_path, "model_kwargs": model_kwargs}
        if return_inverse:
            meta["forward_with_inv_fn"] = _prop_inv_fn
        return _prop_fn, meta

    if exp_dir is None:
        raise ValueError("Specify one of --identity, --exp_dir, --baseline_name, or --proposed_exp_dir.")

    ckpt_path = resolve_checkpoint(exp_dir, ckpt_name)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    bb = backbone or ckpt_args.get("backbone", "basic")
    mk = model_key or ckpt_args.get("model_key", "TransMorph-Small")
    sig = float(flow_smooth_sigma) if flow_smooth_sigma is not None else float(ckpt_args.get("flow_smooth_sigma", 0.0))
    img_sz = tuple(ckpt_args.get("img_size", [256, 256]))

    adapter = build_registration_system(backbone=bb, model_key=mk, img_size=img_sz, device=device, flow_smooth_sigma=sig)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    adapter.model.load_state_dict(sd)
    adapter.model.eval()

    @torch.no_grad()
    def _tm_fn(m: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return adapter.forward(m, f).disp_px.float()

    @torch.no_grad()
    def _tm_inv_fn(m: torch.Tensor, f: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        out = adapter.forward(m, f)
        return out.disp_px.float(), _extract_disp_inv(out, adapter)

    meta = {"mode": f"{bb}/{mk}", "flow_smooth_sigma": sig, "checkpoint": ckpt_path}
    if return_inverse:
        meta["forward_with_inv_fn"] = _tm_inv_fn
    return _tm_fn, meta


# =========================================================
# 4. Clinical Downstream Validation (Full Cycle + Closure Drift + EF + Strain)
# =========================================================
@torch.no_grad()
def evaluate_clinical_cycles(
    register_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    cycles_manifest: Path,
    device: torch.device,
    out_dir: Path,
    meta: Optional[Dict[str, object]] = None,
    num_classes: int = 3,
    phase_bins: int = 21,
) -> Dict[str, object]:
    """
    Full-cycle clinical tracking & functional quantification across all cycles in `cycles_manifest`.
    Uses EXACT per-axis (dH_mm, dW_mm) physical geometry throughout.
    """
    ensure_dir(str(out_dir))
    with open(cycles_manifest, "r", encoding="utf-8") as f:
        cycle_items = [json.loads(line) for line in f if line.strip()]

    case_rows: List[Dict[str, object]] = []
    phase_dice_curves: List[np.ndarray] = []
    phase_grid = np.linspace(0.0, 1.0, phase_bins)

    t0 = time.time()
    for item in cycle_items:
        pid = str(item["patient_id"])
        quality = str(item.get("image_quality", "unknown"))
        ef_cfg = float(item.get("ef_gt_cfg", float("nan")))

        with np.load(item["seq_npz_path"], allow_pickle=True) as data:
            imgs_u8 = data["images"]  # [T, H, W] uint8 0..255
            segs_u8 = data["segs"]    # [T, H, W] uint8 {0,1,2}
            sp = data["spacing"].astype(np.float32).reshape(-1)
            spacing_hw = (float(sp[0]), float(sp[1]))
            ed_idx = int(data["ed_idx"])
            es_idx = int(data["es_idx"])
            T = int(imgs_u8.shape[0])

        dh_mm, dw_mm = spacing_hw
        frames_t = [
            torch.from_numpy((imgs_u8[t].astype(np.float32) / 255.0)[None, None, ...]).to(device)
            for t in range(T)
        ]
        ed_seg_t = torch.from_numpy(segs_u8[ed_idx].astype(np.int64)[None, None, ...]).to(device)

        # (A) Direct ED -> ES registration for direct EF / FAC / Strain
        disp_ed_es = register_fn(frames_t[ed_idx], frames_t[es_idx])
        pred_es_direct_t = warp_seg_with_pixel_flow(ed_seg_t, disp_ed_es, num_classes=num_classes)
        pred_es_direct_np = pred_es_direct_t[0, 0].detach().cpu().numpy().astype(np.int32)
        gt_ed_np = segs_u8[ed_idx].astype(np.int32)
        gt_es_np = segs_u8[es_idx].astype(np.int32)
        gt_end_np = segs_u8[T - 1].astype(np.int32)

        gt_ed_geom = compute_lv_geometry_4ch(gt_ed_np, spacing_hw)
        gt_es_geom = compute_lv_geometry_4ch(gt_es_np, spacing_hw)
        pred_es_dir_geom = compute_lv_geometry_4ch(pred_es_direct_np, spacing_hw)

        gt_func = compute_ef_and_strain(gt_ed_geom, gt_es_geom)
        dir_func = compute_ef_and_strain(gt_ed_geom, pred_es_dir_geom)

        # (B) Sequential full-cycle tracking: t=0 -> 1 -> ... -> T-1 (propagating ONLY ED t=0 mask!)
        cum_disp = torch.zeros((1, 2, imgs_u8.shape[1], imgs_u8.shape[2]), device=device, dtype=torch.float32)
        frame_dices = [1.0]  # t=0 exact ED
        es_prop_metrics = None
        pred_es_seq_np = gt_ed_np.copy()
        cum_disp_es = torch.zeros_like(cum_disp)

        for t in range(1, T):
            step_disp = register_fn(frames_t[t - 1], frames_t[t])
            cum_disp = compose_backward_flows_px(cum_disp, step_disp)
            pred_t = warp_seg_with_pixel_flow(ed_seg_t, cum_disp, num_classes=num_classes)
            gt_t = torch.from_numpy(segs_u8[t].astype(np.int64)[None, None, ...]).to(device)

            need_surf = (t == es_idx) or (t == T - 1)
            sm = seg_metrics_multiclass(pred_t, gt_t, num_classes=num_classes, spacing_hw=spacing_hw, compute_surface=need_surf)
            frame_dices.append(float(sm["dice"]))

            if t == es_idx:
                es_prop_metrics = sm
                pred_es_seq_np = pred_t[0, 0].detach().cpu().numpy().astype(np.int32)
                cum_disp_es = cum_disp.clone()
            if t == T - 1:
                end_prop_metrics = sm

        # Interpolate frame-wise Dice curve onto canonical normalized phase grid [0..1]
        t_norm = np.linspace(0.0, 1.0, T)
        phase_dice_curves.append(np.interp(phase_grid, t_norm, np.asarray(frame_dices, dtype=np.float64)))

        pred_es_seq_geom = compute_lv_geometry_4ch(pred_es_seq_np, spacing_hw)
        seq_func = compute_ef_and_strain(gt_ed_geom, pred_es_seq_geom)

        # Path-consistency at ES: ||Phi_seq(0->ES) - Phi_direct(0->ES)||_mm inside ES heart ROI
        heart_es_mask = gt_es_np > 0
        diff_es_np = (cum_disp_es - disp_ed_es)[0].detach().cpu().numpy()
        seq_vs_direct_map_mm = np.sqrt((diff_es_np[0] * dh_mm) ** 2 + (diff_es_np[1] * dw_mm) ** 2)
        seq_vs_direct_es_mm = float(seq_vs_direct_map_mm[heart_es_mask].mean()) if heart_es_mask.any() else float("nan")

        # Peak systolic displacement magnitude (mm) inside heart ROI (guards against zero-flow drift gaming)
        cum_es_np = cum_disp_es[0].detach().cpu().numpy()
        es_disp_map_mm = np.sqrt((cum_es_np[0] * dh_mm) ** 2 + (cum_es_np[1] * dw_mm) ** 2)
        es_peak_disp_mm = float(es_disp_map_mm[heart_es_mask].mean()) if heart_es_mask.any() else float("nan")

        # Physical cycle closure drift (mm) at t = T-1 using EXACT per-axis (dH_mm, dW_mm)
        cum_np = cum_disp[0].detach().cpu().numpy()  # [2, H, W], ch0=dH, ch1=dW
        drift_mm_map = np.sqrt((cum_np[0] * dh_mm) ** 2 + (cum_np[1] * dw_mm) ** 2)
        heart_end_mask = gt_end_np > 0
        heart_ed_mask = gt_ed_np > 0
        closure_drift_heart_mm = float(drift_mm_map[heart_end_mask].mean()) if heart_end_mask.any() else float("nan")
        closure_drift_ed_mm = float(drift_mm_map[heart_ed_mask].mean()) if heart_ed_mask.any() else float("nan")
        closure_drift_ratio = (
            float(closure_drift_heart_mm / es_peak_disp_mm)
            if (np.isfinite(closure_drift_heart_mm) and np.isfinite(es_peak_disp_mm) and es_peak_disp_mm > 1e-3)
            else float("nan")
        )
        closure_fold_stats = jacobian_stats(
            cum_disp,
            roi_mask=torch.from_numpy(heart_end_mask.astype(np.float32)[None, None, ...]).to(device),
        )

        case_rows.append({
            "patient_id": pid,
            "image_quality": quality,
            "num_frames": T,
            "ed_idx": ed_idx,
            "es_idx": es_idx,
            "dH_mm": dh_mm,
            "dW_mm": dw_mm,
            # Full-cycle tracking
            "cycle_mean_dice": float(np.mean(frame_dices)),
            "es_prop_dice": float(es_prop_metrics["dice"]) if es_prop_metrics else float("nan"),
            "es_prop_dice_lv": float(es_prop_metrics["per_class_dice"].get(1, float("nan"))) if es_prop_metrics else float("nan"),
            "es_prop_dice_myo": float(es_prop_metrics["per_class_dice"].get(2, float("nan"))) if es_prop_metrics else float("nan"),
            "es_prop_hd95_mm": float(es_prop_metrics["hd95_mm"]) if es_prop_metrics else float("nan"),
            "es_prop_assd_mm": float(es_prop_metrics["assd_mm"]) if es_prop_metrics else float("nan"),
            "es_peak_disp_mm": es_peak_disp_mm,
            "seq_vs_direct_es_mm": seq_vs_direct_es_mm,
            "closure_dice": float(end_prop_metrics["dice"]),
            "closure_hd95_mm": float(end_prop_metrics["hd95_mm"]),
            "closure_drift_mm": closure_drift_heart_mm,
            "closure_drift_ed_mm": closure_drift_ed_mm,
            "closure_drift_ratio": closure_drift_ratio,
            "closure_fold_heart": float(closure_fold_stats["fold_ratio_heart"]),
            # Clinical EF & Strain
            "ef_gt_cfg": ef_cfg,
            "ef_gt_mask": gt_func["ef_pct"],
            "ef_pred_direct": dir_func["ef_pct"],
            "ef_pred_seq": seq_func["ef_pct"],
            "ef_abs_err_direct_vs_mask": abs(dir_func["ef_pct"] - gt_func["ef_pct"]),
            "ef_abs_err_seq_vs_mask": abs(seq_func["ef_pct"] - gt_func["ef_pct"]),
            "ef_abs_err_direct_vs_cfg": abs(dir_func["ef_pct"] - ef_cfg),
            "fac_gt_mask": gt_func["fac_pct"],
            "fac_pred_direct": dir_func["fac_pct"],
            "fac_pred_seq": seq_func["fac_pct"],
            "peri_strain_gt_mask": gt_func["peri_strain_pct"],
            "peri_strain_pred_direct": dir_func["peri_strain_pct"],
            "peri_strain_pred_seq": seq_func["peri_strain_pct"],
        })

    df = pd.DataFrame(case_rows)
    df.to_csv(out_dir / "clinical_cases.csv", index=False)

    curve_arr = np.stack(phase_dice_curves, axis=0) if phase_dice_curves else np.zeros((0, phase_bins))
    summary = {
        "meta": meta or {},
        "cycles_manifest": str(cycles_manifest),
        "num_patients": int(len(df)),
        "elapsed_sec": round(time.time() - t0, 2),
        "tracking": {
            "cycle_mean_dice": {"mean": float(df["cycle_mean_dice"].mean()), "std": float(df["cycle_mean_dice"].std(ddof=0))},
            "es_prop_dice": {"mean": float(df["es_prop_dice"].mean()), "std": float(df["es_prop_dice"].std(ddof=0))},
            "es_prop_hd95_mm": {"mean": float(df["es_prop_hd95_mm"].mean()), "std": float(df["es_prop_hd95_mm"].std(ddof=0))},
            "es_prop_assd_mm": {"mean": float(df["es_prop_assd_mm"].mean()), "std": float(df["es_prop_assd_mm"].std(ddof=0))},
            "closure_dice": {"mean": float(df["closure_dice"].mean()), "std": float(df["closure_dice"].std(ddof=0))},
            "closure_hd95_mm": {"mean": float(df["closure_hd95_mm"].mean()), "std": float(df["closure_hd95_mm"].std(ddof=0))},
            "closure_drift_mm": {"mean": float(df["closure_drift_mm"].mean()), "std": float(df["closure_drift_mm"].std(ddof=0))},
            "es_peak_disp_mm": {"mean": float(df["es_peak_disp_mm"].mean()), "std": float(df["es_peak_disp_mm"].std(ddof=0))},
            "seq_vs_direct_es_mm": {"mean": float(df["seq_vs_direct_es_mm"].mean()), "std": float(df["seq_vs_direct_es_mm"].std(ddof=0))},
            "closure_drift_ratio": {
                "mean": float(df["closure_drift_ratio"].dropna().mean()) if df["closure_drift_ratio"].notna().any() else float("nan"),
                "std": float(df["closure_drift_ratio"].dropna().std(ddof=0)) if df["closure_drift_ratio"].notna().any() else float("nan"),
            },
            "closure_fold_heart": {"mean": float(df["closure_fold_heart"].mean()), "std": float(df["closure_fold_heart"].std(ddof=0))},
        },
        "phase_curve": {
            "phase_pct": (phase_grid * 100.0).tolist(),
            "dice_mean": curve_arr.mean(axis=0).tolist() if len(curve_arr) else [],
            "dice_std": curve_arr.std(axis=0, ddof=0).tolist() if len(curve_arr) else [],
        },
        "ef_direct_vs_gt_mask": compute_agreement_stats(df["ef_gt_mask"].to_numpy(), df["ef_pred_direct"].to_numpy()),
        "ef_seq_vs_gt_mask": compute_agreement_stats(df["ef_gt_mask"].to_numpy(), df["ef_pred_seq"].to_numpy()),
        "ef_direct_vs_cfg": compute_agreement_stats(df["ef_gt_cfg"].to_numpy(), df["ef_pred_direct"].to_numpy()),
        "ef_seq_vs_cfg": compute_agreement_stats(df["ef_gt_cfg"].to_numpy(), df["ef_pred_seq"].to_numpy()),
        "ef_gt_mask_vs_cfg_ref": compute_agreement_stats(df["ef_gt_cfg"].to_numpy(), df["ef_gt_mask"].to_numpy()),
        "fac_direct_vs_gt_mask": compute_agreement_stats(df["fac_gt_mask"].to_numpy(), df["fac_pred_direct"].to_numpy()),
        "fac_seq_vs_gt_mask": compute_agreement_stats(df["fac_gt_mask"].to_numpy(), df["fac_pred_seq"].to_numpy()),
        "peri_strain_direct_vs_gt_mask": compute_agreement_stats(df["peri_strain_gt_mask"].to_numpy(), df["peri_strain_pred_direct"].to_numpy()),
        "peri_strain_seq_vs_gt_mask": compute_agreement_stats(df["peri_strain_gt_mask"].to_numpy(), df["peri_strain_pred_seq"].to_numpy()),
    }
    write_json(str(out_dir / "clinical_metrics.json"), summary)
    return summary


# =========================================================
# 5. Synthetic Ultrasound Multiplicative Speckle & Shadow Stress Test
# =========================================================
def apply_ultrasound_corruption(
    img_np: np.ndarray,
    mode: str,
    sigma_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Deterministic physical ultrasound perturbation inside the active sector (img > 1e-6):
      - mode="speckle": Multiplicative Gamma/Rayleigh envelope noise G ~ Gamma(k=1/sigma^2, theta=sigma^2)
                        with E[G] = 1, Std[G] = sigma_s.
      - mode="shadow_gain": Localized 35% acoustic dropout wedge + nonlinear gamma contrast shift.
    """
    out = img_np.astype(np.float32).copy()
    sector = out > 1e-6
    if not sector.any():
        return out

    if mode == "speckle":
        if sigma_s <= 1e-6:
            return out
        k = 1.0 / (sigma_s * sigma_s)
        theta = sigma_s * sigma_s
        noise = rng.gamma(shape=k, scale=theta, size=out.shape).astype(np.float32)
        out[sector] = np.clip(out[sector] * noise[sector], 0.0, 1.0)
        return out

    if mode == "shadow_gain":
        H, W = out.shape
        yy, xx = np.mgrid[0:H, 0:W]
        # Angular acoustic shadow wedge emanating from top probe apex (0, W/2)
        cx = W * 0.5
        ang = np.arctan2(xx - cx, np.maximum(yy, 1.0))
        ang_center = float(rng.uniform(-0.35, 0.35))
        wedge = np.exp(-0.5 * ((ang - ang_center) / 0.12) ** 2).astype(np.float32)
        atten = 1.0 - 0.38 * wedge
        gamma = float(rng.uniform(0.78, 1.25))
        vals = np.clip(out[sector], 1e-6, 1.0)
        out[sector] = np.clip((vals ** gamma) * atten[sector], 0.0, 1.0)
        return out

    raise ValueError(f"Unknown stress mode: {mode}")


@torch.no_grad()
def evaluate_speckle_stress(
    register_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    test_manifest: Path,
    device: torch.device,
    out_dir: Path,
    sigmas: Sequence[float] = (0.0, 0.15, 0.30, 0.45),
    seed: int = 2026,
    num_classes: int = 3,
    meta: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Run zero-retraining synthetic ultrasound multiplicative speckle & acoustic shadow stress tests."""
    ensure_dir(str(out_dir))
    ds = CAMUSInferDataset(str(test_manifest), transforms=None, return_meta=True)
    ssim_mod = SSIM(data_range=1.0, size_average=True, channel=1).to(device) if SSIM is not None else None

    conditions = [("speckle", float(s), f"speckle_{s:.2f}") for s in sigmas] + [
        ("shadow_gain", 0.38, "shadow_gain")
    ]
    results: Dict[str, object] = {}

    for mode, level, cname in conditions:
        rng = np.random.default_rng(seed)
        dices, hd95s, assds, folds_h, ssims, lnccs = [], [], [], [], [], []
        for idx in range(len(ds)):
            x, y, xs, ys, m = ds[idx]
            xm_np = apply_ultrasound_corruption(x[0].numpy(), mode=mode, sigma_s=level, rng=rng)
            xf_np = apply_ultrasound_corruption(y[0].numpy(), mode=mode, sigma_s=level, rng=rng)

            m_t = torch.from_numpy(xm_np[None, None, ...]).to(device)
            f_t = torch.from_numpy(xf_np[None, None, ...]).to(device)
            m_clean = x.unsqueeze(0).to(device)
            f_clean = y.unsqueeze(0).to(device)
            ms_t = xs.unsqueeze(0).to(device).long()
            fs_t = ys.unsqueeze(0).to(device).long()

            disp = register_fn(m_t, f_t)
            warped_seg = warp_seg_with_pixel_flow(ms_t, disp, num_classes=num_classes)
            warped_clean = warp_with_pixel_flow(m_clean, disp, mode="bilinear", padding_mode="border")

            sp = tuple(float(v) for v in m["spacing"][:2]) if m.get("has_spacing") else None
            sm = seg_metrics_multiclass(warped_seg, fs_t, num_classes=num_classes, spacing_hw=sp, compute_surface=True)
            heart_m, _ = get_heart_bg_masks(fs_t.float())
            js = jacobian_stats(disp, roi_mask=heart_m)

            dices.append(sm["dice"])
            hd95s.append(sm["hd95_mm"])
            assds.append(sm["assd_mm"])
            folds_h.append(js["fold_ratio_heart"])
            if ssim_mod is not None:
                ssims.append(float(ssim_mod(warped_clean, f_clean).item()))
            lnccs.append(float(local_ncc_metric(warped_clean, f_clean).item()))

        results[cname] = {
            "mode": mode,
            "level": level,
            "n_cases": len(dices),
            "dice_mean": float(np.nanmean(dices)),
            "dice_std": float(np.nanstd(dices)),
            "hd95_mm_mean": float(np.nanmean(hd95s)),
            "assd_mm_mean": float(np.nanmean(assds)),
            "fold_heart_pct": float(np.nanmean(folds_h) * 100.0),
            "ssim_clean_mean": float(np.nanmean(ssims)) if ssims else float("nan"),
            "lncc_clean_mean": float(np.nanmean(lnccs)),
        }

    payload = {
        "meta": meta or {},
        "test_manifest": str(test_manifest),
        "seed": seed,
        "conditions": results,
    }
    write_json(str(out_dir / "stress_test.json"), payload)
    return payload


@torch.no_grad()
def evaluate_camus_4c(
    register_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    test_manifest: Path,
    device: torch.device,
    out_dir: Path,
    meta: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Zero-shot external CAMUS evaluation including UNSEEN Left Atrium (label=3) from
    `moving_seg_4c` / `fixed_seg_4c` (4 classes: {0=BG, 1=LV, 2=Myo, 3=LA}), alongside
    standard 3-class (LV+Myo) Dice/HD95/ASSD and myocardial topology folding.
    """
    ensure_dir(str(out_dir))
    with open(test_manifest, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    rows = []
    for it in items:
        with np.load(it["npz_path"], allow_pickle=True) as d:
            m_im = d["moving"].astype(np.float32)
            f_im = d["fixed"].astype(np.float32)
            m_s4 = d["moving_seg_4c"].astype(np.int64)
            f_s4 = d["fixed_seg_4c"].astype(np.int64)
            sp = tuple(float(v) for v in d["spacing"].astype(np.float32).reshape(-1)[:2])

        m_t = torch.from_numpy(m_im[None, None, ...]).to(device)
        f_t = torch.from_numpy(f_im[None, None, ...]).to(device)
        ms_t = torch.from_numpy(m_s4[None, None, ...]).to(device)
        fs_t = torch.from_numpy(f_s4[None, None, ...]).to(device)

        disp = register_fn(m_t, f_t)
        ws_t = warp_seg_with_pixel_flow(ms_t, disp, num_classes=4, method="bilinear_onehot")

        sb = seg_metrics_multiclass(ms_t, fs_t, num_classes=4, spacing_hw=sp, compute_surface=True)
        sa = seg_metrics_multiclass(ws_t, fs_t, num_classes=4, spacing_hw=sp, compute_surface=True)
        # Separate 3-class (LV+Myo) and unseen LA (c3) HD95/ASSD
        sa_la = seg_metrics_multiclass(
            (ws_t == 3).long(), (fs_t == 3).long(), num_classes=2, spacing_hw=sp, compute_surface=True
        )
        heart_m = (fs_t > 0).float()
        js = jacobian_stats(disp, roi_mask=heart_m)

        rows.append({
            "pair_name": it["pair_name"],
            "patient_id": it["patient_id"],
            "pair_type": it["pair_type"],
            "view": it.get("view", "unknown"),
            "image_quality": it.get("image_quality", "unknown"),
            "dice_4c_before": sb["dice"],
            "dice_4c_after": sa["dice"],
            "dice_lv_before": sb["per_class_dice"].get(1, float("nan")),
            "dice_lv_after": sa["per_class_dice"].get(1, float("nan")),
            "dice_myo_before": sb["per_class_dice"].get(2, float("nan")),
            "dice_myo_after": sa["per_class_dice"].get(2, float("nan")),
            "dice_la_before": sb["per_class_dice"].get(3, float("nan")),
            "dice_la_after": sa["per_class_dice"].get(3, float("nan")),
            "dice_lv_myo_after": float(np.nanmean([sa["per_class_dice"].get(1, float("nan")), sa["per_class_dice"].get(2, float("nan"))])),
            "hd95_mm_4c_after": sa["hd95_mm"],
            "assd_mm_4c_after": sa["assd_mm"],
            "hd95_mm_la_after": sa_la["hd95_mm"],
            "assd_mm_la_after": sa_la["assd_mm"],
            "fold_ratio": js["fold_ratio"],
            "fold_ratio_heart": js["fold_ratio_heart"],
            "log_jac_std": js["log_jac_std"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "camus_4c_cases.csv", index=False)
    metric_cols = [c for c in df.columns if c not in ("pair_name", "patient_id", "pair_type", "view", "image_quality")]
    summary = {
        "meta": meta or {},
        "test_manifest": str(test_manifest),
        "num_pairs": int(len(df)),
        "num_patients": int(df["patient_id"].nunique()),
        "overall": {
            c: {"mean": float(df[c].dropna().mean()), "std": float(df[c].dropna().std(ddof=0))}
            for c in metric_cols
        },
    }
    write_json(str(out_dir / "camus_4c_summary.json"), summary)
    return summary


@torch.no_grad()
def evaluate_cardiacudc(
    register_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    test_manifest: Path,
    device: torch.device,
    out_dir: Path,
    meta: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    True Multi-Center External Zero-Shot Evaluation on CardiacUDC (Site G & Site R; China multi-vendor).
    Evaluates all 4 cardiac chambers {1:LV, 2:LA, 3:RA, 4:RV}, Unseen-3Ch (LA/RA/RV) mean Dice,
    4-Ch mean Dice, 1-dir & 4-dir (Liu et al., IJCV 2024) heart-ROI folding, and scale-invariant LV FAC MAE.
    """
    ensure_dir(str(out_dir))
    with open(test_manifest, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    t0 = time.time()
    rows: List[Dict[str, object]] = []
    for it in items:
        with np.load(it["npz_path"], allow_pickle=True) as d:
            m_im = d["moving"].astype(np.float32)
            f_im = d["fixed"].astype(np.float32)
            m_s5 = d["moving_seg_5c"].astype(np.int64)
            f_s5 = d["fixed_seg_5c"].astype(np.int64)

        m_t = torch.from_numpy(m_im[None, None, ...]).to(device)
        f_t = torch.from_numpy(f_im[None, None, ...]).to(device)
        ms_t = torch.from_numpy(m_s5[None, None, ...]).to(device)
        fs_t = torch.from_numpy(f_s5[None, None, ...]).to(device)

        disp = register_fn(m_t, f_t)
        ws_t = warp_seg_with_pixel_flow(ms_t, disp, num_classes=5, method="bilinear_onehot")

        sb = seg_metrics_multiclass(ms_t, fs_t, num_classes=5, spacing_hw=None, compute_surface=False)
        sa = seg_metrics_multiclass(ws_t, fs_t, num_classes=5, spacing_hw=None, compute_surface=True)
        heart_m = (fs_t > 0).float()
        js = jacobian_stats(disp, roi_mask=heart_m)

        pc_b = sb["per_class_dice"]
        pc_a = sa["per_class_dice"]
        d_lv, d_la, d_ra, d_rv = (
            float(pc_a.get(1, float("nan"))),
            float(pc_a.get(2, float("nan"))),
            float(pc_a.get(3, float("nan"))),
            float(pc_a.get(4, float("nan"))),
        )
        unseen_vals = [v for v in (d_la, d_ra, d_rv) if np.isfinite(v)]
        all4_vals = [v for v in (d_lv, d_la, d_ra, d_rv) if np.isfinite(v)]

        # Scale-invariant LV Fractional Area Change (FAC) on ED -> ES pairs (moving=ED, fixed=ES)
        lv_fac_gt = float("nan")
        lv_fac_pred = float("nan")
        lv_fac_abs_err = float("nan")
        if str(it.get("pair_type", "")) == "ed_to_es":
            a_ed = float((m_s5 == 1).sum())
            a_es_gt = float((f_s5 == 1).sum())
            ws_np = ws_t[0, 0].detach().cpu().numpy()
            a_es_pr = float((ws_np == 1).sum())
            if a_ed > 0:
                lv_fac_gt = 100.0 * (a_ed - a_es_gt) / a_ed
                lv_fac_pred = 100.0 * (a_ed - a_es_pr) / a_ed
                lv_fac_abs_err = abs(lv_fac_pred - lv_fac_gt)

        rows.append({
            "pair_name": it["pair_name"],
            "video_id": it["video_id"],
            "group_id": it["group_id"],
            "site": it["site"],
            "pair_type": it["pair_type"],
            "dice_4ch_before": float(sb["dice"]),
            "dice_4ch_after": float(np.mean(all4_vals)) if all4_vals else float("nan"),
            "dice_lv_before": float(pc_b.get(1, float("nan"))),
            "dice_lv_after": d_lv,
            "dice_la_before": float(pc_b.get(2, float("nan"))),
            "dice_la_after": d_la,
            "dice_ra_before": float(pc_b.get(3, float("nan"))),
            "dice_ra_after": d_ra,
            "dice_rv_before": float(pc_b.get(4, float("nan"))),
            "dice_rv_after": d_rv,
            "dice_unseen_3ch_after": float(np.mean(unseen_vals)) if unseen_vals else float("nan"),
            "hd95_px_4ch_after": float(sa["hd95_px"]),
            "assd_px_4ch_after": float(sa["assd_px"]),
            "fold_ratio": float(js["fold_ratio"]),
            "fold_ratio_heart": float(js["fold_ratio_heart"]),
            "fold_pct_heart": float(js["fold_ratio_heart"] * 100.0) if np.isfinite(js["fold_ratio_heart"]) else float("nan"),
            "fold_ratio_4dir": float(js["fold_ratio_4dir"]),
            "fold_ratio_heart_4dir": float(js["fold_ratio_heart_4dir"]),
            "fold_pct_heart_4dir": float(js["fold_ratio_heart_4dir"] * 100.0) if np.isfinite(js["fold_ratio_heart_4dir"]) else float("nan"),
            "log_jac_std": float(js["log_jac_std"]),
            "lv_fac_gt": lv_fac_gt,
            "lv_fac_pred": lv_fac_pred,
            "lv_fac_abs_err": lv_fac_abs_err,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cardiacudc_cases.csv", index=False)

    def _agg(sub: pd.DataFrame) -> Dict[str, object]:
        def _ms(col: str) -> Dict[str, float]:
            v = sub[col].astype(float).dropna()
            return {
                "mean": float(v.mean()) if len(v) else float("nan"),
                "std": float(v.std(ddof=1)) if len(v) > 1 else (0.0 if len(v) == 1 else float("nan")),
                "n": int(len(v)),
            }

        ed_sub = sub[sub["pair_type"] == "ed_to_es"]
        fac_agree = compute_agreement_stats(
            ed_sub["lv_fac_gt"].to_numpy(dtype=float),
            ed_sub["lv_fac_pred"].to_numpy(dtype=float),
        ) if len(ed_sub) else {}
        return {
            "num_pairs": int(len(sub)),
            "num_videos": int(sub["video_id"].nunique()) if len(sub) else 0,
            "num_groups": int(sub["group_id"].nunique()) if len(sub) else 0,
            "dice_lv_after": _ms("dice_lv_after"),
            "dice_la_after": _ms("dice_la_after"),
            "dice_ra_after": _ms("dice_ra_after"),
            "dice_rv_after": _ms("dice_rv_after"),
            "dice_unseen_3ch_after": _ms("dice_unseen_3ch_after"),
            "dice_4ch_after": _ms("dice_4ch_after"),
            "dice_lv_before": _ms("dice_lv_before"),
            "dice_4ch_before": _ms("dice_4ch_before"),
            "hd95_px_4ch_after": _ms("hd95_px_4ch_after"),
            "assd_px_4ch_after": _ms("assd_px_4ch_after"),
            "fold_pct_heart": _ms("fold_pct_heart"),
            "fold_pct_heart_4dir": _ms("fold_pct_heart_4dir"),
            "fold_ratio_4dir": _ms("fold_ratio_4dir"),
            "log_jac_std": _ms("log_jac_std"),
            "lv_fac_mae_vs_gt": float(fac_agree.get("mae", float("nan"))),
            "lv_fac_agreement": fac_agree,
        }

    meta_clean = {k: v for k, v in (meta or {}).items() if not callable(v)}
    by_site = {str(s): _agg(df[df["site"] == s]) for s in sorted(df["site"].dropna().unique())}
    by_pair_type = {str(pt): _agg(df[df["pair_type"] == pt]) for pt in sorted(df["pair_type"].dropna().unique())}
    summary = {
        "meta": meta_clean,
        "test_manifest": str(test_manifest),
        "elapsed_sec": round(time.time() - t0, 2),
        "overall": _agg(df),
        "by_site": by_site,
        "by_pair_type": by_pair_type,
    }
    write_json(str(out_dir / "cardiacudc_metrics.json"), summary)
    return summary


@torch.no_grad()
def evaluate_topo_audit(
    register_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    forward_with_inv_fn: Optional[Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, Optional[torch.Tensor]]]],
    test_manifest: Path,
    device: torch.device,
    out_dir: Path,
    meta: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Fast topology & inverse-consistency audit on TED canonical test pairs:
      - 1-direction discrete folding (global & heart ROI)
      - 4-direction discrete folding (Liu et al., IJCV 2024; global & heart ROI)
      - Exact analytical inverse residual ||phi_inv o phi - id||_2 and ||phi o phi_inv - id||_2 (when adapter exposes disp_inv_px)
      - Neural bidirectional Inverse Consistency Error (ICE global & heart ROI)
    """
    ensure_dir(str(out_dir))
    ds = CAMUSInferDataset(str(test_manifest), transforms=None, return_meta=True)
    t0 = time.time()
    rows: List[Dict[str, object]] = []
    has_analytic_inv = False

    for idx in range(len(ds)):
        x, y, xs, ys, m = ds[idx]
        m_t = x.unsqueeze(0).to(device)
        f_t = y.unsqueeze(0).to(device)
        ms_t = xs.unsqueeze(0).to(device).float()
        fs_t = ys.unsqueeze(0).to(device).float()
        heart_f, _ = get_heart_bg_masks(fs_t)
        heart_m, _ = get_heart_bg_masks(ms_t)

        if forward_with_inv_fn is not None:
            disp_fwd, disp_inv = forward_with_inv_fn(m_t, f_t)
        else:
            disp_fwd, disp_inv = register_fn(m_t, f_t), None
        disp_bwd = register_fn(f_t, m_t)

        js = jacobian_stats(disp_fwd, roi_mask=heart_f)
        ice_all, ice_heart = inverse_consistency_error(disp_fwd, disp_bwd, roi_mask=heart_f)

        an_f_all = an_f_heart = an_r_all = an_r_heart = float("nan")
        if disp_inv is not None:
            has_analytic_inv = True
            an_f_all, an_f_heart = inverse_consistency_error(disp_fwd, disp_inv, roi_mask=heart_f)
            an_r_all, an_r_heart = inverse_consistency_error(disp_inv, disp_fwd, roi_mask=heart_m)

        rows.append({
            "pair_name": m["pair_name"],
            "patient_id": m["patient_id"],
            "pair_type": m["pair_type"],
            "fold_pct_global": float(js["fold_ratio"] * 100.0),
            "fold_pct_heart": float(js["fold_ratio_heart"] * 100.0) if np.isfinite(js["fold_ratio_heart"]) else float("nan"),
            "fold_pct_global_4dir": float(js["fold_ratio_4dir"] * 100.0) if np.isfinite(js["fold_ratio_4dir"]) else float("nan"),
            "fold_pct_heart_4dir": float(js["fold_ratio_heart_4dir"] * 100.0) if np.isfinite(js["fold_ratio_heart_4dir"]) else float("nan"),
            "log_jac_std": float(js["log_jac_std"]),
            "ice_px": float(ice_all),
            "ice_heart_px": float(ice_heart),
            "analytic_inv_res_px": float(an_f_all),
            "analytic_inv_res_heart_px": float(an_f_heart),
            "analytic_inv_rev_px": float(an_r_all),
            "analytic_inv_rev_heart_px": float(an_r_heart),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "topo_audit_cases.csv", index=False)
    metric_cols = [c for c in df.columns if c not in ("pair_name", "patient_id", "pair_type")]
    meta_clean = {k: v for k, v in (meta or {}).items() if not callable(v)}
    summary = {
        "meta": meta_clean,
        "test_manifest": str(test_manifest),
        "num_pairs": int(len(df)),
        "num_patients": int(df["patient_id"].nunique()),
        "has_analytic_inverse": bool(has_analytic_inv),
        "elapsed_sec": round(time.time() - t0, 2),
        "overall": {
            c: {
                "mean": float(df[c].dropna().mean()) if df[c].notna().any() else float("nan"),
                "std": float(df[c].dropna().std(ddof=1)) if df[c].notna().sum() > 1 else float("nan"),
                "max": float(df[c].dropna().max()) if df[c].notna().any() else float("nan"),
            }
            for c in metric_cols
        },
        "nonzero_fold_pairs_1dir_heart": int((df["fold_pct_heart"] > 0).sum()),
        "nonzero_fold_pairs_4dir_heart": int((df["fold_pct_heart_4dir"] > 0).sum()),
    }
    write_json(str(out_dir / "topo_audit.json"), summary)
    return summary


# =========================================================
# 6. Analytic Self-Test & Legacy Smoke Test
# =========================================================
def run_self_test():
    """Verify mathematical exactness of composition, per-axis physical EF/length/perimeter, stats, and smoke test."""
    print("=== [1/4] Testing exact backward-warp composition on analytic non-uniform affine flow ===")
    H, W = 64, 64
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    # Analytic test: u1 scales around center, u2 translates by (dy=+3.5, dx=-2.2)
    # Exact composition: u_true(y,x) = u2(y,x) + u1(y + 3.5, x - 2.2)
    u1 = torch.stack([0.15 * (yy - H / 2.0), -0.10 * (xx - W / 2.0)], dim=0).unsqueeze(0)
    u2 = torch.stack([torch.full_like(yy, 3.5), torch.full_like(xx, -2.2)], dim=0).unsqueeze(0)
    u_comp = compose_backward_flows_px(u1, u2)
    u_true = torch.stack([
        3.5 + 0.15 * ((yy + 3.5) - H / 2.0),
        -2.2 - 0.10 * ((xx - 2.2) - W / 2.0),
    ], dim=0).unsqueeze(0)
    flow_err = float((u_comp[:, :, 8:-8, 8:-8] - u_true[:, :, 8:-8, 8:-8]).abs().max().item())
    assert flow_err < 1e-5, f"Analytic composed flow error too high: {flow_err}"

    # Verify exact single-warp fidelity on linear field (< 1e-5) and smooth Gaussian (< 5e-3 bilinear O(h^2))
    ramp0 = (0.01 * yy + 0.02 * xx)[None, None, ...]
    ramp_true = (0.01 * (yy + u_true[0, 0]) + 0.02 * (xx + u_true[0, 1]))[None, None, ...]
    ramp_warp = warp_with_pixel_flow(ramp0, u_comp)
    ramp_err = float((ramp_warp[:, :, 8:-8, 8:-8] - ramp_true[:, :, 8:-8, 8:-8]).abs().max().item())
    assert ramp_err < 1e-5, f"Exact bilinear ramp warp error too high: {ramp_err}"

    def _analytic_blob(y_coord, x_coord):
        return torch.exp(-(((y_coord - 32.0) / 10.0) ** 2 + ((x_coord - 32.0) / 12.0) ** 2))

    img0 = _analytic_blob(yy, xx)[None, None, ...]
    img_true = _analytic_blob(yy + u_true[0, 0], xx + u_true[0, 1])[None, None, ...]
    comp_warp = warp_with_pixel_flow(img0, u_comp)
    seq_warp = warp_with_pixel_flow(warp_with_pixel_flow(img0, u1), u2)
    img_err = float((comp_warp[:, :, 8:-8, 8:-8] - img_true[:, :, 8:-8, 8:-8]).abs().max().item())
    seq_diff = float((seq_warp[:, :, 8:-8, 8:-8] - comp_warp[:, :, 8:-8, 8:-8]).abs().max().item())
    assert img_err < 5e-3 and seq_diff < 1e-2, f"Warp fidelity error: img_err={img_err}, seq_diff={seq_diff}"
    print(f"  PASS: flow_err={flow_err:.2e}, ramp_err={ramp_err:.2e} (<1e-5), blob_err={img_err:.2e}, seq-vs-comp={seq_diff:.2e}")

    print("=== [2/4] Testing per-axis physical (dH_mm, dW_mm) ellipse Area, Length, Volume, Perimeter & EF ===")
    # Anisotropic pixel grid: dH=0.5 mm, dW=0.8 mm. Physical ellipse semi-axes a=30 mm (major), b=15 mm (minor)
    dh, dw = 0.5, 0.8
    H2, W2 = 256, 256
    gy, gx = np.mgrid[0:H2, 0:W2]
    ym = (gy - 128.0) * dh
    xm = (gx - 128.0) * dw
    # Rotate ellipse by 20 degrees to verify rotation invariance!
    ang = np.deg2rad(20.0)
    yr = ym * np.cos(ang) - xm * np.sin(ang)
    xr = ym * np.sin(ang) + xm * np.cos(ang)
    ed_mask = ((yr / 30.0) ** 2 + (xr / 15.0) ** 2 <= 1.0).astype(np.int32)
    es_mask = ((yr / 24.0) ** 2 + (xr / 10.0) ** 2 <= 1.0).astype(np.int32)

    g_ed = compute_lv_geometry_4ch(ed_mask, (dh, dw), lv_class=1)
    g_es = compute_lv_geometry_4ch(es_mask, (dh, dw), lv_class=1)
    true_area_ed = math.pi * 30.0 * 15.0
    true_len_ed = 60.0
    # Ramanujan ellipse perimeter approximation
    h_ram = ((30.0 - 15.0) ** 2) / ((30.0 + 15.0) ** 2)
    true_perim_ed = math.pi * (30.0 + 15.0) * (1.0 + 3.0 * h_ram / (10.0 + math.sqrt(4.0 - 3.0 * h_ram)))
    assert abs(g_ed["area_mm2"] - true_area_ed) / true_area_ed < 0.01
    assert abs(g_ed["length_mm"] - true_len_ed) / true_len_ed < 0.02
    assert abs(g_ed["perimeter_mm"] - true_perim_ed) / true_perim_ed < 0.02
    func = compute_ef_and_strain(g_ed, g_es)
    true_v_ed = (8.0 * (math.pi * 30 * 15) ** 2) / (3.0 * math.pi * 60.0) / 1000.0
    true_v_es = (8.0 * (math.pi * 24 * 10) ** 2) / (3.0 * math.pi * 48.0) / 1000.0
    true_ef = (true_v_ed - true_v_es) / true_v_ed * 100.0
    assert abs(func["ef_pct"] - true_ef) < 1.0, f"EF mismatch: {func['ef_pct']} vs {true_ef}"
    print(f"  PASS: Area={g_ed['area_mm2']:.1f} (true {true_area_ed:.1f}), L={g_ed['length_mm']:.2f} (true {true_len_ed:.2f}), "
          f"Perim={g_ed['perimeter_mm']:.2f} (true {true_perim_ed:.2f}), EF={func['ef_pct']:.2f}% (true {true_ef:.2f}%)")

    print("=== [3/4] Testing Holm-Bonferroni & ICC(2,1) ===")
    adj = holm_bonferroni([0.001, 0.04, 0.02])
    assert abs(adj[0] - 0.003) < 1e-9 and abs(adj[2] - 0.04) < 1e-9 and abs(adj[1] - 0.04) < 1e-9
    icc_perf = compute_icc_2_1(np.array([20, 40, 55, 70]), np.array([20, 40, 55, 70]))
    assert abs(icc_perf - 1.0) < 1e-9
    print(f"  PASS: Holm={adj}, ICC(perfect)={icc_perf:.4f}")

    print("=== [4/4] Smoke testing stats comparison on existing Quantitative_Results_TED ===")
    qroot = REPO_2D / "Quantitative_Results_TED"
    id_dir = qroot / "exp00_identity"
    e4_dir = qroot / "exp04_diff_small_balanced"
    if id_dir.exists() and e4_dir.exists():
        tmp_out = Path(r"F:\tmp") / "smoke_clinical_eval"
        res = run_stats_comparison(
            model_dirs={"Identity": [id_dir], "TransMorphDiff-Small (exp04)": [e4_dir]},
            ref_model="TransMorphDiff-Small (exp04)",
            out_dir=tmp_out,
            is_5fold=False,
        )
        p_pat = res["wilcoxon_tests"]["patient_level"]["dice_after"]["Identity"]["p_holm"]
        p_pair = res["wilcoxon_tests"]["pair_level"]["dice_after"]["Identity"]["p_holm"]
        print(f"  PASS: exp04 vs Identity -> Dice p_Holm(pat N=16)={p_pat:.3e}, p_Holm(pair N=64)={p_pair:.3e}")
        print(f"  Exported smoke tables to {tmp_out}")
    else:
        print("  SKIP: Quantitative_Results_TED dirs not found")


    print("=== [5/5] Testing 4-direction discrete Jacobian (Liu et al., IJCV 2024) ===")
    H3, W3 = 32, 32
    zero_disp = torch.zeros((1, 2, H3, W3), dtype=torch.float32)
    j4_id = jacobian_determinant_4dir_2d(zero_disp)
    assert j4_id.shape == (1, 4, H3 - 2, W3 - 2)
    assert float((j4_id - 1.0).abs().max().item()) < 1e-6
    js_id = jacobian_stats(zero_disp, roi_mask=torch.ones((1, 1, H3, W3)))
    assert js_id["fold_ratio"] == 0.0 and js_id["fold_ratio_4dir"] == 0.0 and js_id["fold_ratio_heart_4dir"] == 0.0

    yy3, xx3 = torch.meshgrid(torch.arange(H3, dtype=torch.float32), torch.arange(W3, dtype=torch.float32), indexing="ij")
    aff_disp = torch.stack([0.15 * yy3, -0.10 * xx3], dim=0).unsqueeze(0)
    j4_aff = jacobian_determinant_4dir_2d(aff_disp)
    assert float((j4_aff - 1.035).abs().max().item()) < 1e-5
    assert jacobian_stats(aff_disp)["fold_ratio_4dir"] == 0.0

    # Single-pixel fold spike at (10, 10): 1-dir (++) at (10,10) sees +3.0 > 0 (misses backward fold at (10,10)!),
    # whereas 4-dir catches backward fold (-1.0 <= 0) cleanly!
    spike = torch.zeros((1, 2, H3, W3), dtype=torch.float32)
    spike[0, 0, 10, 10] = -2.0
    j1_sp = jacobian_determinant_2d(spike)
    j4_sp = jacobian_determinant_4dir_2d(spike)
    assert float(j1_sp[0, 10, 10].item()) > 0.0
    assert float(j4_sp[0, :, 9, 9].min().item()) <= 0.0
    roi_pt = torch.zeros((1, 1, H3, W3), dtype=torch.float32)
    roi_pt[0, 0, 10, 10] = 1.0
    js_sp = jacobian_stats(spike, roi_mask=roi_pt)
    assert js_sp["fold_ratio_heart"] == 0.0 and js_sp["fold_ratio_heart_4dir"] == 1.0
    print(f"  PASS: Identity=1.0, Affine=1.035, Spike@(10,10) 1-dir_ROI={js_sp['fold_ratio_heart']:.1f} vs 4-dir_ROI={js_sp['fold_ratio_heart_4dir']:.1f}")


# =========================================================
# CLI Entrypoint
# =========================================================
def build_argparser():
    p = argparse.ArgumentParser("Clinical & Statistical Evaluation Suite (MASTER_PROTOCOL.md)")
    p.add_argument("--mode", type=str, required=True, choices=["stats", "clinical", "stress", "camus_4c", "cardiacudc", "topo_audit", "self_test"])
    # Shared
    p.add_argument("--out_dir", type=str, default=r"F:\tmp\clinical_eval_out")
    p.add_argument("--gpu", type=int, default=0)
    # Stats mode
    p.add_argument("--model_spec", type=str, nargs="*", default=[],
                   help="One or more 'DisplayName=dir1[,dir2,...]' specs (comma-separated dirs for 5-fold CV)")
    p.add_argument("--ref_model", type=str, default=None, help="Reference model DisplayName for Wilcoxon tests")
    p.add_argument("--is_5fold", action="store_true")
    # Clinical / Stress model loader
    p.add_argument("--identity", action="store_true")
    p.add_argument("--exp_dir", type=str, default=None)
    p.add_argument("--ckpt_name", type=str, default=None)
    p.add_argument("--backbone", type=str, default=None)
    p.add_argument("--model_key", type=str, default=None)
    p.add_argument("--flow_smooth_sigma", type=float, default=None)
    p.add_argument("--baseline_name", type=str, default=None)
    p.add_argument("--proposed_exp_dir", type=str, default=None)
    p.add_argument("--cycles_manifest", type=str,
                   default=r"F:\Project\TransMorph\data\TED\TED_2D_5fold\canonical\test_cycles.jsonl")
    p.add_argument("--test_manifest", type=str,
                   default=r"F:\Project\TransMorph\data\TED\TED_2D_phases\test_pairs.jsonl")
    p.add_argument("--sigmas", type=float, nargs="*", default=[0.0, 0.15, 0.30, 0.45])
    p.add_argument("--seed", type=int, default=2026)
    return p


def main():
    args = build_argparser().parse_args()
    if args.mode == "self_test":
        run_self_test()
        return

    out_dir = Path(args.out_dir)
    if args.mode == "stats":
        if not args.model_spec:
            raise ValueError("--model_spec is required in stats mode (e.g. 'Ours=dir1' 'Base=dir2')")
        model_dirs: Dict[str, List[Path]] = {}
        for spec in args.model_spec:
            name, paths_str = spec.split("=", 1)
            model_dirs[name.strip()] = [Path(x.strip()) for x in paths_str.split(",") if x.strip()]
        ref = args.ref_model or list(model_dirs.keys())[-1]
        res = run_stats_comparison(model_dirs, ref_model=ref, out_dir=out_dir, is_5fold=args.is_5fold)
        print(f"Stats comparison complete -> {out_dir}")
        print((out_dir / "table_comparison.md").read_text(encoding="utf-8"))
        return

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    need_inv = (args.mode == "topo_audit")
    reg_fn, meta = build_register_fn(
        device=device,
        identity=args.identity,
        exp_dir=args.exp_dir,
        ckpt_name=args.ckpt_name,
        backbone=args.backbone,
        model_key=args.model_key,
        flow_smooth_sigma=args.flow_smooth_sigma,
        baseline_name=args.baseline_name,
        proposed_exp_dir=args.proposed_exp_dir,
        return_inverse=need_inv,
    )

    if args.mode == "clinical":
        res = evaluate_clinical_cycles(reg_fn, Path(args.cycles_manifest), device=device, out_dir=out_dir, meta=meta)
        tr = res["tracking"]
        efm = res["ef_direct_vs_gt_mask"]
        efc = res["ef_direct_vs_cfg"]
        print(
            f"[Clinical Eval] N={res['num_patients']} | CycleMeanDice={tr['cycle_mean_dice']['mean']:.4f} | "
            f"ES_Prop_Dice={tr['es_prop_dice']['mean']:.4f} (HD95={tr['es_prop_hd95_mm']['mean']:.2f}mm) | "
            f"ClosureDice={tr['closure_dice']['mean']:.4f}, Drift={tr['closure_drift_mm']['mean']:.2f}mm | "
            f"EF_MAE(vsMask)={efm['mae']:.2f}% (r={efm['pearson_r']:.3f}), EF_MAE(vsCfg)={efc['mae']:.2f}%"
        )
        return

    if args.mode == "stress":
        res = evaluate_speckle_stress(
            reg_fn, Path(args.test_manifest), device=device, out_dir=out_dir,
            sigmas=args.sigmas, seed=args.seed, meta=meta,
        )
        print(f"[Stress Test] Saved to {out_dir / 'stress_test.json'}")
        for cname, st in res["conditions"].items():
            print(f"  [{cname:13s}] Dice={st['dice_mean']:.4f}±{st['dice_std']:.4f} | "
                  f"HD95={st['hd95_mm_mean']:.2f}mm | Fold%_H={st['fold_heart_pct']:.3f}%")
        return

    if args.mode == "camus_4c":
        res = evaluate_camus_4c(reg_fn, Path(args.test_manifest), device=device, out_dir=out_dir, meta=meta)
        ov = res["overall"]
        print(
            f"[CAMUS 4-Class Zero-Shot] N={res['num_patients']}p ({res['num_pairs']} pairs) | "
            f"LV+Myo={ov['dice_lv_myo_after']['mean']:.4f} (LV={ov['dice_lv_after']['mean']:.4f}, Myo={ov['dice_myo_after']['mean']:.4f}) | "
            f"Unseen LA={ov['dice_la_before']['mean']:.4f}->{ov['dice_la_after']['mean']:.4f} (HD95={ov['hd95_mm_la_after']['mean']:.2f}mm) | "
            f"Fold_H={ov['fold_ratio_heart']['mean']*100:.3f}%"
        )
        return

    if args.mode == "cardiacudc":
        manifest = Path(args.test_manifest)
        if str(args.test_manifest).endswith("TED_2D_phases\\test_pairs.jsonl"):
            cand = Path(r"F:\Project\TransMorph\data\CardiacUDC_ext\cardiacudc_pairs.jsonl")
            if cand.exists():
                manifest = cand
        res = evaluate_cardiacudc(reg_fn, manifest, device=device, out_dir=out_dir, meta=meta)
        ov = res["overall"]
        print(
            f"[CardiacUDC Zero-Shot] N={ov['num_videos']} videos ({ov['num_pairs']} pairs) | "
            f"4-Ch={ov['dice_4ch_after']['mean']:.4f} | LV={ov['dice_lv_after']['mean']:.4f} | "
            f"Unseen-3Ch={ov['dice_unseen_3ch_after']['mean']:.4f} "
            f"(LA={ov['dice_la_after']['mean']:.4f}, RA={ov['dice_ra_after']['mean']:.4f}, RV={ov['dice_rv_after']['mean']:.4f}) | "
            f"FoldH(1d/4d)={ov['fold_pct_heart']['mean']:.3f}%/{ov['fold_pct_heart_4dir']['mean']:.3f}% | "
            f"LV_FAC_MAE={ov['lv_fac_mae_vs_gt']:.2f}%"
        )
        for sname, sdict in res["by_site"].items():
            print(
                f"  [Site {sname}] N={sdict['num_videos']}v ({sdict['num_pairs']}p) | "
                f"4-Ch={sdict['dice_4ch_after']['mean']:.4f}, LV={sdict['dice_lv_after']['mean']:.4f}, "
                f"Unseen-3Ch={sdict['dice_unseen_3ch_after']['mean']:.4f}, "
                f"FoldH_4d={sdict['fold_pct_heart_4dir']['mean']:.3f}%, FAC_MAE={sdict['lv_fac_mae_vs_gt']:.2f}%"
            )
        return

    if args.mode == "topo_audit":
        res = evaluate_topo_audit(
            reg_fn,
            meta.get("forward_with_inv_fn"),
            Path(args.test_manifest),
            device=device,
            out_dir=out_dir,
            meta=meta,
        )
        ov = res["overall"]
        print(
            f"[Topology & Inverse Audit] N={res['num_patients']}p ({res['num_pairs']} pairs) | "
            f"FoldH_1d={ov['fold_pct_heart']['mean']:.4f}% ({res['nonzero_fold_pairs_1dir_heart']}/{res['num_pairs']}) | "
            f"FoldH_4d={ov['fold_pct_heart_4dir']['mean']:.4f}% ({res['nonzero_fold_pairs_4dir_heart']}/{res['num_pairs']}) | "
            f"ICE_H={ov['ice_heart_px']['mean']:.3f}px | "
            f"AnalyticInv_H={ov['analytic_inv_res_heart_px']['mean']:.4f}px (has_inv={res['has_analytic_inverse']})"
        )


if __name__ == "__main__":
    main()
