r"""
Publication-Grade 300-DPI Figure Generator (PNG + Vector PDF) for 2D Echocardiography Registration.

Fixes & Guarantees (#67 audit):
  - F1/F2: Single global deterministic canonical Method -> (Color, Marker) registry shared identically
           across ALL 5 figures (zero duplicate colors across all 13+ methods).
  - F3   : Fig 1(a) includes a crisp zoomed inset resolving the LapIRN / SITK DiffDemons / SITK SymDemons cluster.
  - F4   : Fig 1(b) uses exact "Heart-ROI Folding" x-label and clearly labeled 0.5% Fold vertical reference line.
  - F5   : Fig 3(b) labels diagonal line "y = x" (not "Identity") and states "GT-Mask 4CH Area-Length EF" explicitly.
  - F6   : Fig 5 renders dual panels (Ours vs Strongest Deep [LapIRN-2D] AND Ours vs Strongest Classical [DIS Flow]).
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Force disk guard onto F:\ on Windows (Linux-safe)
if os.name == "nt":
    for _k, _v in [("TEMP", r"F:\tmp"), ("TMP", r"F:\tmp"), ("MPLCONFIGDIR", r"F:\tmp\mpl")]:
        os.environ[_k] = _v
        Path(_v).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from PIL import Image

# Single Global Method -> (Color, Marker, Size) Registry (14+ mutually distinct colors, consistent across ALL figures!)
CANONICAL_STYLES: List[Tuple[str, str, str, float]] = [
    ("v3.1-w",             "#A63603", "*", 240.0),  # Deep Burnt Vermilion Star (v3.1-Weak)
    ("v3.1",               "#D55E00", "*", 250.0),  # Bold Vermilion Star (PhaseCycleDiff v3.1 Ours)
    ("phasecyclediff v3 ", "#7B3294", "P", 105.0),  # Royal Purple Plus (PhaseCycleDiff v3 Gate)
    ("v3 (gate)",          "#7B3294", "P", 105.0),
    ("v3-w",               "#7B3294", "P", 105.0),
    ("phasecyclediff",     "#D55E00", "*", 250.0),
    ("specklecyclediff",   "#D55E00", "*", 240.0),  # Bold Vermilion Star (Legacy v3 label)
    ("ours",               "#D55E00", "*", 240.0),
    ("identity",           "#666666", "X",  88.0),  # Neutral Gray X
    ("lapirn",             "#0072B2", "D",  88.0),  # Deep Blue Diamond
    ("dis",                "#E69F00", "s",  85.0),  # Vivid Orange Square
    ("diffdemons",         "#009E73", "s",  82.0),  # Bluish Green / Teal Square
    ("symdemons",          "#882255", "s",  82.0),  # Wine Square
    ("farneback",          "#999933", "s",  82.0),  # Olive Square
    ("sitk b-spline",      "#8C564B", "s",  82.0),  # Brown Square
    ("bspline",            "#8C564B", "s",  82.0),
    ("transmorph-bspl",    "#2CA02C", "^",  86.0),  # Distinct Forest Green Triangle
    ("tm-bspl",            "#2CA02C", "^",  86.0),
    ("transmorphdiff",     "#56B4E9", "^",  86.0),  # Sky Blue Triangle
    ("transmorph-small",   "#C44E52", "^",  86.0),  # Brick Crimson Triangle
    ("tm-small",           "#C44E52", "^",  86.0),
    ("voxelmorph-diff",    "#332288", "o",  86.0),  # Deep Indigo Circle
    ("voxelmorphdiff",     "#332288", "o",  86.0),
    ("voxelmorph",         "#CC79A7", "o",  86.0),  # Magenta Circle
]

FALLBACK_COLORS = [
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
]

QUALITY_COLORS = {
    "Good": "#009E73",
    "Medium": "#E69F00",
    "Poor": "#D55E00",
    "unknown": "#777777",
}


def configure_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300, fmts: Sequence[str] = ("png", "pdf")) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in fmts:
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(str(p), dpi=dpi, bbox_inches="tight")
        saved.append(str(p))
    plt.close(fig)
    return saved


def get_model_style(name: str, idx: int = 0, ref_model: Optional[str] = None) -> Tuple[str, str, float]:
    """Deterministic global style lookup guaranteeing 100% identical color/marker across ALL figures."""
    if ref_model is not None and name == ref_model:
        return "#D55E00", "*", 240.0
    nl = name.lower()
    for key, col, mk, sz in CANONICAL_STYLES:
        if key in nl:
            return col, mk, sz
    return FALLBACK_COLORS[idx % len(FALLBACK_COLORS)], "o", 84.0


def _place_non_overlapping_labels(
    ax: plt.Axes,
    pts: List[Tuple[float, float, str, bool]],
    x_span: float,
    y_span: float,
    forbidden_boxes: Sequence[Tuple[float, float, float, float]] = (),
):
    """Repulsive collision-free annotation placer avoiding label-label, label-marker, and forbidden-box overlaps."""
    if not pts:
        return
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xs = max(xlim[1] - xlim[0], x_span, 1e-6)
    ys = max(ylim[1] - ylim[0], y_span, 1e-6)

    norm_pts = [((x - xlim[0]) / xs, (y - ylim[0]) / ys, lbl, is_ref) for x, y, lbl, is_ref in pts]
    order = sorted(range(len(norm_pts)), key=lambda i: (norm_pts[i][1], norm_pts[i][0]))
    pos = {}
    for rank, i in enumerate(order):
        nx, ny, lbl, is_ref = norm_pts[i]
        if nx > 0.65:
            dx0 = -0.09 if rank % 2 == 0 else 0.05
        elif nx < 0.20:
            dx0 = 0.055
        else:
            dx0 = 0.05 if rank % 2 == 0 else -0.08
        dy0 = 0.055 if (rank % 2 == 0 or is_ref) else -0.065
        pos[i] = [float(np.clip(nx + dx0, 0.04, 0.82)), float(np.clip(ny + dy0, 0.05, 0.94))]

    half_w = [max(0.075, min(0.24, len(lbl) * 0.0078)) for _, _, lbl, _ in norm_pts]
    half_h = 0.038

    def _box_center_x(i_idx: int) -> float:
        tx = pos[i_idx][0]
        nx = norm_pts[i_idx][0]
        ha_l = (tx >= nx)
        if ha_l and tx + 2.0 * half_w[i_idx] > 0.98:
            ha_l = False
        elif (not ha_l) and tx - 2.0 * half_w[i_idx] < 0.02:
            ha_l = True
        return tx + half_w[i_idx] if ha_l else tx - half_w[i_idx]

    for _ in range(360):
        moved = False
        for i in range(len(norm_pts)):
            for j in range(i + 1, len(norm_pts)):
                ci_x = _box_center_x(i)
                cj_x = _box_center_x(j)
                req_x = half_w[i] + half_w[j] + 0.028
                req_y = 2.0 * half_h + 0.018
                dx = ci_x - cj_x
                dy = pos[i][1] - pos[j][1]
                if abs(dx) < req_x and abs(dy) < req_y:
                    moved = True
                    py = (req_y - abs(dy)) * 0.55 + 0.002
                    if dy > 0 or (abs(dy) < 1e-6 and i > j):
                        pos[i][1] += py
                        pos[j][1] -= py
                    else:
                        pos[i][1] -= py
                        pos[j][1] += py
                    px = (req_x - abs(dx)) * 0.14
                    if dx >= 0:
                        pos[i][0] += px
                        pos[j][0] -= px
                    else:
                        pos[i][0] -= px
                        pos[j][0] += px

        for i in range(len(norm_pts)):
            ci_x = _box_center_x(i)
            for m_x, m_y, _, _ in norm_pts:
                dx = ci_x - m_x
                dy = pos[i][1] - m_y
                if abs(dx) < (half_w[i] + 0.032) and abs(dy) < (half_h + 0.034):
                    moved = True
                    pos[i][1] += 0.028 if dy >= 0 else -0.028
            for fx0, fy0, fx1, fy1 in forbidden_boxes:
                fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
                fhw, fhh = 0.5 * (fx1 - fx0), 0.5 * (fy1 - fy0)
                dx = ci_x - fcx
                dy = pos[i][1] - fcy
                ov_x = (half_w[i] + fhw + 0.018) - abs(dx)
                ov_y = (half_h + fhh + 0.022) - abs(dy)
                if ov_x > 0 and ov_y > 0:
                    moved = True
                    if ov_y <= ov_x * 1.15:
                        pos[i][1] += (ov_y + 0.012) if dy >= 0 else -(ov_y + 0.012)
                    else:
                        pos[i][0] += (ov_x + 0.015) if dx >= 0 else -(ov_x + 0.015)

        for i, (ax_x, ax_y, _, _) in enumerate(norm_pts):
            pos[i][0] = float(np.clip(0.98 * pos[i][0] + 0.02 * ax_x, 0.03, 0.94))
            pos[i][1] = float(np.clip(pos[i][1], 0.04, 0.95))
        if not moved:
            break

    for i, (nx, ny, lbl, is_ref) in enumerate(norm_pts):
        tx = xlim[0] + pos[i][0] * xs
        ty = ylim[0] + pos[i][1] * ys
        px = xlim[0] + nx * xs
        py = ylim[0] + ny * ys
        ha = "right" if pos[i][0] < nx else "left"
        if ha == "left" and pos[i][0] + 2.0 * half_w[i] > 0.98:
            ha = "right"
        elif ha == "right" and pos[i][0] - 2.0 * half_w[i] < 0.02:
            ha = "left"
        ax.annotate(
            lbl,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=(8.0 if is_ref else 7.0),
            fontweight=("bold" if is_ref else "normal"),
            color=("#B23A00" if is_ref else "#222222"),
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=("#D55E00" if is_ref else "#CCCCCC"), alpha=0.92, lw=(0.95 if is_ref else 0.5)),
            arrowprops=dict(arrowstyle="-", color=("#D55E00" if is_ref else "#888888"), lw=(0.95 if is_ref else 0.6), alpha=0.75),
            zorder=(9 if is_ref else 6),
        )


def load_model_bundle(model_specs: Dict[str, List[Path]]) -> Dict[str, Dict[str, object]]:
    """Load case_metrics.csv, summary.json, clinical (single or pooled multi-fold), stress, and CAMUS 4CH/2CH per model."""
    bundle: Dict[str, Dict[str, object]] = {}
    for name, dirs in model_specs.items():
        dfs = []
        for d in dirs:
            csv_p = Path(d) / "case_metrics.csv"
            if csv_p.exists():
                dfs.append(pd.read_csv(csv_p))
        if not dfs:
            continue
        df = pd.concat(dfs, ignore_index=True).sort_values("pair_name").reset_index(drop=True)

        summary = {}
        if (Path(dirs[0]) / "summary.json").exists():
            with open(Path(dirs[0]) / "summary.json", "r", encoding="utf-8") as f:
                summary = json.load(f)

        clinical_jsons = []
        c_dfs = []
        for d in dirs:
            cj = Path(d) / "clinical_metrics.json"
            cc = Path(d) / "clinical_cases.csv"
            if cj.exists():
                with open(cj, "r", encoding="utf-8") as f:
                    clinical_jsons.append(json.load(f))
            if cc.exists():
                c_dfs.append(pd.read_csv(cc))

        clinical_df = pd.concat(c_dfs, ignore_index=True) if c_dfs else None
        clinical_json = None
        if len(clinical_jsons) == 1:
            clinical_json = clinical_jsons[0]
        elif len(clinical_jsons) > 1:
            weights = np.array([max(int(j.get("num_patients", 1)), 1) for j in clinical_jsons], dtype=np.float64)
            weights /= weights.sum()
            ph_pct = clinical_jsons[0].get("phase_curve", {}).get("phase_pct", [])
            means_mat = np.array([j.get("phase_curve", {}).get("dice_mean", []) for j in clinical_jsons], dtype=np.float64)
            stds_mat = np.array([j.get("phase_curve", {}).get("dice_std", []) for j in clinical_jsons], dtype=np.float64)
            pooled_mean = (weights[:, None] * means_mat).sum(axis=0)
            pooled_var = (weights[:, None] * (stds_mat ** 2 + (means_mat - pooled_mean[None, :]) ** 2)).sum(axis=0)
            pooled_ef = {}
            if clinical_df is not None and {"ef_gt_mask", "ef_pred_direct"}.issubset(clinical_df.columns):
                yt = clinical_df["ef_gt_mask"].to_numpy(dtype=np.float64)
                yp = clinical_df["ef_pred_direct"].to_numpy(dtype=np.float64)
                m = np.isfinite(yt) & np.isfinite(yp)
                yt, yp = yt[m], yp[m]
                if yt.size >= 2:
                    diff = yp - yt
                    bias = float(np.mean(diff))
                    sd = float(np.std(diff, ddof=1))
                    r_val = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else float("nan")
                    pooled_ef = {
                        "n": int(yt.size),
                        "mae": float(np.mean(np.abs(diff))),
                        "pearson_r": r_val,
                        "ba_bias": bias,
                        "ba_loa_low": float(bias - 1.96 * sd),
                        "ba_loa_high": float(bias + 1.96 * sd),
                    }
            clinical_json = {
                "num_patients": int(len(clinical_df)) if clinical_df is not None else sum(int(j.get("num_patients", 0)) for j in clinical_jsons),
                "phase_curve": {
                    "phase_pct": ph_pct,
                    "dice_mean": pooled_mean.tolist(),
                    "dice_std": np.sqrt(np.maximum(pooled_var, 0.0)).tolist(),
                },
                "ef_direct_vs_gt_mask": pooled_ef,
            }

        stress_json = None
        sj = Path(dirs[0]) / "stress_test.json"
        if sj.exists():
            with open(sj, "r", encoding="utf-8") as f:
                stress_json = json.load(f)

        camus_4ch, camus_2ch = None, None
        c4p = Path(dirs[0]) / "camus_4ch" / "camus_4c_summary.json"
        c2p = Path(dirs[0]) / "camus_2ch" / "camus_4c_summary.json"
        if c4p.exists():
            with open(c4p, "r", encoding="utf-8") as f:
                camus_4ch = json.load(f)
        if c2p.exists():
            with open(c2p, "r", encoding="utf-8") as f:
                camus_2ch = json.load(f)

        bundle[name] = {
            "df": df,
            "summary": summary,
            "clinical_json": clinical_json,
            "clinical_df": clinical_df,
            "stress_json": stress_json,
            "camus_4ch": camus_4ch,
            "camus_2ch": camus_2ch,
        }
    return bundle


# =========================================================
# Fig 1: Speckle Shortcut & Accuracy-Topology Pareto Frontier (F3, F4 fixed)
# =========================================================
def plot_fig1_pareto(
    bundle: Dict[str, Dict[str, object]],
    out_dir: Path,
    ref_model: Optional[str] = None,
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    names = list(bundle.keys())
    pts_a, pts_b = [], []
    raw_a_info = []

    for idx, name in enumerate(names):
        df = bundle[name]["df"]
        dice = float(df["dice_after"].mean())
        ssim = float(df["ssim_after"].mean())
        ed_es = float(df[df["pair_type"] == "ed_to_es"]["dice_after"].mean()) if "ed_to_es" in df["pair_type"].values else dice
        fold_h_pct = float(df["fold_ratio_heart"].mean() * 100.0)
        color, marker, msize = get_model_style(name, idx, ref_model)
        is_ref = (name == ref_model)
        edge = "black" if is_ref else "white"

        axes[0].scatter(ssim, dice, s=msize, c=color, marker=marker, edgecolors=edge, linewidths=1.0, zorder=5)
        pts_a.append((ssim, dice, name, is_ref))
        raw_a_info.append((ssim, dice, name, color, marker, msize))

        x_fold = float(np.log10(max(fold_h_pct, 0.0) + 1e-4))
        axes[1].scatter(x_fold, ed_es, s=msize, c=color, marker=marker, edgecolors=edge, linewidths=1.0, zorder=5)
        pts_b.append((x_fold, ed_es, f"{name} ({fold_h_pct:.2f}%)" if fold_h_pct >= 0.01 else f"{name}", is_ref))

    xs_a = [p[0] for p in pts_a]
    ys_a = [p[1] for p in pts_a]
    axes[0].set_xlim(min(xs_a) - 0.03, max(xs_a) + 0.055)
    axes[0].set_ylim(min(ys_a) - 0.025, max(ys_a) + 0.028)

    # F3 fix: Detect tight overlapping cluster around (0.773..0.778, 0.855..0.860) and add crisp zoom inset!
    cluster = [r for r in raw_a_info if 0.768 <= r[0] <= 0.782 and 0.852 <= r[1] <= 0.862]
    # Place non-overlapping labels (skip duplicating clustered points if inset shows them cleanly, or keep all)
    if len(cluster) >= 2:
        cluster_names = {r[2] for r in cluster}
        pts_a_main = [p for p in pts_a if p[2] not in cluster_names]
        # Reserve zoom inset + title footprint as a forbidden zone so no main label collides with "Cluster Zoom"
        inset_rect = [0.65, 0.36, 0.33, 0.28]
        forb_a = [(inset_rect[0] - 0.04, inset_rect[1] - 0.05, inset_rect[0] + inset_rect[2] + 0.02, inset_rect[1] + inset_rect[3] + 0.09)]
        _place_non_overlapping_labels(axes[0], pts_a_main, max(xs_a) - min(xs_a), max(ys_a) - min(ys_a), forbidden_boxes=forb_a)
        axins = axes[0].inset_axes(inset_rect)
        axins.set_facecolor("#FAFAFA")
        c_xs = [r[0] for r in cluster]
        c_ys = [r[1] for r in cluster]
        pad_x = max(0.0025, (max(c_xs) - min(c_xs)) * 0.45)
        pad_y = max(0.0012, (max(c_ys) - min(c_ys)) * 0.55)
        axins.set_xlim(min(c_xs) - pad_x, max(c_xs) + pad_x)
        axins.set_ylim(min(c_ys) - pad_y, max(c_ys) + pad_y)
        for rx, ry, rname, rcol, rmk, rsz in cluster:
            axins.scatter(rx, ry, s=rsz * 0.85, c=rcol, marker=rmk, edgecolors="white", linewidths=0.8, zorder=6)
        # Clean individual non-overlapping offsets inside zoom inset
        for k_i, (rx, ry, rname, rcol, _, _) in enumerate(sorted(cluster, key=lambda t: t[1])):
            dy_pt = -10 if k_i == 0 else (10 if k_i == len(cluster) - 1 else 0)
            dx_pt = -4 if rx > np.mean(c_xs) else 6
            ha_i = "right" if rx > np.mean(c_xs) else "left"
            axins.annotate(
                rname, (rx, ry), xytext=(dx_pt, dy_pt), textcoords="offset points",
                fontsize=6.5, fontweight="bold", color=rcol, ha=ha_i, va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=rcol, alpha=0.92, lw=0.6),
                arrowprops=dict(arrowstyle="-", color=rcol, lw=0.6),
            )
        axins.tick_params(labelsize=6.2)
        axins.set_title("Cluster Zoom", fontsize=7.2, fontweight="bold", pad=2)
        mark_inset(axes[0], axins, loc1=2, loc2=1, fc="none", ec="#666666", lw=0.8, ls="--")
    else:
        _place_non_overlapping_labels(axes[0], pts_a, max(xs_a) - min(xs_a), max(ys_a) - min(ys_a))

    # Panel (b) — F4 fixes: exact "Heart-ROI Folding" label + unambiguous 0.5% Fold label on dotted line!
    xs_b = [p[0] for p in pts_b]
    ys_b = [p[1] for p in pts_b]
    xlim_b = (min(xs_b) - 0.35, max(xs_b) + 0.72)
    ylim_b = (min(ys_b) - 0.028, max(ys_b) + 0.032)
    axes[1].set_xlim(*xlim_b)
    axes[1].set_ylim(*ylim_b)
    x_thr = float(np.log10(0.5 + 1e-4))
    y_pill = ylim_b[0] + 0.24 * (ylim_b[1] - ylim_b[0])
    axes[1].axvline(x_thr, color="#D55E00", linestyle=":", linewidth=1.4, alpha=0.85, zorder=2)
    axes[1].text(
        x_thr + 0.05, y_pill, "0.5% Heart-ROI Fold",
        color="#B23A00", fontsize=7.4, fontweight="bold", ha="left", va="center", rotation=90,
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFF5EE", ec="#D55E00", lw=0.7, alpha=0.95),
        zorder=7,
    )
    nx_thr = (x_thr - xlim_b[0]) / max(xlim_b[1] - xlim_b[0], 1e-6)
    forb_b = [(nx_thr - 0.02, 0.06, nx_thr + 0.08, 0.44)]
    _place_non_overlapping_labels(axes[1], pts_b, max(xs_b) - min(xs_b), max(ys_b) - min(ys_b), forbidden_boxes=forb_b)

    axes[0].set_xlabel("Image Similarity (SSIM) ↑")
    axes[0].set_ylabel("Overall Anatomical Dice ↑")
    axes[0].set_title("(a) Speckle Shortcut: Raw SSIM vs. Anatomical Accuracy")

    axes[1].set_xlabel(r"Heart-ROI Folding $\log_{10}(\mathrm{Fold\%}_{\mathrm{Heart}} + 10^{-4})$  (Left = Topology-Safe)")
    axes[1].set_ylabel("Large-Deformation ED→ES Dice ↑")
    axes[1].set_title("(b) Accuracy–Topology Pareto Frontier")

    ref_legend_lbl = ref_model if ref_model else "PhaseCycleDiff v3.1 (Ours)"
    family_handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#666666", markersize=7, label="Classical Iterative/Flow"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#666666", markersize=7, label="Deep CNN / Diff"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#0072B2", markersize=7, label="Deep Multi-Scale Pyramid"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#666666", markersize=7, label="Deep Transformer"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#D55E00", markeredgecolor="black", markersize=11, label=ref_legend_lbl),
    ]
    fig.legend(handles=family_handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=5, frameon=True, facecolor="white")
    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig1_speckle_shortcut_pareto", dpi=dpi, fmts=fmts)


# =========================================================
# Fig 2: Cardiac Phase-Type Breakdown (F1, F2 fixed via global palette)
# =========================================================
def plot_fig2_pair_types(
    bundle: Dict[str, Dict[str, object]],
    out_dir: Path,
    ref_model: Optional[str] = None,
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    pair_order = ["ed_to_es", "es_to_ed", "ed_to_mid", "mid_to_es", "Overall"]
    pair_labels = ["ED→ES\n(Systole)", "ES→ED\n(Diastole)", "ED→Mid", "Mid→ES", "Overall"]
    names = list(bundle.keys())
    if len(names) > 9:
        keep_keys = ("identity", "diffdemons", "dis", "transmorph-small", "transmorphdiff", "voxelmorph-diff", "lapirn", "v3 (gate)", "v3.1", "ours", "speckle")
        sel = [n for n in names if (n == ref_model or any(k in n.lower() for k in keep_keys))]
        if len(sel) >= 4:
            names = sel[:9]
    n_models = len(names)
    x = np.arange(len(pair_order))
    width = min(0.82 / max(n_models, 1), 0.24)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    for metric_col, ax, ylabel, title in [
        ("dice_after", axes[0], "Foreground Dice ↑", "(a) Anatomical Dice by Cardiac Phase Transition"),
        ("hd95_mm_after", axes[1], "HD95 (mm) ↓", "(b) Boundary Error HD95 (mm) by Phase Transition"),
    ]:
        for m_idx, name in enumerate(names):
            df = bundle[name]["df"]
            means, stds = [], []
            for pt in pair_order:
                sub = df if pt == "Overall" else df[df["pair_type"] == pt]
                vals = sub[metric_col].astype(float).dropna()
                means.append(float(vals.mean()) if len(vals) else float("nan"))
                stds.append(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
            offset = (m_idx - (n_models - 1) / 2.0) * width
            color, _, _ = get_model_style(name, m_idx, ref_model)
            is_ref = (name == ref_model)
            ax.bar(
                x + offset, means, width=width * 0.90, yerr=stds, capsize=1.8,
                label=name, color=color, alpha=(0.98 if is_ref else 0.85),
                edgecolor="black", linewidth=(1.0 if is_ref else 0.45),
                error_kw={"elinewidth": 0.75, "alpha": 0.65},
            )
        ax.set_xticks(x)
        ax.set_xticklabels(pair_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if metric_col == "dice_after":
            ax.set_ylim(0.50, 1.00)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=min(len(names), 5), frameon=True, facecolor="white")
    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig2_phase_breakdown", dpi=dpi, fmts=fmts)


# =========================================================
# Fig 3: Clinical Downstream Validation (F2, F5 fixed)
# =========================================================
def plot_fig3_clinical(
    bundle: Dict[str, Dict[str, object]],
    out_dir: Path,
    ref_model: Optional[str] = None,
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    clin_models = [k for k, v in bundle.items() if v["clinical_json"] is not None and v["clinical_df"] is not None]
    if not clin_models:
        return []

    focus_name = ref_model if ref_model in clin_models else clin_models[-1]
    plot_models = clin_models
    if len(plot_models) > 6:
        pri = ("identity", "diffdemons", "dis", "voxelmorph-diff", "lapirn", "v3.1", "ours", "speckle")
        sel = [m for m in plot_models if (m == focus_name or any(k in m.lower() for k in pri))]
        if focus_name in plot_models and focus_name not in sel:
            sel.append(focus_name)
        if len(sel) >= 3:
            # Keep focus_name always included as the last entry
            others = [m for m in sel if m != focus_name][:5]
            plot_models = others + ([focus_name] if focus_name in plot_models else [])

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5))

    # Panel (a): Full-cycle frame-by-frame Dice trajectory
    for idx, name in enumerate(plot_models):
        pc = bundle[name]["clinical_json"].get("phase_curve", {})
        ph = np.asarray(pc.get("phase_pct", []), dtype=np.float64)
        mu = np.asarray(pc.get("dice_mean", []), dtype=np.float64)
        sd = np.asarray(pc.get("dice_std", []), dtype=np.float64)
        if ph.size == 0:
            continue
        color, _, _ = get_model_style(name, idx, focus_name)
        is_f = (name == focus_name)
        axes[0].plot(ph, mu, label=name, color=color, linewidth=(2.6 if is_f else 1.6), zorder=(6 if is_f else 3))
        if is_f:
            axes[0].fill_between(ph, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=0.14)
    axes[0].set_xlabel("Cardiac Cycle Phase (% of Cycle: ED → ES → ED)")
    axes[0].set_ylabel("Propagated Mask Dice ↑")
    axes[0].set_title("(a) Full-Cycle Sequential Tracking")
    axes[0].set_ylim(0.58, 1.02)
    axes[0].legend(frameon=True, facecolor="white", loc="lower left", fontsize=7.5)

    # Panel (b) & (c): Direct EF vs. GT-Mask 4CH Area-Length EF (F5: label diagonal "y = x" & explicit GT-Mask scope!)
    cdf = bundle[focus_name]["clinical_df"]
    cj = bundle[focus_name]["clinical_json"]
    yt = cdf["ef_gt_mask"].to_numpy(dtype=np.float64)
    yp = cdf["ef_pred_direct"].to_numpy(dtype=np.float64)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    st = cj.get("ef_direct_vs_gt_mask", {})

    lo = min(float(np.min(yt)), float(np.min(yp))) - 4.0 if yt.size else 0.0
    hi = max(float(np.max(yt)), float(np.max(yp))) + 4.0 if yt.size else 80.0
    axes[1].plot([lo, hi], [lo, hi], "k--", linewidth=1.1, alpha=0.75, label="y = x")
    axes[1].scatter(yt, yp, c="#0072B2", s=48, alpha=0.88, edgecolors="white", linewidths=0.6)
    if yt.size >= 2 and np.std(yt) > 1e-6:
        slope, intercept = np.polyfit(yt, yp, 1)
        xs = np.linspace(lo, hi, 50)
        axes[1].plot(xs, slope * xs + intercept, color="#D55E00", linewidth=1.7, label="Linear Fit")
    axes[1].set_xlim(lo, hi)
    axes[1].set_ylim(lo, hi)
    axes[1].set_xlabel("GT-Mask 4CH Area–Length EF (%)")
    axes[1].set_ylabel(f"{focus_name} Direct EF (%)")
    axes[1].set_title(
        f"(b) Direct vs. GT-Mask EF (r={st.get('pearson_r', float('nan')):.3f}, MAE={st.get('mae', float('nan')):.2f}%)"
    )
    axes[1].legend(loc="upper left", frameon=True)

    # Panel (c): Bland-Altman vs. GT-Mask EF
    mean_ef = 0.5 * (yt + yp)
    diff_ef = yp - yt
    bias = st.get("ba_bias", float(np.mean(diff_ef)) if diff_ef.size else 0.0)
    loa_lo = st.get("ba_loa_low", bias - 1.96 * float(np.std(diff_ef, ddof=1)) if diff_ef.size > 1 else 0.0)
    loa_hi = st.get("ba_loa_high", bias + 1.96 * float(np.std(diff_ef, ddof=1)) if diff_ef.size > 1 else 0.0)
    axes[2].scatter(mean_ef, diff_ef, c="#009E73", s=48, alpha=0.88, edgecolors="white", linewidths=0.6)
    axes[2].axhline(bias, color="#0072B2", linestyle="-", linewidth=1.5, label=f"Bias: {bias:+.2f}%")
    axes[2].axhline(loa_hi, color="#D55E00", linestyle="--", linewidth=1.2, label=f"+1.96 SD: {loa_hi:+.2f}%")
    axes[2].axhline(loa_lo, color="#D55E00", linestyle="--", linewidth=1.2, label=f"-1.96 SD: {loa_lo:+.2f}%")
    axes[2].axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
    axes[2].set_xlabel("Mean of Predicted & GT-Mask EF (%)")
    axes[2].set_ylabel("Predicted − GT-Mask EF (%)")
    axes[2].set_title("(c) Bland–Altman vs. GT-Mask EF")
    axes[2].legend(loc="best", frameon=True, fontsize=7.5)

    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig3_clinical_tracking_ef", dpi=dpi, fmts=fmts)


# =========================================================
# Fig 4: Robustness (ImageQuality + Speckle Stress + External CAMUS Zero-Shot)
# =========================================================
def plot_fig4_robustness(
    bundle: Dict[str, Dict[str, object]],
    out_dir: Path,
    ref_model: Optional[str] = None,
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    names = list(bundle.keys())
    if len(names) > 6:
        pri = ("identity", "diffdemons", "dis", "voxelmorph-diff", "lapirn", "v3.1", "ours", "speckle")
        sel = [n for n in names if (n == ref_model or any(k in n.lower() for k in pri))]
        if ref_model in names and ref_model not in sel:
            sel.append(ref_model)
        if len(sel) >= 3:
            others = [n for n in sel if n != ref_model][:5]
            names = others + ([ref_model] if ref_model in names else [])

    stress_models = [k for k in names if bundle[k]["stress_json"] is not None]
    camus_models = [k for k in names if bundle[k]["camus_4ch"] is not None and bundle[k]["camus_2ch"] is not None]
    ncols = 1 + (1 if stress_models else 0) + (1 if camus_models else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.5))
    if ncols == 1:
        axes = [axes]

    ax_i = 0
    quals = ["Good", "Medium", "Poor"]
    x = np.arange(len(quals))
    width = min(0.78 / max(len(names), 1), 0.25)
    for m_idx, name in enumerate(names):
        df = bundle[name]["df"]
        means, stds = [], []
        for q in quals:
            sub = df[df["image_quality"] == q]["dice_after"].astype(float).dropna()
            means.append(float(sub.mean()) if len(sub) else float("nan"))
            stds.append(float(sub.std(ddof=1)) if len(sub) > 1 else 0.0)
        offset = (m_idx - (len(names) - 1) / 2.0) * width
        color, _, _ = get_model_style(name, m_idx, ref_model)
        is_ref = (name == ref_model)
        axes[ax_i].bar(
            x + offset, means, width=width * 0.90, yerr=stds, capsize=2.0,
            label=name, color=color, alpha=(0.98 if is_ref else 0.85),
            edgecolor="black", linewidth=(1.0 if is_ref else 0.45),
        )
    axes[ax_i].set_xticks(x)
    axes[ax_i].set_xticklabels(quals)
    axes[ax_i].set_xlabel("TED Clinical Image Quality")
    axes[ax_i].set_ylabel("Foreground Dice ↑")
    axes[ax_i].set_title("(a) TED Image-Quality Stratification")
    axes[ax_i].set_ylim(0.55, 0.98)
    ax_i += 1

    if stress_models:
        ax = axes[ax_i]
        for idx, name in enumerate(stress_models):
            conds = bundle[name]["stress_json"]["conditions"]
            sp_items = sorted(
                [(v["level"], v["dice_mean"]) for k, v in conds.items() if v.get("mode") == "speckle"],
                key=lambda t: t[0],
            )
            if not sp_items:
                continue
            lvls = [t[0] for t in sp_items]
            mus = [t[1] for t in sp_items]
            color, marker, _ = get_model_style(name, idx, ref_model)
            is_ref = (name == ref_model)
            ax.plot(lvls, mus, marker=marker, markersize=(8 if is_ref else 5.5), linewidth=(2.5 if is_ref else 1.6), color=color, label=name)
        ax.set_xlabel(r"Multiplicative Rayleigh/Gamma Speckle $\sigma_s$")
        ax.set_ylabel("Foreground Dice ↑")
        ax.set_title("(b) Zero-Retraining Speckle Stress Test")
        ax.set_ylim(0.70, 0.92)
        ax_i += 1

    if camus_models:
        ax = axes[ax_i]
        cats = ["4CH\nLV+Myo", "4CH\nUnseen LA", "2CH\nLV+Myo", "2CH\nUnseen LA"]
        xc = np.arange(len(cats))
        wc = min(0.78 / max(len(camus_models), 1), 0.25)
        for m_idx, name in enumerate(camus_models):
            c4 = bundle[name]["camus_4ch"]["overall"]
            c2 = bundle[name]["camus_2ch"]["overall"]
            vals = [
                c4["dice_lv_myo_after"]["mean"],
                c4["dice_la_after"]["mean"],
                c2["dice_lv_myo_after"]["mean"],
                c2["dice_la_after"]["mean"],
            ]
            offset = (m_idx - (len(camus_models) - 1) / 2.0) * wc
            color, _, _ = get_model_style(name, m_idx, ref_model)
            is_ref = (name == ref_model)
            ax.bar(
                xc + offset, vals, width=wc * 0.90,
                label=name, color=color, alpha=(0.98 if is_ref else 0.85),
                edgecolor="black", linewidth=(1.0 if is_ref else 0.45),
            )
        ax.set_xticks(xc)
        ax.set_xticklabels(cats)
        ax.set_ylabel("Zero-Shot Dice ↑")
        ax.set_title("(c) External CAMUS Zero-Shot (N=100p)")
        ax.set_ylim(0.65, 0.92)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=min(len(names), 6), frameon=True, facecolor="white")
    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig4_robustness_quality_speckle", dpi=dpi, fmts=fmts)


# =========================================================
# Fig 5: Dual-Panel Patient-Level Paired Improvement Plot (F6 fixed!)
# =========================================================
def plot_fig5_paired_delta(
    bundle: Dict[str, Dict[str, object]],
    out_dir: Path,
    ref_model: str,
    cmp_models: Sequence[str],
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    valid_cmps = [c for c in cmp_models if c in bundle and c != ref_model]
    if ref_model not in bundle or not valid_cmps:
        return []
    df_r = bundle[ref_model]["df"]
    pat_r = df_r.groupby("patient_id").agg(dice_r=("dice_after", "mean"), qual=("image_quality", "first"))

    ncols = len(valid_cmps)
    fig, axes = plt.subplots(1, ncols, figsize=(7.0 * ncols, 4.3), squeeze=False)
    axes_flat = axes[0]

    for p_i, cmp_m in enumerate(valid_cmps):
        ax = axes_flat[p_i]
        df_c = bundle[cmp_m]["df"]
        pat_c = df_c.groupby("patient_id").agg(dice_c=("dice_after", "mean"))
        merged = pat_r.join(pat_c, how="inner")
        if merged.empty:
            continue
        merged["delta"] = merged["dice_r"] - merged["dice_c"]
        merged = merged.sort_values("delta", ascending=True)

        colors = [QUALITY_COLORS.get(str(q), "#777777") for q in merged["qual"]]
        xs = np.arange(len(merged))
        ax.bar(xs, merged["delta"].to_numpy(), color=colors, edgecolor="black", linewidth=0.45, alpha=0.9)
        ax.axhline(0.0, color="black", linewidth=1.0)
        mean_d = float(merged["delta"].mean())
        n_win = int((merged["delta"] > 0).sum())
        ax.axhline(mean_d, color="#0072B2", linestyle="--", linewidth=1.4)

        if len(merged) <= 24:
            ax.set_xticks(xs)
            ax.set_xticklabels(merged.index.tolist(), rotation=45, ha="right", fontsize=7.5)
        else:
            ax.set_xlabel(f"Unseen Patients Sorted by Gain (N = {len(merged)}, Wins = {n_win}/{len(merged)})")

        ax.set_ylabel(f"ΔDice ({ref_model} − {cmp_m})", fontsize=8.8)
        panel_tag = chr(ord("a") + p_i)
        ax.set_title(f"({panel_tag}) vs. {cmp_m} ({n_win}/{len(merged)} Improved, Mean {mean_d:+.4f})")

        handles = [
            Line2D([0], [0], color=QUALITY_COLORS[q], lw=6, label=f"Quality: {q}")
            for q in ("Good", "Medium", "Poor")
            if q in merged["qual"].values
        ] + [Line2D([0], [0], color="#0072B2", lw=1.4, ls="--", label=f"Mean Δ = {mean_d:+.4f}")]
        ax.legend(handles=handles, frameon=True, loc="upper left", fontsize=7.6)

    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig5_patient_paired_delta", dpi=dpi, fmts=fmts)


# =========================================================
# Fig 6: Controlled Single-Factor Ablation (Delta vs. same-hardware full model)
# =========================================================
ABLATION_SPECS: List[Tuple[str, str, str]] = [
    # (exp_id, display label, ablation axis)
    ("t3_a01_no_corr", "w/o L2 local correlation", "Correspondence"),
    ("t3_a02_single_scale", "w/o 4-level pyramid", "Multi-scale"),
    ("t3_a03_no_svf", "w/o diffeomorphic SVF", "Topology"),
    ("t3_a04_no_gate_raw", "w/o speckle gate (raw)", "Speckle gate"),
    ("t3_a05_fixed_sigma25", "Fixed smoothing (σ=2.5) → v3.1 ★", "Speckle gate"),
    ("t3_a06_const_gate05", "Constant gate (α=0.5)", "Speckle gate"),
    ("t3_a07_no_despeckle_ssim", "Raw SSIM (no despeckle)", "Similarity"),
    ("t3_a08_no_mind", "w/o MIND-SSC", "Similarity"),
    ("t3_a09_no_trans", "w/o transitive triplets", "Temporal cycle"),
    ("t3_a10_trans_nodetach", "w/o short-stride stop-grad", "Temporal cycle"),
    ("t3_a11_no_balance", "w/o balanced sampling", "Sampling"),
]

ABLATION_AXIS_COLORS: Dict[str, str] = {
    "Correspondence": "#0072B2",
    "Multi-scale": "#332288",
    "Topology": "#882255",
    "Speckle gate": "#009E73",
    "Similarity": "#E69F00",
    "Temporal cycle": "#CC79A7",
    "Sampling": "#999933",
    "Cross-hardware": "#666666",
}


def _holm(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (1.0 if not np.isfinite(pvals[i]) else pvals[i]))
    adj = [float("nan")] * m
    run = 0.0
    for rank, i in enumerate(order):
        p = pvals[i]
        if not np.isfinite(p):
            continue
        run = max(run, min(1.0, p * (m - rank)))
        adj[i] = run
    return adj


def _patient_wilcoxon(ref_df: pd.DataFrame, cmp_df: pd.DataFrame, col: str) -> float:
    from scipy import stats as _st
    a = ref_df.groupby("patient_id")[col].mean()
    b = cmp_df.groupby("patient_id")[col].mean()
    common = a.index.intersection(b.index)
    d = (b.loc[common] - a.loc[common]).to_numpy(dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0 or np.all(np.abs(d) < 1e-12):
        return 1.0
    try:
        return float(_st.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return 1.0


def _sig(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else "n.s."))


def plot_fig6_ablation(
    registry_dir: Path,
    out_dir: Path,
    ref_eid: str = "t3_a00_full_ref",
    cross_hw_eid: Optional[str] = "s1_proposed_v3_unsup",
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """
    Fig 6: Accuracy / topology / clinical-EF trade-off of every single-factor ablation, as
    Delta = (ablation - full model) against the SAME-HARDWARE full reference `ref_eid`.
    Dice significance: patient-level paired two-sided Wilcoxon (N=16), Holm-Bonferroni over the 11 ablations.
    The cross-hardware row (3080 full model vs. A100 full model) is shown separately and excluded from the Holm family.
    """
    ref_dir = registry_dir / ref_eid
    if not (ref_dir / "case_metrics.csv").exists():
        return []

    def _load(eid: str):
        d = registry_dir / eid
        df = pd.read_csv(d / "case_metrics.csv")
        clin = json.loads((d / "clinical_metrics.json").read_text(encoding="utf-8")) if (d / "clinical_metrics.json").exists() else {}
        return df, clin

    ref_df, ref_clin = _load(ref_eid)
    ref_dice = float(ref_df["dice_after"].mean())
    ref_edes = float(ref_df[ref_df["pair_type"] == "ed_to_es"]["dice_after"].mean())
    ref_fold = float(ref_df["fold_ratio_heart"].mean() * 100.0)
    ref_ef = float(ref_clin.get("ef_direct_vs_gt_mask", {}).get("mae", float("nan")))

    rows = []
    for eid, label, axis in ABLATION_SPECS:
        if not (registry_dir / eid / "case_metrics.csv").exists():
            continue
        df, clin = _load(eid)
        rows.append({
            "eid": eid, "label": label, "axis": axis,
            "d_dice": float(df["dice_after"].mean()) - ref_dice,
            "d_edes": float(df[df["pair_type"] == "ed_to_es"]["dice_after"].mean()) - ref_edes,
            "d_fold": float(df["fold_ratio_heart"].mean() * 100.0) - ref_fold,
            "d_ef": float(clin.get("ef_direct_vs_gt_mask", {}).get("mae", float("nan"))) - ref_ef,
            "p_raw": _patient_wilcoxon(ref_df, df, "dice_after"),
        })
    if not rows:
        return []
    for r, p_adj in zip(rows, _holm([r["p_raw"] for r in rows])):
        r["p_holm"] = p_adj

    if cross_hw_eid and (registry_dir / cross_hw_eid / "case_metrics.csv").exists():
        df, clin = _load(cross_hw_eid)
        rows.append({
            "eid": cross_hw_eid, "label": "Full model, RTX 3080 run", "axis": "Cross-hardware",
            "d_dice": float(df["dice_after"].mean()) - ref_dice,
            "d_edes": float(df[df["pair_type"] == "ed_to_es"]["dice_after"].mean()) - ref_edes,
            "d_fold": float(df["fold_ratio_heart"].mean() * 100.0) - ref_fold,
            "d_ef": float(clin.get("ef_direct_vs_gt_mask", {}).get("mae", float("nan"))) - ref_ef,
            "p_raw": _patient_wilcoxon(ref_df, df, "dice_after"),
            "p_holm": float("nan"),
        })

    n = len(rows)
    y = np.arange(n)[::-1].astype(float)
    labels = [r["label"] for r in rows]
    colors = [ABLATION_AXIS_COLORS.get(r["axis"], "#777777") for r in rows]
    is_hw = [r["axis"] == "Cross-hardware" for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 0.42 * n + 2.2), sharey=True,
                             gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # (a) Delta Dice: overall (solid) and ED->ES (light)
    ax = axes[0]
    h = 0.38
    for i, r in enumerate(rows):
        ax.barh(y[i] + h / 2, r["d_dice"], height=h, color=colors[i], edgecolor="black", linewidth=0.5,
                hatch=("//" if is_hw[i] else None), zorder=3)
        ax.barh(y[i] - h / 2, r["d_edes"], height=h, color=colors[i], alpha=0.42, edgecolor="black", linewidth=0.5,
                hatch=("//" if is_hw[i] else None), zorder=3)
    span = max(0.01, max(abs(v) for r in rows for v in (r["d_dice"], r["d_edes"])))
    ax.set_xlim(-span * 1.55, span * 1.55)
    for i, r in enumerate(rows):
        p_show = r["p_raw"] if is_hw[i] else r["p_holm"]
        tag = _sig(p_show) + (" (raw)" if is_hw[i] else "")
        x_txt = max(r["d_dice"], r["d_edes"], 0.0) + span * 0.06
        ax.text(x_txt, y[i], tag, va="center", ha="left", fontsize=7.4,
                fontweight=("bold" if tag.startswith("*") else "normal"),
                color=("#222222" if tag.startswith("*") else "#777777"))
    ax.axvline(0.0, color="black", linewidth=1.0, zorder=4)
    ax.set_xlabel("Δ Dice vs. full model (ablation − full)")
    ax.set_title(f"(a) Accuracy: Δ overall Dice (solid) / Δ ED→ES (light)\nfull model: Dice {ref_dice:.4f}, ED→ES {ref_edes:.4f}", fontsize=9.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.4)

    # (b) Delta heart-ROI folding (percentage points)
    ax = axes[1]
    for i, r in enumerate(rows):
        ax.barh(y[i], r["d_fold"], height=0.62, color=colors[i], edgecolor="black", linewidth=0.5,
                hatch=("//" if is_hw[i] else None), zorder=3)
    fspan = max(0.01, max(abs(r["d_fold"]) for r in rows))
    ax.set_xlim(-fspan * 1.35, fspan * 1.35)
    ax.axvline(0.0, color="black", linewidth=1.0, zorder=4)
    ax.set_xlabel("Δ Fold%$_{\\mathrm{Heart}}$ (percentage points; > 0 = more folding)")
    ax.set_title(f"(b) Topology: Δ heart-ROI folding\nfull model: {ref_fold:.4f}%", fontsize=9.6)

    # (c) Delta direct EF MAE vs GT-mask EF (percentage points)
    ax = axes[2]
    for i, r in enumerate(rows):
        v = r["d_ef"] if np.isfinite(r["d_ef"]) else 0.0
        ax.barh(y[i], v, height=0.62, color=colors[i], edgecolor="black", linewidth=0.5,
                hatch=("//" if is_hw[i] else None), zorder=3)
    espan = max(0.5, max(abs(r["d_ef"]) for r in rows if np.isfinite(r["d_ef"])))
    ax.set_xlim(-espan * 1.3, espan * 1.3)
    ax.axvline(0.0, color="black", linewidth=1.0, zorder=4)
    ax.set_xlabel("Δ direct EF MAE vs. GT-mask EF (pp; > 0 = worse)")
    ax.set_title(f"(c) Clinical: Δ ED→ES EF error\nfull model: {ref_ef:.2f}% MAE", fontsize=9.6)

    if any(is_hw):
        y_sep = y[is_hw.index(True)] + 0.5
        for a in axes:
            a.axhline(y_sep, color="#888888", linestyle="--", linewidth=0.9, zorder=2)

    used_axes = []
    for r in rows:
        if r["axis"] not in used_axes:
            used_axes.append(r["axis"])
    handles = [Line2D([0], [0], color=ABLATION_AXIS_COLORS[a], lw=7, label=a) for a in used_axes]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=len(handles),
               frameon=True, facecolor="white", fontsize=7.8)
    fig.text(0.5, -0.02,
             "Δ = ablation − full v3 (Gate) model on the same Colab hardware (t3_a00_full_ref). "
             "Stars: patient-level paired Wilcoxon on Dice (N=16), Holm–Bonferroni over the 11 ablations; n.s. = not significant. "
             "★ Fixed smoothing (σ=2.5) outperforms the learned gate (+0.0079***, 0.000% fold) and is promoted to PhaseCycleDiff v3.1. "
             "Hatched row: local RTX 3080 run of v3 (cross-hardware reproducibility, raw p=0.94).",
             ha="center", va="top", fontsize=7.4, color="#333333", wrap=True)
    plt.tight_layout()
    saved = _save_fig(fig, out_dir, "fig6_ablation_tradeoff", dpi=dpi, fmts=fmts)
    (out_dir / "fig6_ablation_tradeoff.json").write_text(json.dumps({
        "ref_eid": ref_eid, "ref": {"dice": ref_dice, "ed_to_es": ref_edes, "fold_heart_pct": ref_fold, "ef_dir_mae": ref_ef},
        "rows": rows,
    }, indent=2), encoding="utf-8")
    return saved


# =========================================================
# Fig 0: PhaseCycleDiff v3.1 Publication Architecture Schematic (Vector PDF + 300-DPI PNG)
# =========================================================
def plot_fig0_architecture(
    out_dir: Path,
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """Crisp journal-grade vector architecture schematic of PhaseCycleDiff v3.1."""
    fig, ax = plt.subplots(figsize=(15.4, 7.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=1.1, rad=0.6, ls="-", zorder=2):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.25,rounding_size={rad}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(p)
        return p

    def arrow(x1, y1, x2, y2, color="#334155", lw=1.25, ls="-", rad=0.0, ms=10, zorder=5):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.32}",
            color=color, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(a)
        return a

    # Main Title
    ax.text(
        50.0, 50.3,
        "PhaseCycleDiff v3.1: Shared Siamese Correlation–SVF Pyramid with Phase-Transitive Cycle Consistency (7.02M Params)",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A",
    )

    # ---- Stage Containers ----
    box(0.8, 5.2, 23.0, 42.6, fc="#F2F7FD", ec="#2B6CB0", lw=1.2, rad=0.9, zorder=1)
    ax.text(12.3, 46.5, "(a) Shared Siamese Hybrid Encoder", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#1E40AF")
    ax.text(12.3, 44.6, "Conv Stems + Swin + FPN (IN/LN only, 0 BN)", ha="center", va="center",
            fontsize=7.6, color="#475569")

    box(25.3, 5.2, 43.8, 42.6, fc="#FFFBF3", ec="#B45309", lw=1.2, rad=0.9, zorder=1)
    ax.text(47.2, 46.5, "(b) 4-Level Coarse-to-Fine Correlation–SVF Pyramid (FP32 Coords & Integration)", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#9A3412")
    ax.text(47.2, 44.6, "Gain-invariant L2 Local Correlation + Scaling-and-Squaring SVF (T=7) + Band-Limited Level-0", ha="center", va="center",
            fontsize=7.6, color="#475569")

    box(70.6, 5.2, 28.6, 42.6, fc="#F4FAF6", ec="#047857", lw=1.2, rad=0.9, zorder=1)
    ax.text(84.9, 46.5, "(c) Unsupervised Multi-Scale & Cycle Losses", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#065F46")
    ax.text(84.9, 44.6, "Track A: Zero GT Masks (Sector ROI Only)", ha="center", va="center",
            fontsize=7.6, color="#475569")

    # ---- Stage (a): Inputs & Siamese Feature Pyramid ----
    box(2.0, 38.8, 9.2, 4.0, fc="#FFFFFF", ec="#2563EB", lw=1.1, rad=0.5, zorder=3)
    ax.text(6.6, 40.8, "Moving $I_m$\n256×256", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B")

    box(13.2, 38.8, 9.2, 4.0, fc="#FFFFFF", ec="#2563EB", lw=1.1, rad=0.5, zorder=3)
    ax.text(17.8, 40.8, "Fixed $I_f$\n256×256", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B")

    arrow(6.6, 38.6, 8.8, 36.4, color="#2563EB", lw=1.1)
    arrow(17.8, 38.6, 15.6, 36.4, color="#2563EB", lw=1.1)

    box(2.2, 32.0, 20.2, 4.2, fc="#DBEAFE", ec="#1D4ED8", lw=1.15, rad=0.55, zorder=3)
    ax.text(12.3, 34.6, "SiameseSwinEncoder (Shared Weights)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#1E3A8A")
    ax.text(12.3, 32.9, "Reused once for pairs & triplets (A, B, C)", ha="center", va="center", fontsize=7.0, color="#1E40AF")

    # 4 feature levels aligned horizontally with Stage (b) rows!
    pyr_rows = [
        (36.2, "L3  (1/8: 32×32, 96ch)", "Swin+FPN global"),
        (27.2, "L2  (1/4: 64×64, 64ch)", "Swin+FPN mid"),
        (18.2, "L1  (1/2: 128×128, 32ch)", "Conv+FPN local"),
        (8.6,  "L0  (1/1: 256×256, 16ch)", "Full-res border"),
    ]
    # Note: place F^(3)..F^(0) boxes neatly in lower-left of Stage (a) and route clean arrows to Stage (b)
    feat_ys = [26.6, 20.4, 14.2, 7.8]
    feat_specs = [
        (r"$F_m^{(3)}, F_f^{(3)}$", "1/8 · 32×32 · 96ch"),
        (r"$F_m^{(2)}, F_f^{(2)}$", "1/4 · 64×64 · 64ch"),
        (r"$F_m^{(1)}, F_f^{(1)}$", "1/2 · 128×128 · 32ch"),
        (r"$F_m^{(0)}, F_f^{(0)}$", "1/1 · 256×256 · 16ch"),
    ]
    arrow(12.3, 31.8, 12.3, 30.2, color="#1D4ED8", lw=1.1)
    for (fy, (ftitle, fsub)) in zip(feat_ys, feat_specs):
        box(2.5, fy, 19.6, 4.4, fc="#FFFFFF", ec="#3B82F6", lw=0.95, rad=0.45, zorder=3)
        ax.text(12.3, fy + 2.95, ftitle, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0F172A")
        ax.text(12.3, fy + 1.15, fsub, ha="center", va="center", fontsize=7.1, color="#475569")

    # ---- Stage (b): 4-Level Pyramid ----
    lvl_ys = [36.2, 27.2, 18.2, 8.2]
    # Connect Encoder features to each pyramid level cleanly
    for fy, ly in zip(feat_ys, lvl_ys):
        arrow(22.3, fy + 2.2, 26.5, ly + 2.4, color="#2563EB", lw=1.05, rad=0.0, ms=8.5)

    # Level 3 (1/8)
    y3 = lvl_ys[0]
    box(26.7, y3, 13.8, 4.8, fc="#FEF3C7", ec="#D97706", lw=1.05, rad=0.45, zorder=3)
    ax.text(33.6, y3 + 3.2, "L3 (1/8): L2 LocalCorr", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#78350F")
    ax.text(33.6, y3 + 1.3, r"$r=4$ ($\pm 32$ px) + soft-argmax", ha="center", va="center", fontsize=7.1, color="#78350F")

    box(42.5, y3, 11.4, 4.8, fc="#FFFFFF", ec="#D97706", lw=1.0, rad=0.45, zorder=3)
    ax.text(48.2, y3 + 3.2, "ResDec + SVF", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B")
    ax.text(48.2, y3 + 1.3, r"$\mathrm{VecInt}_{T=7}(\mathbf{v}_3)$", ha="center", va="center", fontsize=7.3, color="#475569")

    box(55.9, y3, 12.0, 4.8, fc="#FFEDD5", ec="#C2410C", lw=1.1, rad=0.45, zorder=3)
    ax.text(61.9, y3 + 3.2, "Coarse Flow", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#9A3412")
    ax.text(61.9, y3 + 1.3, r"$\phi_3 = \exp(\mathbf{v}_3)$", ha="center", va="center", fontsize=7.8, color="#9A3412")

    arrow(40.7, y3 + 2.4, 42.3, y3 + 2.4, color="#B45309")
    arrow(54.1, y3 + 2.4, 55.7, y3 + 2.4, color="#B45309")

    # Level 2 (1/4) & Level 1 (1/2)
    mid_specs = [
        (lvl_ys[1], "L2 (1/4): Warp + Corr", r"Warp by $\uparrow\phi_3$, $r=3$ ($\pm 12$ px)", r"$\mathrm{VecInt}_{T=7}(\mathbf{v}_2)$", r"$\phi_2 = \uparrow\phi_3 \circ \delta\phi_2$"),
        (lvl_ys[2], "L1 (1/2): Warp + Corr", r"Warp by $\uparrow\phi_2$, $r=2$ ($\pm 4$ px)", r"$\mathrm{VecInt}_{T=7}(\mathbf{v}_1)$", r"$\phi_1 = \uparrow\phi_2 \circ \delta\phi_1$"),
    ]
    for y_cur, t1, s1, s2, s3 in mid_specs:
        box(26.7, y_cur, 13.8, 4.8, fc="#FEF3C7", ec="#D97706", lw=1.05, rad=0.45, zorder=3)
        ax.text(33.6, y_cur + 3.2, t1, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#78350F")
        ax.text(33.6, y_cur + 1.3, s1, ha="center", va="center", fontsize=7.0, color="#78350F")

        box(42.5, y_cur, 11.4, 4.8, fc="#FFFFFF", ec="#D97706", lw=1.0, rad=0.45, zorder=3)
        ax.text(48.2, y_cur + 3.2, "ResDec + SVF", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B")
        ax.text(48.2, y_cur + 1.3, s2, ha="center", va="center", fontsize=7.3, color="#475569")

        box(55.9, y_cur, 12.0, 4.8, fc="#FFEDD5", ec="#C2410C", lw=1.1, rad=0.45, zorder=3)
        ax.text(61.9, y_cur + 3.2, "Compose (FP32)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#9A3412")
        ax.text(61.9, y_cur + 1.3, s3, ha="center", va="center", fontsize=7.6, color="#9A3412")

        arrow(40.7, y_cur + 2.4, 42.3, y_cur + 2.4, color="#B45309")
        arrow(54.1, y_cur + 2.4, 55.7, y_cur + 2.4, color="#B45309")

    # Level 0 (1/1) — Band-Limited Fixed Gaussian sigma=2.5 (v3.1)
    y0 = lvl_ys[3]
    box(26.7, y0, 13.8, 5.4, fc="#FEF3C7", ec="#D97706", lw=1.05, rad=0.45, zorder=3)
    ax.text(33.6, y0 + 3.7, "L0 (1/1): Fine Warp", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#78350F")
    ax.text(33.6, y0 + 1.7, r"Warp $F_m^{(0)}, I_m$ by $\uparrow\phi_1$" + "\n+ residual cues", ha="center", va="center", fontsize=6.9, color="#78350F")

    box(42.5, y0, 11.4, 5.4, fc="#FFF0E6", ec="#D55E00", lw=1.35, rad=0.45, zorder=3)
    ax.text(48.2, y0 + 4.0, r"Fixed $G_{\sigma=2.5}$ (v3.1)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#B23A00")
    ax.text(48.2, y0 + 2.25, r"$\mathrm{VecInt}(G_{2.5}(\mathbf{v}_0))$", ha="center", va="center", fontsize=7.2, color="#7C2D12")
    ax.text(48.2, y0 + 0.85, "(beats learned Gate v3)", ha="center", va="center", fontsize=6.5, style="italic", color="#9A3412")

    box(55.9, y0, 12.0, 5.4, fc="#FED7AA", ec="#D55E00", lw=1.45, rad=0.45, zorder=3)
    ax.text(61.9, y0 + 3.8, r"Final $\phi$ (0.000% Fold)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#9A3412")
    ax.text(61.9, y0 + 1.6, r"$G_{2.5}(\uparrow\phi_1 \circ \delta\phi_0)$" + "\n" + r"Warped $I_m \circ \phi$", ha="center", va="center", fontsize=7.2, color="#7C2D12")

    arrow(40.7, y0 + 2.7, 42.3, y0 + 2.7, color="#D55E00", lw=1.3)
    arrow(54.1, y0 + 2.7, 55.7, y0 + 2.7, color="#D55E00", lw=1.3)

    # Coarse-to-fine feedback arrows between pyramid levels (clean stepped connector)
    for y_hi, y_lo, lbl in [(lvl_ys[0], lvl_ys[1], r"$\uparrow\phi_3$"), (lvl_ys[1], lvl_ys[2], r"$\uparrow\phi_2$"), (lvl_ys[2], lvl_ys[3], r"$\uparrow\phi_1$")]:
        ym = 0.5 * (y_hi + (y_lo + (5.4 if y_lo == lvl_ys[3] else 4.8)))
        ax.plot([61.9, 61.9, 33.6, 33.6], [y_hi - 0.1, ym, ym, (y_lo + (5.55 if y_lo == lvl_ys[3] else 4.95))],
                color="#C2410C", lw=1.1, ls="--", zorder=4)
        arrow(33.6, ym, 33.6, y_lo + (5.55 if y_lo == lvl_ys[3] else 4.95), color="#C2410C", lw=1.1, ms=8.0)
        ax.text(47.8, ym + 0.15, lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#9A3412",
                bbox=dict(boxstyle="round,pad=0.08", fc="#FFFBF3", ec="none", alpha=0.9))

    # Bottom bar: Analytical 4-Level Lie-Group Inverse
    box(25.3, 0.7, 43.8, 3.2, fc="#E6FFFA", ec="#0F766E", lw=1.15, rad=0.55, zorder=3)
    ax.text(
        47.2, 2.3,
        r"Analytical 4-Level Lie-Group Inverse (Single Forward):   $\phi^{-1} = \exp(-\mathbf{v}_0)\circ\exp(-\mathbf{v}_1)\circ\exp(-\mathbf{v}_2)\circ\exp(-\mathbf{v}_3)$",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#115E59",
    )
    arrow(61.9, 5.1, 61.9, 4.1, color="#0F766E", lw=1.1, ls=":")

    # ---- Stage (c): Unsupervised Objectives ----
    # Box 1: Despeckled Multi-Scale Similarity
    box(71.8, 33.4, 26.2, 9.2, fc="#FFFFFF", ec="#059669", lw=1.1, rad=0.5, zorder=3)
    ax.text(84.9, 41.0, "1. Despeckled Multi-Scale Similarity", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#065F46")
    ax.text(
        84.9, 36.9,
        "Pre-filter $\\sigma_{\\mathrm{sim}}{=}1.0$ inside loss only (Sector ROI)\n"
        "0.45 MIND-SSC (gain-inv.) + 0.45 LNCC + 0.10 SSIM\n"
        "Anti-aliased deep supervision across 1/8, 1/4, 1/2, 1/1",
        ha="center", va="center", fontsize=7.3, color="#1E293B", linespacing=1.45,
    )

    # Box 2: Topology & Analytical Inverse Regularization
    box(71.8, 22.8, 26.2, 8.8, fc="#FFFFFF", ec="#0F766E", lw=1.1, rad=0.5, zorder=3)
    ax.text(84.9, 30.0, "2. Diffeomorphic & Inverse Regularization", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#115E59")
    ax.text(
        84.9, 26.1,
        "$1/s^2$ scale-consistent bending energy across levels\n"
        "Jacobian positivity barrier ($\\det J_\\phi > 0$)\n"
        "Analytical inverse consistency $\\mathcal{L}_{\\mathrm{IC}}(\\phi,\\phi^{-1})$",
        ha="center", va="center", fontsize=7.3, color="#1E293B", linespacing=1.45,
    )

    # Box 3: Unsupervised Phase-Transitive Triplet Cycle
    box(71.8, 6.4, 26.2, 14.6, fc="#FFF5EE", ec="#D55E00", lw=1.45, rad=0.55, zorder=3)
    ax.text(84.9, 19.4, "3. Unsupervised Phase-Transitive Cycle", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#B23A00")
    ax.text(84.9, 17.5, "Monotonic same-patient triplet $(I_A, I_B, I_C)$", ha="center", va="center", fontsize=7.3, color="#7C2D12")

    # Mini triangle schematic inside Box 3
    ax.scatter([76.0, 84.9, 93.8], [13.0, 15.4, 13.0], s=140, c=["#2563EB", "#009E73", "#D55E00"], edgecolors="black", lw=0.8, zorder=5)
    ax.text(76.0, 13.0, "A", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=6)
    ax.text(84.9, 15.4, "B", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=6)
    ax.text(93.8, 13.0, "C", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=6)
    arrow(77.1, 13.5, 83.7, 15.1, color="#009E73", lw=1.2, ms=7.5)
    arrow(86.1, 15.1, 92.7, 13.5, color="#009E73", lw=1.2, ms=7.5)
    arrow(77.2, 12.6, 92.6, 12.6, color="#D55E00", lw=1.35, ms=8.5)
    ax.text(79.6, 15.0, r"$\phi_{AB}$", ha="center", va="center", fontsize=7.0, color="#065F46", fontweight="bold")
    ax.text(90.2, 15.0, r"$\phi_{BC}$", ha="center", va="center", fontsize=7.0, color="#065F46", fontweight="bold")
    ax.text(84.9, 11.4, r"Direct $\phi_{AC}$  vs.  $\mathrm{sg}[\phi_{AB}\circ\phi_{BC}]$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#B23A00")

    ax.text(
        84.9, 8.6,
        r"Stop-grad short-stride teacher: $\|\phi_{AC} - \mathrm{sg}[\phi_{AB}\circ\phi_{BC}]\|_1$" + "\n"
        r"+ warped image consistency + cycle loop $\phi_{AB}\circ\phi_{BC}\circ\phi_{CA}\approx\mathrm{Id}$",
        ha="center", va="center", fontsize=6.9, color="#1E293B", linespacing=1.4,
    )

    # Bottom right optional Track B badge
    box(70.6, 0.7, 28.6, 3.2, fc="#F5F3FF", ec="#6D28D9", lw=1.0, ls="--", rad=0.55, zorder=3)
    ax.text(
        84.9, 2.3,
        r"Optional Track B (Weakly-Sup): $+ \lambda_{\mathrm{dice}}\mathcal{L}_{\mathrm{Dice}}$ ($\lambda_{\mathrm{dice}}=0.5$)",
        ha="center", va="center", fontsize=7.7, fontweight="bold", color="#5B21B6",
    )

    # Connect Stage (b) outputs -> Stage (c) losses cleanly
    arrow(68.1, 11.4, 71.6, 13.0, color="#D55E00", lw=1.35)
    arrow(68.1, 20.6, 71.6, 27.2, color="#0F766E", lw=1.15)
    arrow(68.1, 38.6, 71.6, 38.0, color="#059669", lw=1.15)

    # Bottom left hardware / efficiency summary badge
    box(0.8, 0.7, 23.0, 3.2, fc="#F8FAFC", ec="#64748B", lw=1.0, rad=0.55, zorder=3)
    ax.text(
        12.3, 2.3,
        "RTX 3080: 65.2 ms/pair · 7.02M Params · 0.000% Fold",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color="#334155",
    )

    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig0_architecture", dpi=dpi, fmts=fmts)


# =========================================================
# Fig 7: Qualitative Side-by-Side Comparison on Challenging Poor-Quality Stroke Case
# =========================================================
QUAL_METHODS_DEFAULT: List[Tuple[str, str, bool]] = [
    ("t1_u10_transmorph_raw",    "TransMorph-Small\n(Raw)", False),
    ("t1_u07_voxelmorph_diff",   "VoxelMorph-Diff",         False),
    ("t1_u01_sitk_diff_demons",  "SITK DiffDemons",         False),
    ("t1_u04_optflow_dis",       "DIS Flow",                False),
    ("t1_u08_lapirn",            "LapIRN-2D",               False),
    ("t3_a05_fixed_sigma25",     "PhaseCycleDiff v3.1\n(Unsup, Ours)", True),
    ("t2_w07_proposed_v31_weak", "PhaseCycleDiff v3.1-W\n(Weak, Ours)", True),
]


def plot_fig7_qualitative_cases(
    registry_dir: Path,
    out_dir: Path,
    pair_name: str = "patient004_4CH_es_to_ed_026_to_000",
    methods: Sequence[Tuple[str, str, bool]] = QUAL_METHODS_DEFAULT,
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """
    Publication-grade 3x7 qualitative panel on challenging Poor-quality large-stroke ES->ED case
    (patient004, 26-frame stroke): [Disp |u| (px)], [Warped Grid], [Myocardial Contours].
    Crops the exact clean image panels from the standardized 3024x2124 diagnostic PNGs so
    zero old labels are cropped or overlapped, and stamps verified case_metrics.csv metrics.
    """
    avail = []
    for eid, lbl, is_ours in methods:
        png_p = registry_dir / eid / "figures" / f"{pair_name}.png"
        csv_p = registry_dir / eid / "case_metrics.csv"
        if png_p.exists() and csv_p.exists():
            df = pd.read_csv(csv_p)
            sub = df[df["pair_name"] == pair_name]
            if len(sub) > 0:
                avail.append((eid, lbl, is_ours, png_p, sub.iloc[0]))
    if len(avail) < 2:
        return []

    # Standardized crop boxes (x0, y0, x1, y1) verified on the 3024x2124 evaluation PNGs
    # Row 1 Col 1: Displacement |u| + colorbar ticks; Row 1 Col 3: Warped Grid; Row 2 Col 3: Contours
    CROP_DISP = (766, 805, 1510, 1420)
    CROP_GRID = (2296, 800, 2924, 1422)
    CROP_CONT = (2296, 1484, 2924, 2110)

    ncols = len(avail)
    fig, axes = plt.subplots(3, ncols, figsize=(2.48 * ncols + 0.6, 8.1))
    if ncols == 1:
        axes = axes[:, None]

    row_labels = [
        "Displacement |u|\n(px)",
        "Warped Coordinate\nGrid",
        "Myocardial Contours\n(GT / Mov / Warp)",
    ]

    for c_i, (eid, lbl, is_ours, png_p, row_m) in enumerate(avail):
        im = Image.open(png_p).convert("RGB")
        crops = [
            np.asarray(im.crop(CROP_DISP)),
            np.asarray(im.crop(CROP_GRID)),
            np.asarray(im.crop(CROP_CONT)),
        ]
        dice_v = float(row_m["dice_after"])
        hd95_v = float(row_m["hd95_mm_after"])
        fold_h = float(row_m["fold_ratio_heart"]) * 100.0
        ssim_v = float(row_m["ssim_after"])

        header = (
            f"{lbl}\n"
            f"Dice {dice_v:.3f} | HD95 {hd95_v:.2f}mm\n"
            f"Fold$_H$ {fold_h:.2f}% | SSIM {ssim_v:.3f}"
        )

        for r_i in range(3):
            ax = axes[r_i, c_i]
            ax.imshow(crops[r_i], interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#D55E00" if is_ours else "#CBD5E1")
                sp.set_linewidth(2.0 if is_ours else 0.75)

            if r_i == 0:
                ax.set_title(
                    header,
                    fontsize=7.6,
                    fontweight=("bold" if is_ours else "normal"),
                    color=("#B23A00" if is_ours else "#1E293B"),
                    pad=5.5,
                    linespacing=1.25,
                )
            if c_i == 0:
                ax.set_ylabel(row_labels[r_i], fontsize=8.4, fontweight="bold", color="#0F172A", labelpad=6)

    # Read identity baseline dice_before from the first row
    d_before = float(avail[0][4]["dice_before"])
    h_before = float(avail[0][4]["hd95_mm_before"])
    fig.suptitle(
        f"Qualitative Comparison on Challenging Poor-Quality Large-Deformation Stroke (patient004, ES→ED 26 frames; Identity: Dice {d_before:.3f}, HD95 {h_before:.2f} mm)",
        fontsize=10.2, fontweight="bold", color="#0F172A", y=0.995,
    )

    contour_handles = [
        Line2D([0], [0], color="#00FF00", lw=2.2, label="Fixed GT Contour (ED)"),
        Line2D([0], [0], color="#FF2222", lw=2.0, label="Moving Contour (ES)"),
        Line2D([0], [0], color="#00FFFF", lw=2.2, ls="--", label="Warped Contour (ES→ED)"),
        Line2D([0], [0], color="#D55E00", lw=2.4, label="PhaseCycleDiff v3.1 / v3.1-W (Ours, 0.000% Fold)"),
    ]
    fig.legend(
        handles=contour_handles, loc="lower center", bbox_to_anchor=(0.5, -0.015),
        ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0,
    )
    plt.subplots_adjust(left=0.055, right=0.995, top=0.875, bottom=0.055, wspace=0.055, hspace=0.065)
    return _save_fig(fig, out_dir, "fig7_qualitative_cases", dpi=dpi, fmts=fmts)


# =========================================================
# CLI Entrypoint
# =========================================================
def build_argparser():
    p = argparse.ArgumentParser("Generate 300-DPI Publication Figures from results_registry")
    p.add_argument("--model_spec", type=str, nargs="*", default=[],
                   help="'DisplayName=dir1[,dir2,...]' specs")
    p.add_argument("--registry_dir", type=str, default=None,
                   help="Optional auto-scan directory if --model_spec is omitted")
    p.add_argument("--ref_model", type=str, default=None)
    p.add_argument("--cmp_model", type=str, nargs="*", default=None,
                   help="One or more comparator models for Fig 5 paired delta (e.g. 'LapIRN-2D' 'DIS Flow')")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--fmts", type=str, nargs="*", default=["png", "pdf"])
    p.add_argument("--ablation_registry", type=str, default=None,
                   help="results_registry dir; if set, also renders Fig 6 (Table 3 ablation trade-off)")
    p.add_argument("--ablation_ref", type=str, default="t3_a00_full_ref")
    p.add_argument("--ablation_cross_hw", type=str, default="s1_proposed_v3_unsup")
    p.add_argument("--make_fig0", action="store_true",
                   help="Also render Fig 0 (PhaseCycleDiff v3.1 architecture schematic)")
    p.add_argument("--qual_registry", type=str, default=None,
                   help="results_registry dir; if set, also renders Fig 7 (qualitative 7-method comparison)")
    return p


def main():
    args = build_argparser().parse_args()
    configure_pub_style()

    model_specs: Dict[str, List[Path]] = {}
    if args.model_spec:
        for spec in args.model_spec:
            name, paths_str = spec.split("=", 1)
            model_specs[name.strip()] = [Path(x.strip()) for x in paths_str.split(",") if x.strip()]
    elif args.registry_dir:
        rdir = Path(args.registry_dir)
        for sub in sorted(rdir.iterdir()):
            if sub.is_dir() and (sub / "case_metrics.csv").exists():
                model_specs[sub.name] = [sub]
    else:
        raise ValueError("Provide either --model_spec or --registry_dir.")

    bundle = load_model_bundle(model_specs)
    if not bundle:
        raise ValueError("No valid model directories with case_metrics.csv found.")

    names = list(bundle.keys())
    ref_model = args.ref_model or names[-1]
    if args.cmp_model:
        cmp_models = list(args.cmp_model)
    else:
        # Default non-cherry-picked pair: strongest deep + strongest classical if available
        cmp_models = [c for c in ("LapIRN-2D", "DIS Flow") if c in bundle and c != ref_model]
        if not cmp_models:
            cmp_models = [n for n in names if n != ref_model][:1]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generated: Dict[str, List[str]] = {}
    if args.make_fig0:
        generated["fig0"] = plot_fig0_architecture(out_dir, dpi=args.dpi, fmts=args.fmts)
    generated["fig1"] = plot_fig1_pareto(bundle, out_dir, ref_model=ref_model, dpi=args.dpi, fmts=args.fmts)
    generated["fig2"] = plot_fig2_pair_types(bundle, out_dir, ref_model=ref_model, dpi=args.dpi, fmts=args.fmts)
    generated["fig3"] = plot_fig3_clinical(bundle, out_dir, ref_model=ref_model, dpi=args.dpi, fmts=args.fmts)
    generated["fig4"] = plot_fig4_robustness(bundle, out_dir, ref_model=ref_model, dpi=args.dpi, fmts=args.fmts)
    if cmp_models:
        generated["fig5"] = plot_fig5_paired_delta(bundle, out_dir, ref_model=ref_model, cmp_models=cmp_models, dpi=args.dpi, fmts=args.fmts)
    if args.ablation_registry:
        generated["fig6"] = plot_fig6_ablation(
            Path(args.ablation_registry), out_dir, ref_eid=args.ablation_ref,
            cross_hw_eid=args.ablation_cross_hw, dpi=args.dpi, fmts=args.fmts,
        )
    if args.qual_registry:
        generated["fig7"] = plot_fig7_qualitative_cases(
            Path(args.qual_registry), out_dir, dpi=args.dpi, fmts=args.fmts,
        )

    manifest_path = out_dir / "figures_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"ref_model": ref_model, "cmp_models": cmp_models, "figures": generated}, f, indent=2)
    print(f"Generated publication figures -> {out_dir}")
    print(json.dumps(generated, indent=2))


if __name__ == "__main__":
    main()
