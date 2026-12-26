r"""
Publication-Grade 300-DPI Figure Generator (PNG + Vector PDF) for 2D Echocardiography Registration.

Reads structured outputs from `paper_benchmark/results_registry/<exp_id>/` (or legacy
`Quantitative_Results_TED/<exp_id>/`) and `clinical_eval.py` outputs to render:
  - Fig 1: Speckle Shortcut (SSIM vs Dice) & Accuracy-Topology Pareto Frontier (Fold%_Heart vs Dice)
  - Fig 2: Cardiac Phase-Type Breakdown (ED->ES, ES->ED, ED->Mid, Mid->ES, Overall) with SD & sig stars
  - Fig 3: Clinical Downstream Validation (Full-Cycle Frame-Wise Dice Curve, EF Scatter, Bland-Altman)
  - Fig 4: Robustness Analysis (ImageQuality Good/Medium/Poor + Multiplicative Speckle Stress Test)
  - Fig 5: Patient-Level Paired Delta-Dice Improvement Plot (colored by ImageQuality + Wilcoxon p-value)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Force disk guard onto F:\ (override Windows pre-set C:\Users\...\Temp!)
for _k, _v in [("TEMP", r"F:\tmp"), ("TMP", r"F:\tmp"), ("MPLCONFIGDIR", r"F:\tmp\mpl")]:
    os.environ[_k] = _v
    Path(_v).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Colorblind-safe Okabe-Ito / publication palette
PALETTE = [
    "#0072B2",  # Deep Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish Green
    "#CC79A7",  # Reddish Purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky Blue
    "#332288",  # Indigo
    "#882255",  # Wine
    "#44AA99",  # Teal
    "#999933",  # Olive
    "#666666",  # Dark Gray
    "#000000",  # Black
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
        "legend.fontsize": 8.0,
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


def load_model_bundle(model_specs: Dict[str, List[Path]]) -> Dict[str, Dict[str, object]]:
    """Load case_metrics.csv, summary.json, optional clinical_metrics.json/csv, and stress_test.json per model."""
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
            # Aggregate multi-fold clinical phase curves (weighted by fold patient count) & pooled EF stats
            weights = np.array([max(int(j.get("num_patients", 1)), 1) for j in clinical_jsons], dtype=np.float64)
            weights /= weights.sum()
            ph_pct = clinical_jsons[0].get("phase_curve", {}).get("phase_pct", [])
            means_mat = np.array([j.get("phase_curve", {}).get("dice_mean", []) for j in clinical_jsons], dtype=np.float64)
            stds_mat = np.array([j.get("phase_curve", {}).get("dice_std", []) for j in clinical_jsons], dtype=np.float64)
            pooled_mean = (weights[:, None] * means_mat).sum(axis=0)
            # Law of total variance across folds: E[Var] + Var(E)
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

        bundle[name] = {
            "df": df,
            "summary": summary,
            "clinical_json": clinical_json,
            "clinical_df": clinical_df,
            "stress_json": stress_json,
        }
    return bundle


# =========================================================
# Fig 1: Speckle Shortcut & Accuracy-Topology Pareto Frontier
# =========================================================
def plot_fig1_pareto(
    bundle: Dict[str, Dict[str, object]],
    out_dir: Path,
    ref_model: Optional[str] = None,
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    names = list(bundle.keys())

    for idx, name in enumerate(names):
        df = bundle[name]["df"]
        dice = float(df["dice_after"].mean())
        ssim = float(df["ssim_after"].mean())
        ed_es = float(df[df["pair_type"] == "ed_to_es"]["dice_after"].mean()) if "ed_to_es" in df["pair_type"].values else dice
        fold_h_pct = float(df["fold_ratio_heart"].mean() * 100.0)
        color = PALETTE[idx % len(PALETTE)]
        is_ref = (name == ref_model)
        marker = "*" if is_ref else "o"
        msize = 220 if is_ref else 95
        edge = "black" if is_ref else "white"

        # Panel (a): SSIM vs Dice (exposing Speckle Shortcut)
        axes[0].scatter(ssim, dice, s=msize, c=color, marker=marker, edgecolors=edge, linewidths=1.1, zorder=5, label=name)
        axes[0].annotate(
            name, (ssim, dice), xytext=(5, 4), textcoords="offset points",
            fontsize=7.8, fontweight=("bold" if is_ref else "normal"),
        )

        # Panel (b): log10(Fold%_Heart + 1e-4) vs Dice (Topology-Accuracy Pareto)
        x_fold = np.log10(max(fold_h_pct, 0.0) + 1e-4)
        axes[1].scatter(x_fold, ed_es, s=msize, c=color, marker=marker, edgecolors=edge, linewidths=1.1, zorder=5)
        axes[1].annotate(
            f"{name}\n({fold_h_pct:.2f}%)", (x_fold, ed_es), xytext=(5, 4), textcoords="offset points",
            fontsize=7.5, fontweight=("bold" if is_ref else "normal"),
        )

    axes[0].set_xlabel("Image Similarity (SSIM) ↑")
    axes[0].set_ylabel("Overall Anatomical Dice ↑")
    axes[0].set_title("(a) Image SSIM vs. Anatomical Accuracy")

    axes[1].set_xlabel(r"Myocardial Folding $\log_{10}(\mathrm{Fold\%}_{\mathrm{Heart}} + 10^{-4})$  (Left = Topology-Safe)")
    axes[1].set_ylabel("Large-Deformation ED→ES Dice ↑")
    axes[1].set_title("(b) Accuracy–Topology Pareto Frontier")
    axes[1].axvline(np.log10(0.5 + 1e-4), color="#D55E00", linestyle=":", linewidth=1.1, alpha=0.8)
    axes[1].text(np.log10(0.5 + 1e-4) + 0.05, axes[1].get_ylim()[0] + 0.005, "0.5% Fold", color="#D55E00", fontsize=7.5)

    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig1_speckle_shortcut_pareto", dpi=dpi, fmts=fmts)


# =========================================================
# Fig 2: Cardiac Phase-Type Breakdown (Grouped Bars + Patient Dots)
# =========================================================
def plot_fig2_pair_types(
    bundle: Dict[str, Dict[str, object]],
    out_dir: Path,
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    pair_order = ["ed_to_es", "es_to_ed", "ed_to_mid", "mid_to_es", "Overall"]
    pair_labels = ["ED→ES\n(Systole)", "ES→ED\n(Diastole)", "ED→Mid", "Mid→ES", "Overall"]
    names = list(bundle.keys())
    n_models = len(names)
    x = np.arange(len(pair_order))
    width = min(0.78 / max(n_models, 1), 0.28)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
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
                stds.append(float(vals.std(ddof=0)) if len(vals) else 0.0)
            offset = (m_idx - (n_models - 1) / 2.0) * width
            color = PALETTE[m_idx % len(PALETTE)]
            ax.bar(
                x + offset, means, width=width * 0.92, yerr=stds, capsize=2.5,
                label=name, color=color, alpha=0.88, edgecolor="black", linewidth=0.5,
                error_kw={"elinewidth": 0.9, "alpha": 0.75},
            )
        ax.set_xticks(x)
        ax.set_xticklabels(pair_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if metric_col == "dice_after":
            ax.set_ylim(max(0.45, ax.get_ylim()[0] - 0.02), min(1.02, ax.get_ylim()[1] + 0.03))
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")
    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig2_phase_breakdown", dpi=dpi, fmts=fmts)


# =========================================================
# Fig 3: Clinical Downstream Validation (Cycle Curve + EF Scatter + Bland-Altman)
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
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))

    # Panel (a): Full-cycle frame-by-frame Dice trajectory
    for idx, name in enumerate(clin_models):
        pc = bundle[name]["clinical_json"].get("phase_curve", {})
        ph = np.asarray(pc.get("phase_pct", []), dtype=np.float64)
        mu = np.asarray(pc.get("dice_mean", []), dtype=np.float64)
        sd = np.asarray(pc.get("dice_std", []), dtype=np.float64)
        if ph.size == 0:
            continue
        color = PALETTE[idx % len(PALETTE)]
        lw = 2.4 if name == focus_name else 1.6
        axes[0].plot(ph, mu, label=name, color=color, linewidth=lw)
        axes[0].fill_between(ph, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=0.14)
    axes[0].set_xlabel("Cardiac Cycle Phase (% of Cycle: ED → ES → ED)")
    axes[0].set_ylabel("Propagated Mask Dice ↑")
    axes[0].set_title("(a) Full-Cycle Sequential Tracking Drift")
    axes[0].set_ylim(0.55, 1.02)
    axes[0].legend(frameon=True, facecolor="white", loc="lower left")

    # Panel (b) & (c): EF Correlation & Bland-Altman for focus_name (vs GT-Mask Area-Length EF)
    cdf = bundle[focus_name]["clinical_df"]
    cj = bundle[focus_name]["clinical_json"]
    yt = cdf["ef_gt_mask"].to_numpy(dtype=np.float64)
    yp = cdf["ef_pred_direct"].to_numpy(dtype=np.float64)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    st = cj.get("ef_direct_vs_gt_mask", {})

    lo = min(float(np.min(yt)), float(np.min(yp))) - 4.0 if yt.size else 0.0
    hi = max(float(np.max(yt)), float(np.max(yp))) + 4.0 if yt.size else 80.0
    axes[1].plot([lo, hi], [lo, hi], "k--", linewidth=1.1, alpha=0.7, label="Identity")
    axes[1].scatter(yt, yp, c="#0072B2", s=45, alpha=0.85, edgecolors="white", linewidths=0.6)
    if yt.size >= 2 and np.std(yt) > 1e-6:
        slope, intercept = np.polyfit(yt, yp, 1)
        xs = np.linspace(lo, hi, 50)
        axes[1].plot(xs, slope * xs + intercept, color="#D55E00", linewidth=1.6, label="Linear Fit")
    axes[1].set_xlim(lo, hi)
    axes[1].set_ylim(lo, hi)
    axes[1].set_xlabel("Ground-Truth 4CH Area-Length EF (%)")
    axes[1].set_ylabel(f"{focus_name} Predicted EF (%)")
    axes[1].set_title(
        f"(b) LV EF Agreement (r={st.get('pearson_r', float('nan')):.3f}, MAE={st.get('mae', float('nan')):.2f}%)"
    )
    axes[1].legend(loc="upper left", frameon=True)

    # Panel (c): Bland-Altman
    mean_ef = 0.5 * (yt + yp)
    diff_ef = yp - yt
    bias = st.get("ba_bias", float(np.mean(diff_ef)) if diff_ef.size else 0.0)
    loa_lo = st.get("ba_loa_low", bias - 1.96 * float(np.std(diff_ef, ddof=1)) if diff_ef.size > 1 else 0.0)
    loa_hi = st.get("ba_loa_high", bias + 1.96 * float(np.std(diff_ef, ddof=1)) if diff_ef.size > 1 else 0.0)
    axes[2].scatter(mean_ef, diff_ef, c="#009E73", s=45, alpha=0.85, edgecolors="white", linewidths=0.6)
    axes[2].axhline(bias, color="#0072B2", linestyle="-", linewidth=1.5, label=f"Bias: {bias:+.2f}%")
    axes[2].axhline(loa_hi, color="#D55E00", linestyle="--", linewidth=1.2, label=f"+1.96 SD: {loa_hi:+.2f}%")
    axes[2].axhline(loa_lo, color="#D55E00", linestyle="--", linewidth=1.2, label=f"-1.96 SD: {loa_lo:+.2f}%")
    axes[2].axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
    axes[2].set_xlabel("Mean of Predicted & GT EF (%)")
    axes[2].set_ylabel("Predicted − GT EF (%)")
    axes[2].set_title(f"(c) Bland–Altman Plot ({focus_name})")
    axes[2].legend(loc="best", frameon=True)

    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig3_clinical_tracking_ef", dpi=dpi, fmts=fmts)


# =========================================================
# Fig 4: Robustness (ImageQuality Stratification + Speckle Stress Curves)
# =========================================================
def plot_fig4_robustness(
    bundle: Dict[str, Dict[str, object]],
    out_dir: Path,
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    stress_models = [k for k, v in bundle.items() if v["stress_json"] is not None]
    ncols = 2 if stress_models else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.4))
    if ncols == 1:
        axes = [axes]

    # Panel (a): ImageQuality Good / Medium / Poor
    quals = ["Good", "Medium", "Poor"]
    names = list(bundle.keys())
    x = np.arange(len(quals))
    width = min(0.75 / max(len(names), 1), 0.28)
    for m_idx, name in enumerate(names):
        df = bundle[name]["df"]
        means, stds = [], []
        for q in quals:
            sub = df[df["image_quality"] == q]["dice_after"].astype(float).dropna()
            means.append(float(sub.mean()) if len(sub) else float("nan"))
            stds.append(float(sub.std(ddof=0)) if len(sub) else 0.0)
        offset = (m_idx - (len(names) - 1) / 2.0) * width
        axes[0].bar(
            x + offset, means, width=width * 0.92, yerr=stds, capsize=2.5,
            label=name, color=PALETTE[m_idx % len(PALETTE)], alpha=0.88, edgecolor="black", linewidth=0.5,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(quals)
    axes[0].set_xlabel("TED Clinical Image Quality")
    axes[0].set_ylabel("Foreground Dice ↑")
    axes[0].set_title("(a) Performance Stratified by Image Quality")
    axes[0].set_ylim(0.55, 1.00)
    axes[0].legend(frameon=True, loc="lower right")

    # Panel (b): Multiplicative Speckle Stress Test
    if stress_models:
        ax = axes[1]
        for idx, name in enumerate(stress_models):
            conds = bundle[name]["stress_json"]["conditions"]
            sp_items = sorted(
                [(v["level"], v["dice_mean"], v["dice_std"]) for k, v in conds.items() if v.get("mode") == "speckle"],
                key=lambda t: t[0],
            )
            if not sp_items:
                continue
            lvls = [t[0] for t in sp_items]
            mus = [t[1] for t in sp_items]
            sds = [t[2] for t in sp_items]
            color = PALETTE[idx % len(PALETTE)]
            ax.errorbar(lvls, mus, yerr=sds, marker="o", linewidth=2.0, capsize=3.0, color=color, label=name)
        ax.set_xlabel(r"Multiplicative Gamma/Rayleigh Speckle Noise Severity $\sigma_s$")
        ax.set_ylabel("Foreground Dice ↑")
        ax.set_title("(b) Zero-Retraining Ultrasound Speckle Stress Test")
        ax.legend(frameon=True, loc="lower left")

    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig4_robustness_quality_speckle", dpi=dpi, fmts=fmts)


# =========================================================
# Fig 5: Patient-Level Paired Improvement Plot (Ours vs Strongest Comparator)
# =========================================================
def plot_fig5_paired_delta(
    bundle: Dict[str, Dict[str, object]],
    out_dir: Path,
    ref_model: str,
    cmp_model: str,
    dpi: int = 300,
    fmts: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    if ref_model not in bundle or cmp_model not in bundle:
        return []
    df_r = bundle[ref_model]["df"]
    df_c = bundle[cmp_model]["df"]

    pat_r = df_r.groupby("patient_id").agg(dice_r=("dice_after", "mean"), qual=("image_quality", "first"))
    pat_c = df_c.groupby("patient_id").agg(dice_c=("dice_after", "mean"))
    merged = pat_r.join(pat_c, how="inner")
    if merged.empty:
        return []

    merged["delta"] = merged["dice_r"] - merged["dice_c"]
    merged = merged.sort_values("delta", ascending=True)

    fig, ax = plt.subplots(figsize=(max(7.2, min(14.0, len(merged) * 0.25 + 3.0)), 4.2))
    colors = [QUALITY_COLORS.get(str(q), "#777777") for q in merged["qual"]]
    xs = np.arange(len(merged))
    ax.bar(xs, merged["delta"].to_numpy(), color=colors, edgecolor="black", linewidth=0.4, alpha=0.9)
    ax.axhline(0.0, color="black", linewidth=1.0)
    mean_d = float(merged["delta"].mean())
    n_win = int((merged["delta"] > 0).sum())
    ax.axhline(mean_d, color="#0072B2", linestyle="--", linewidth=1.4, label=f"Mean ΔDice = {mean_d:+.4f}")

    if len(merged) <= 24:
        ax.set_xticks(xs)
        ax.set_xticklabels(merged.index.tolist(), rotation=50, ha="right", fontsize=7.5)
    else:
        ax.set_xlabel(f"Unseen Patients Sorted by Gain (N = {len(merged)}, Wins = {n_win}/{len(merged)})")

    ax.set_ylabel(f"Patient-Level ΔDice ({ref_model} − {cmp_model})")
    ax.set_title(f"Per-Patient Registration Gain: {ref_model} vs. {cmp_model} ({n_win}/{len(merged)} Improved)")

    handles = [
        Line2D([0], [0], color=QUALITY_COLORS[q], lw=6, label=f"Quality: {q}")
        for q in ("Good", "Medium", "Poor")
        if q in merged["qual"].values
    ] + [Line2D([0], [0], color="#0072B2", lw=1.4, ls="--", label=f"Mean Δ = {mean_d:+.4f}")]
    ax.legend(handles=handles, frameon=True, loc="upper left")

    plt.tight_layout()
    return _save_fig(fig, out_dir, "fig5_patient_paired_delta", dpi=dpi, fmts=fmts)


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
    p.add_argument("--cmp_model", type=str, default=None, help="Comparator model for Fig 5 paired delta")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--fmts", type=str, nargs="*", default=["png", "pdf"])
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
    cmp_model = args.cmp_model or (names[0] if names[0] != ref_model else (names[-2] if len(names) >= 2 else ref_model))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generated: Dict[str, List[str]] = {}
    generated["fig1"] = plot_fig1_pareto(bundle, out_dir, ref_model=ref_model, dpi=args.dpi, fmts=args.fmts)
    generated["fig2"] = plot_fig2_pair_types(bundle, out_dir, dpi=args.dpi, fmts=args.fmts)
    generated["fig3"] = plot_fig3_clinical(bundle, out_dir, ref_model=ref_model, dpi=args.dpi, fmts=args.fmts)
    generated["fig4"] = plot_fig4_robustness(bundle, out_dir, dpi=args.dpi, fmts=args.fmts)
    if ref_model != cmp_model:
        generated["fig5"] = plot_fig5_paired_delta(bundle, out_dir, ref_model=ref_model, cmp_model=cmp_model, dpi=args.dpi, fmts=args.fmts)

    manifest_path = out_dir / "figures_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"ref_model": ref_model, "cmp_model": cmp_model, "figures": generated}, f, indent=2)
    print(f"Generated publication figures -> {out_dir}")
    print(json.dumps(generated, indent=2))


if __name__ == "__main__":
    main()
