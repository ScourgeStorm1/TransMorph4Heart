r"""
Route B Publication-Grade 300-DPI Vector PDF (+ PNG Preview) Figure Generator.

Generates 6 cohesive, colorblind-safe Okabe-Ito publication figures under
`paper_benchmark/paper_outputs_routeB/figures/`:
  1. `fig1_framework.{pdf,png}`            — StopGrad Phase-Transitive Distillation (TransSG) + Band-Limited SVF architecture
  2. `fig2_plugin_pareto.{pdf,png}`        — (a) Plug-in TransSG lift across 3 architectures; (b) CardiacUDC Accuracy-Topology-Latency Pareto
  3. `fig3_causal_ablation.{pdf,png}`      — (a) Causal controls (No-Trans/Extra-Pairs/No-Detach/EMA/StopGrad/Raw-SSIM); (b) sigma & Vel-Only/No-SVF trade-off
  4. `fig4_cardiacudc_external.{pdf,png}`  — China Multi-Center CardiacUDC (N=283) Site G & Site R qualitative 4-ch contours + quantitative breakdown (incl. UNetSeg2D collapse!)
  5. `fig5_ted_qualitative_stress.{pdf,png}` — TED ED->ES qualitative comparison + multiplicative speckle & acoustic shadow stress robustness
  6. `fig6_clinical_bland_altman.{pdf,png}`  — 5-Fold (N=98) EF vs GT & info.cfg, CardiacUDC N=283 LV FAC error distribution, and 4-dir / closure topology audit

Zero writes to C:\ (all caches/temp forced onto F:\tmp). Runs cleanly on CPU (`CUDA_VISIBLE_DEVICES=''`).
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Hard Disk Guard onto F:\ on Windows (zero writes to C:\)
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
import torch

REPO_2D = Path(__file__).resolve().parents[1]
if str(REPO_2D) not in sys.path:
    sys.path.insert(0, str(REPO_2D))

from paper_benchmark.clinical_eval import build_register_fn, warp_seg_with_pixel_flow
from paper_benchmark.plot_paper_figures import _place_non_overlapping_labels
from tm2d.metrics import jacobian_stats, seg_metrics_multiclass

DEFAULT_REGISTRY = REPO_2D / "paper_benchmark" / "results_registry"
DEFAULT_OUT_DIR = REPO_2D / "paper_benchmark" / "paper_outputs_routeB"
CARDIACUDC_MANIFEST = Path(r"F:\Project\TransMorph\data\CardiacUDC_ext\cardiacudc_pairs.jsonl")
CARDIACUDC_DUP_VIDEO = "Site_R_126/patient-90-4"

# Okabe-Ito Colorblind-Safe Publication Palette
OI = {
    "vermilion": "#D55E00",
    "blue":      "#0072B2",
    "teal":      "#009E73",
    "orange":    "#E69F00",
    "purple":    "#CC79A7",
    "indigo":    "#332288",
    "sky":       "#56B4E9",
    "crimson":   "#B2182B",
    "slate":     "#475569",
    "gray":      "#7F7F7F",
    "olive":     "#999933",
    "wine":      "#882255",
}


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save(fig: plt.Figure, fig_dir: Path, stem: str, dpi: int = 300) -> List[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in ("pdf", "png"):
        p = fig_dir / f"{stem}.{ext}"
        fig.savefig(str(p), dpi=dpi, bbox_inches="tight")
        saved.append(str(p))
    plt.close(fig)
    return saved


# =========================================================
# Fig 1: Architecture & Plug-in TransSG Framework Schematic
# =========================================================
def plot_fig1_framework(fig_dir: Path, dpi: int = 300) -> List[str]:
    fig, ax = plt.subplots(figsize=(15.4, 6.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=1.1, rad=0.6, ls="-", zorder=2):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.22,rounding_size={rad}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(p)

    def arrow(x1, y1, x2, y2, color="#334155", lw=1.2, ls="-", ms=9.5, zorder=5):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.32}",
            color=color, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(a)

    ax.text(
        50.0, 50.4,
        "StopGrad Phase-Transitive Distillation (TransSG) & Band-Limited Multi-Scale SVF (PhaseCycleDiff v3.1)",
        ha="center", va="center", fontsize=11.3, fontweight="bold", color="#0F172A",
    )

    # Panel (a): Shared Siamese Encoder
    box(0.8, 5.2, 22.4, 42.6, fc="#F2F7FD", ec="#0072B2", lw=1.2, rad=0.85, zorder=1)
    ax.text(12.0, 46.5, "(a) Shared Siamese Encoder", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#005587")
    ax.text(12.0, 44.6, "Conv Stems + Swin-FPN (IN/LN, 0 BN)", ha="center", va="center", fontsize=7.5, color="#475569")

    box(2.0, 38.6, 9.0, 4.1, fc="#FFFFFF", ec="#0072B2", lw=1.05, rad=0.45, zorder=3)
    ax.text(6.5, 40.65, "Moving $I_m$\n256×256", ha="center", va="center", fontsize=7.9, fontweight="bold")
    box(13.0, 38.6, 9.0, 4.1, fc="#FFFFFF", ec="#0072B2", lw=1.05, rad=0.45, zorder=3)
    ax.text(17.5, 40.65, "Fixed $I_f$\n256×256", ha="center", va="center", fontsize=7.9, fontweight="bold")
    arrow(6.5, 38.4, 8.6, 36.2, color="#0072B2")
    arrow(17.5, 38.4, 15.4, 36.2, color="#0072B2")

    box(2.0, 31.8, 20.0, 4.2, fc="#DBEAFE", ec="#005587", lw=1.1, rad=0.5, zorder=3)
    ax.text(12.0, 34.4, "SiameseSwinEncoder (Shared)", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#0F172A")
    ax.text(12.0, 32.7, "Encoded once per frame for pairs & triplets", ha="center", va="center", fontsize=6.9, color="#1E40AF")

    feat_ys = [25.9, 19.8, 13.7, 7.6]
    feat_specs = [
        (r"$F^{(3)}$: 1/8 · 32×32 · 96ch", "Swin+FPN global"),
        (r"$F^{(2)}$: 1/4 · 64×64 · 64ch", "Swin+FPN mid"),
        (r"$F^{(1)}$: 1/2 · 128×128 · 32ch", "Conv+FPN edge"),
        (r"$F^{(0)}$: 1/1 · 256×256 · 16ch", "Full-res border"),
    ]
    arrow(12.0, 31.6, 12.0, 30.2, color="#0072B2")
    for fy, (ft, fs) in zip(feat_ys, feat_specs):
        box(2.2, fy, 19.6, 4.3, fc="#FFFFFF", ec="#3B82F6", lw=0.95, rad=0.45, zorder=3)
        ax.text(12.0, fy + 2.85, ft, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A")
        ax.text(12.0, fy + 1.15, fs, ha="center", va="center", fontsize=6.9, color="#475569")

    # Panel (b): 4-Level Band-Limited Correlation-SVF Pyramid
    box(24.7, 5.2, 43.8, 42.6, fc="#FFFBF3", ec="#B45309", lw=1.2, rad=0.85, zorder=1)
    ax.text(46.6, 46.5, "(b) 4-Level Correlation–SVF Pyramid & Fixed Band-Limiting (FP32)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#9A3412")
    ax.text(46.6, 44.6, "L2 Local Correlation (Cross-Center Gain Invariant) + Scaling-and-Squaring SVF (T=7)", ha="center", va="center", fontsize=7.4, color="#475569")

    lvl_ys = [36.2, 27.2, 18.2, 8.0]
    for fy, ly in zip(feat_ys, lvl_ys):
        arrow(22.0, fy + 2.15, 25.9, ly + 2.4, color="#0072B2", lw=1.0, ms=8.0)

    # L3, L2, L1
    pyr_rows = [
        (lvl_ys[0], "L3 (1/8): L2 LocalCorr", r"$r=4$ ($\pm 32$ px) + soft-argmax", r"$\mathrm{VecInt}_{T=7}(\mathbf{v}_3)$", r"$\phi_3 = \exp(\mathbf{v}_3)$"),
        (lvl_ys[1], "L2 (1/4): Warp + Corr", r"Warp by $\uparrow\phi_3$, $r=3$ ($\pm 12$ px)", r"$\mathrm{VecInt}_{T=7}(\mathbf{v}_2)$", r"$\phi_2 = \uparrow\phi_3 \circ \delta\phi_2$"),
        (lvl_ys[2], "L1 (1/2): Warp + Corr", r"Warp by $\uparrow\phi_2$, $r=2$ ($\pm 4$ px)", r"$\mathrm{VecInt}_{T=7}(\mathbf{v}_1)$", r"$\phi_1 = \uparrow\phi_2 \circ \delta\phi_1$"),
    ]
    for y_cur, t1, s1, s2, s3 in pyr_rows:
        box(26.1, y_cur, 13.8, 4.8, fc="#FEF3C7", ec="#D97706", lw=1.0, rad=0.45, zorder=3)
        ax.text(33.0, y_cur + 3.2, t1, ha="center", va="center", fontsize=7.9, fontweight="bold", color="#78350F")
        ax.text(33.0, y_cur + 1.3, s1, ha="center", va="center", fontsize=6.9, color="#78350F")
        box(41.9, y_cur, 11.4, 4.8, fc="#FFFFFF", ec="#D97706", lw=1.0, rad=0.45, zorder=3)
        ax.text(47.6, y_cur + 3.2, "ResDec + SVF", ha="center", va="center", fontsize=7.9, fontweight="bold")
        ax.text(47.6, y_cur + 1.3, s2, ha="center", va="center", fontsize=7.2, color="#475569")
        box(55.3, y_cur, 12.0, 4.8, fc="#FFEDD5", ec="#C2410C", lw=1.05, rad=0.45, zorder=3)
        ax.text(61.3, y_cur + 3.2, "FP32 Compose", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#9A3412")
        ax.text(61.3, y_cur + 1.3, s3, ha="center", va="center", fontsize=7.5, color="#9A3412")
        arrow(40.1, y_cur + 2.4, 41.7, y_cur + 2.4, color="#B45309")
        arrow(53.5, y_cur + 2.4, 55.1, y_cur + 2.4, color="#B45309")

    # L0 Band-Limited
    y0 = lvl_ys[3]
    box(26.1, y0, 13.8, 5.6, fc="#FEF3C7", ec="#D97706", lw=1.0, rad=0.45, zorder=3)
    ax.text(33.0, y0 + 3.9, "L0 (1/1): Fine Warp", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#78350F")
    ax.text(33.0, y0 + 1.8, r"Warp $F_m^{(0)}, I_m$ by $\uparrow\phi_1$" + "\n+ intensity residual cues", ha="center", va="center", fontsize=6.8, color="#78350F")

    box(41.9, y0, 11.4, 5.6, fc="#FFF0E6", ec="#D55E00", lw=1.35, rad=0.45, zorder=3)
    ax.text(47.6, y0 + 4.1, r"Fixed $G_{\sigma=2.5}$ (v3.1)", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#B23A00")
    ax.text(47.6, y0 + 2.3, r"$\delta\phi_0=\exp(G_{2.5}(\mathbf{v}_0))$", ha="center", va="center", fontsize=7.1, color="#7C2D12")
    ax.text(47.6, y0 + 0.85, "(beats learned Gate v3)", ha="center", va="center", fontsize=6.4, style="italic", color="#9A3412")

    box(55.3, y0, 12.0, 5.6, fc="#FED7AA", ec="#D55E00", lw=1.4, rad=0.45, zorder=3)
    ax.text(61.3, y0 + 4.0, r"Final $\phi$ (0.000% TED 4d)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#9A3412")
    ax.text(61.3, y0 + 1.8, r"$G_{2.5}(\uparrow\phi_1 \circ \delta\phi_0)$" + "\nEval: bilinear_onehot", ha="center", va="center", fontsize=6.9, color="#7C2D12")
    arrow(40.1, y0 + 2.8, 41.7, y0 + 2.8, color="#D55E00", lw=1.25)
    arrow(53.5, y0 + 2.8, 55.1, y0 + 2.8, color="#D55E00", lw=1.25)

    for y_hi, y_lo, lbl in [(lvl_ys[0], lvl_ys[1], r"$\uparrow\phi_3$"), (lvl_ys[1], lvl_ys[2], r"$\uparrow\phi_2$"), (lvl_ys[2], lvl_ys[3], r"$\uparrow\phi_1$")]:
        top_lo = y_lo + (5.75 if y_lo == lvl_ys[3] else 4.95)
        ym = 0.5 * (y_hi + top_lo)
        ax.plot([61.3, 61.3, 33.0, 33.0], [y_hi - 0.1, ym, ym, top_lo], color="#C2410C", lw=1.05, ls="--", zorder=4)
        arrow(33.0, ym, 33.0, top_lo, color="#C2410C", lw=1.05, ms=7.8)
        ax.text(47.2, ym + 0.12, lbl, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#9A3412",
                bbox=dict(boxstyle="round,pad=0.06", fc="#FFFBF3", ec="none", alpha=0.9))

    # Bottom bar under (b): Analytical 4-level inverse
    box(24.7, 0.7, 43.8, 3.2, fc="#E6FFFA", ec="#009E73", lw=1.15, rad=0.5, zorder=3)
    ax.text(
        46.6, 2.3,
        r"Approx. Analytical 4-Level Inverse:   $\phi^{-1} = \exp(-G_{2.5}(\mathbf{v}_0))\circ\exp(-\mathbf{v}_1)\circ\exp(-\mathbf{v}_2)\circ\exp(-\mathbf{v}_3)$",
        ha="center", va="center", fontsize=7.7, fontweight="bold", color="#065F46",
    )

    # Panel (c): Unsupervised Losses & Plug-In TransSG
    box(70.0, 5.2, 29.2, 42.6, fc="#F4FAF6", ec="#009E73", lw=1.2, rad=0.85, zorder=1)
    ax.text(84.6, 46.5, "(c) Unsupervised Loss & Plug-in TransSG", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#065F46")
    ax.text(84.6, 44.6, "Track A: Zero GT Masks (Sector ROI Only)", ha="center", va="center", fontsize=7.4, color="#475569")

    box(71.2, 33.6, 26.8, 9.0, fc="#FFFFFF", ec="#009E73", lw=1.05, rad=0.45, zorder=3)
    ax.text(84.6, 41.0, "1. Multi-Scale Sector-ROI Similarity", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#065F46")
    ax.text(
        84.6, 36.9,
        "v3.1: 0.45 MIND + 0.45 LNCC + 0.10 SSIM ($\\sigma_{\\mathrm{sim}}{=}1.0$)\n"
        "Occam's Razor: Raw SSIM ($\\sigma_{\\mathrm{sim}}{=}0$) + $G_{2.5}$ reaches\n"
        "0.8973 TED & 0.8585 CardiacUDC at 0.000% 4-dir fold",
        ha="center", va="center", fontsize=6.95, color="#1E293B", linespacing=1.42,
    )

    box(71.2, 23.1, 26.8, 8.9, fc="#FFFFFF", ec="#0F766E", lw=1.05, rad=0.45, zorder=3)
    ax.text(84.6, 30.4, "2. Exact Topology & Pairwise Inverse Penalties", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#115E59")
    ax.text(
        84.6, 26.4,
        "Scale-consistent $1/s^3$ Bending ($1, 0.125, 0.0156, 0.002$)\n"
        "Jacobian hinge barrier: $\\mathrm{ReLU}(0.1 - \\det J_\\phi)^2$\n"
        "Pairwise Bidirectional IC (MSE): $\\|\\phi_{AB}\\!\\circ\\!\\phi_{BA} - \\mathrm{Id}\\|_2^2$",
        ha="center", va="center", fontsize=6.85, color="#1E293B", linespacing=1.42,
    )

    box(71.2, 6.4, 26.8, 15.1, fc="#FFF5EE", ec="#D55E00", lw=1.45, rad=0.5, zorder=3)
    ax.text(84.6, 20.0, "3. Plug-in StopGrad Triplet Distillation (TransSG)", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#B23A00")
    ax.text(84.6, 18.1, "Model-agnostic: lifts LapIRN, CorrMLP & PhaseCycleDiff", ha="center", va="center", fontsize=6.9, color="#7C2D12")

    ax.scatter([75.6, 84.6, 93.6], [13.5, 16.0, 13.5], s=135, c=[OI["blue"], OI["teal"], OI["vermilion"]], edgecolors="black", lw=0.8, zorder=5)
    for xpt, ypt, ch in [(75.6, 13.5, "A"), (84.6, 16.0, "B"), (93.6, 13.5, "C")]:
        ax.text(xpt, ypt, ch, ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=6)
    arrow(76.7, 14.0, 83.4, 15.7, color=OI["teal"], lw=1.2, ms=7.2)
    arrow(85.8, 15.7, 92.5, 14.0, color=OI["teal"], lw=1.2, ms=7.2)
    arrow(76.8, 13.1, 92.4, 13.1, color=OI["vermilion"], lw=1.35, ms=8.2)
    ax.text(79.3, 15.6, r"$\phi_{AB}$", ha="center", va="center", fontsize=6.9, color="#065F46", fontweight="bold")
    ax.text(89.9, 15.6, r"$\phi_{BC}$", ha="center", va="center", fontsize=6.9, color="#065F46", fontweight="bold")
    ax.text(84.6, 11.8, r"Student $\phi_{AC}$  $\leftarrow$  Teacher $\mathrm{sg}[\phi_{AB}\circ\phi_{BC}]$", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#B23A00")
    ax.text(
        84.6, 8.7,
        r"$0.30\,\mathrm{Masked\ Smooth\ L1}_{\beta=1}(\phi_{AC},\mathrm{sg}[\phi_{AB}\circ\phi_{BC}]) + 0.50\,\mathcal{L}_{\mathrm{img}}$" + "\n"
        r"$+ 0.10\,\mathcal{L}_{\mathrm{SVF\text{-}IC}}\,(\mathrm{L1}) + 0.10\,\mathcal{L}_{\mathrm{loop}}$ (no extra teacher-weight copy)",
        ha="center", va="center", fontsize=6.55, color="#1E293B", linespacing=1.42,
    )

    # Bottom badges
    box(0.8, 0.7, 22.4, 3.2, fc="#F8FAFC", ec="#64748B", lw=1.0, rad=0.5, zorder=3)
    ax.text(
        12.0, 2.3,
        "0.000% TED / <=0.001% CardiacUDC (0.000% Raw-SSIM)\n4-Dir Cardiac-Foreground Folding  ·  7.02M Params",
        ha="center", va="center", fontsize=6.45, fontweight="bold", color="#334155", linespacing=1.32,
    )
    box(70.0, 0.7, 29.2, 3.2, fc="#F5F3FF", ec="#6D28D9", lw=1.0, ls="--", rad=0.5, zorder=3)
    ax.text(84.6, 2.3, r"Track B (Weakly-Sup): $+ 0.5\,\mathcal{L}_{\mathrm{Dice}}$ (0.9023 TED, 0.8605 CUDC)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#5B21B6")

    arrow(67.5, 11.2, 71.0, 13.5, color=OI["vermilion"], lw=1.3)
    arrow(67.5, 20.6, 71.0, 27.5, color="#0F766E", lw=1.15)
    arrow(67.5, 38.6, 71.0, 38.0, color="#009E73", lw=1.15)

    plt.tight_layout()
    return _save(fig, fig_dir, "fig1_framework", dpi=dpi)


# =========================================================
# Fig 2: (a) Plug-in TransSG Lift Across 3 Architectures; (b) CardiacUDC Accuracy-Topology-Latency Pareto
# =========================================================
def plot_fig2_plugin_pareto(master: Dict, fig_dir: Path, dpi: int = 300) -> List[str]:
    exps = master["experiments"]
    t4 = master["table4_plugin_transsg"]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel (a): Plug-in TransSG Cross-Architecture Paired Lift ---
    ax = axes[0]
    fams = [
        ("LapIRN-2D", "rb_b00_lapirn_ckpt", "rb_b07_lapirn_reg025", "rb_b01_lapirn_trans_sg"),
        ("CorrMLP-2D\n(2D-SVF Adapt.)", "rb_b03_corrmlp_2d", "rb_b08_corrmlp_reg025", "rb_b04_corrmlp_trans_sg"),
        ("PhaseCycleDiff\nv3.1", "rb_v05_v31_notrans", None, "rb_v01_v31_seed42_ckpt"),
    ]
    # Show 2 clean grouped metrics per architecture: TED Dice (solid) and CardiacUDC N=283 4-Ch (hatched)
    x = np.arange(len(fams))
    w = 0.25
    for i, (flbl, e_base, e_reg, e_plus) in enumerate(fams):
        r_b = exps[e_base]
        r_p = exps[e_plus]
        # Pairwise base bars
        ax.bar(i - w, r_b["ted_dice_mean"], width=w * 0.88, color=OI["sky"], edgecolor="black", lw=0.6,
               label=("Pairwise Base (TED)" if i == 0 else None), zorder=3)
        ax.bar(i - w, r_b["cardiacudc_n283"]["overall"]["dice_4ch"], width=w * 0.45, color=OI["blue"], alpha=0.85,
               edgecolor="white", lw=0.5, hatch="//", label=("Pairwise Base (CUDC N=283)" if i == 0 else None), zorder=4)

        # Joint reduced-reg control (for LapIRN & CorrMLP)
        if e_reg is not None:
            r_r = exps[e_reg]
            ax.bar(i, r_r["ted_dice_mean"], width=w * 0.88, color="#CBD5E1", edgecolor="black", lw=0.6,
                   label=("Joint λ_reg=0.25, λ_jac=5.0 (TED)" if i == 0 else None), zorder=3)
            ax.bar(i, r_r["cardiacudc_n283"]["overall"]["dice_4ch"], width=w * 0.45, color="#64748B", alpha=0.85,
                   edgecolor="white", lw=0.5, hatch="//", zorder=4)

        # +TransSG bars
        x_p = i + w if e_reg is not None else i + 0.08
        ax.bar(x_p, r_p["ted_dice_mean"], width=w * 0.88, color=OI["vermilion"], edgecolor="black", lw=0.85,
               label=("+ Plug-in TransSG (TED)" if i == 0 else None), zorder=3)
        ax.bar(x_p, r_p["cardiacudc_n283"]["overall"]["dice_4ch"], width=w * 0.45, color="#8C2D04", alpha=0.9,
               edgecolor="white", lw=0.5, hatch="//", label=("+ Plug-in TransSG (CUDC N=283)" if i == 0 else None), zorder=4)

        # Crisp lift annotation above +TransSG bar (exact dynamic Wilcoxon stars!)
        d_ted = r_p["ted_dice_mean"] - r_b["ted_dice_mean"]
        d_cu = r_p["cardiacudc_n283"]["overall"]["dice_4ch"] - r_b["cardiacudc_n283"]["overall"]["dice_4ch"]
        ef_b = r_b["clinical"]["ef_dir_vs_mask"]["mae"]
        ef_p = r_p["clinical"]["ef_dir_vs_mask"]["mae"]
        t4_key = "LapIRN-2D" if "LapIRN" in flbl else ("CorrMLP-2D (2D-SVF adapt.)" if "CorrMLP" in flbl else "PhaseCycleDiff v3.1")
        pt_v = float(t4[t4_key]["ted_wilcoxon"]["p_raw"])
        pc_v = float(t4[t4_key]["cudc283_wilcoxon"]["p_raw"])
        st_t = "***" if pt_v < 1e-3 else ("**" if pt_v < 1e-2 else ("*" if pt_v < 0.05 else ""))
        st_c = "***" if pc_v < 1e-3 else ("**" if pc_v < 1e-2 else ("*" if pc_v < 0.05 else ""))
        ax.annotate(
            f"TED {d_ted:+.3f}{st_t}\nCUDC {d_cu:+.3f}{st_c}\nEF {ef_b:.1f}%→{ef_p:.1f}%",
            xy=(x_p, r_p["ted_dice_mean"] + 0.002),
            xytext=(x_p, r_p["ted_dice_mean"] + 0.013),
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#9A3412",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFF5EE", ec=OI["vermilion"], lw=0.7),
            arrowprops=dict(arrowstyle="-|>", color=OI["vermilion"], lw=0.85),
            zorder=7,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f[0] for f in fams], fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Anatomical Dice ↑ (Outer: TED | Inner Hatched: China CUDC)")
    ax.set_ylim(0.78, 0.975)
    ax.set_title("(a) Model-Agnostic Plug-in TransSG Lift Across 3 Architectures")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=6.9, ncol=2)

    # --- Panel (b): Multi-Center China CardiacUDC (N=283) Accuracy-Topology-Latency Pareto ---
    ax = axes[1]
    pareto_specs = [
        ("t1_u00_identity",            "Identity",                   "X"),
        ("t1_u03_sitk_bspline",        "SITK B-Spline",              "s"),
        ("t1_u01_sitk_diff_demons",    "SITK DiffDemons",            "s"),
        ("t1_u04_optflow_dis",         "DIS Flow",                   "s"),
        ("t1_u05_optflow_farneback",   "Farneback",                  "s"),
        ("rb_b05_transmorph_strong",   "TransMorph (Strong)",        "^"),
        ("rb_b00_lapirn_ckpt",         "LapIRN-2D",                  "D"),
        ("rb_b01_lapirn_trans_sg",     "LapIRN + TransSG",           "D"),
        ("rb_b03_corrmlp_2d",          "CorrMLP-2D (2D-SVF)",        "o"),
        ("rb_b04_corrmlp_trans_sg",    "CorrMLP (2D-SVF) + TransSG", "o"),
        ("s1_proposed_v3_unsup",       "PhaseCycleDiff v3 (Gate)",   "P"),
        ("rb_v04_v31_nocorr",          "v3.1 (No-Corr)",             "v"),
        ("rb_v01_v31_seed42_ckpt",     "PhaseCycleDiff v3.1",        "*"),
        ("rb_v03_v31_raw_ssim",        "v3.1 (Raw-SSIM)",            "*"),
        ("t2_w07_proposed_v31_weak",   "v3.1-W (Weak)",              "*"),
    ]
    lats = [max(float(exps[e]["latency_ms"]), 1.0) for e, _, _ in pareto_specs if np.isfinite(exps[e]["latency_ms"])]
    log_lats = [np.log10(max(float(exps[e]["latency_ms"]), 1.0)) if np.isfinite(exps[e]["latency_ms"]) else np.log10(65.0) for e, _, _ in pareto_specs]
    cmap = plt.cm.viridis_r
    norm = plt.Normalize(vmin=np.log10(5.0), vmax=np.log10(600.0))

    pts_b = {}
    for (eid, lbl, mk), ll in zip(pareto_specs, log_lats):
        cu = exps[eid]["cardiacudc_n283"]["overall"]
        y_v = cu["dice_4ch"]
        f4 = cu["fold_heart_4dir_pct"]
        x_v = float(np.log10(max(f4, 0.0) + 1e-4))
        lat_ms = float(exps[eid]["latency_ms"])
        is_star = (mk == "*")
        col = OI["vermilion"] if eid in ("rb_v01_v31_seed42_ckpt", "rb_v03_v31_raw_ssim") else cmap(norm(ll))
        if eid == "t2_w07_proposed_v31_weak":
            col = "#8C2D04"
        sz = 230.0 if is_star else 88.0
        ax.scatter(x_v, y_v, s=sz, c=[col], marker=mk, edgecolors=("black" if is_star else "white"), linewidths=(1.0 if is_star else 0.7), zorder=(7 if is_star else 5))
        tag = f"{lbl} ({lat_ms:.0f}ms)" if np.isfinite(lat_ms) and lat_ms > 0 else lbl
        pts_b[eid] = (x_v, y_v, tag, eid in ("rb_v01_v31_seed42_ckpt", "rb_v03_v31_raw_ssim", "rb_b04_corrmlp_trans_sg"))

    xs_b = [p[0] for p in pts_b.values()]
    xlim_b = (min(xs_b) - 0.35, max(xs_b) + 0.85)
    ylim_b = (0.71, 0.896)
    ax.set_xlim(*xlim_b)
    ax.set_ylim(*ylim_b)

    x_thr = float(np.log10(0.5 + 1e-4))
    ax.axvline(x_thr, color=OI["vermilion"], ls=":", lw=1.35, alpha=0.85, zorder=2)
    ax.text(
        x_thr + 0.06, 0.742, "0.5% 4-Dir Fold",
        color="#9A3412", fontsize=7.2, fontweight="bold", ha="left", va="center", rotation=90,
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFF5EE", ec=OI["vermilion"], lw=0.7), zorder=7,
    )

    # Explicit collision-free & zero-crossing label placements tuned to exact data coordinates
    # (tx, ty, ha, va)
    label_layout = {
        "rb_v03_v31_raw_ssim":      (-4.22, 0.884, "left",   "center"),
        "rb_v01_v31_seed42_ckpt":   (-2.78, 0.861, "left",   "center"),
        "rb_b04_corrmlp_trans_sg":  (-0.78, 0.883, "center", "center"),
        "s1_proposed_v3_unsup":     ( 0.14, 0.864, "left",   "center"),
        "rb_b03_corrmlp_2d":        (-1.12, 0.844, "right",  "center"),
        "t2_w07_proposed_v31_weak": (-4.22, 0.818, "left",   "center"),
        "rb_v04_v31_nocorr":        (-3.30, 0.834, "left",   "center"),
        "rb_b01_lapirn_trans_sg":   (-1.05, 0.824, "right",  "center"),
        "rb_b00_lapirn_ckpt":       (-1.12, 0.804, "right",  "center"),
        "t1_u01_sitk_diff_demons":  (-4.22, 0.782, "left",   "center"),
        "t1_u03_sitk_bspline":      (-3.75, 0.756, "left",   "center"),
        "t1_u00_identity":          (-3.78, 0.736, "left",   "center"),
        "t1_u04_optflow_dis":       ( 0.18, 0.839, "left",   "center"),
        "t1_u05_optflow_farneback": ( 0.18, 0.790, "left",   "center"),
        "rb_b05_transmorph_strong": ( 0.04, 0.746, "left",   "center"),
    }
    for eid, (xv, yv, tag, bold) in pts_b.items():
        tx, ty, ha, va = label_layout[eid]
        ax.annotate(
            tag,
            xy=(xv, yv), xytext=(tx, ty),
            fontsize=(7.4 if bold else 6.8),
            fontweight=("bold" if bold else "normal"),
            color=("#9A3412" if bold else "#222222"),
            ha=ha, va=va,
            bbox=dict(
                boxstyle="round,pad=0.16",
                fc=("#FFF5EE" if bold else "white"),
                ec=(OI["vermilion"] if bold else "#CCCCCC"),
                alpha=0.95, lw=(0.85 if bold else 0.5),
            ),
            arrowprops=dict(arrowstyle="-", color=(OI["vermilion"] if bold else "#888888"), lw=(0.85 if bold else 0.6)),
            zorder=(8 if bold else 6),
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.02)
    cb.set_ticks([np.log10(10), np.log10(30), np.log10(100), np.log10(500)])
    cb.set_ticklabels(["10", "30", "100", "500"])
    cb.set_label("Isolated Latency (ms/pair)", fontsize=8.0)

    ax.set_xlabel(r"CardiacUDC 4-Dir Cardiac-Foreground ROI Folding $\log_{10}(\mathrm{Fold\%}_{4\mathrm{d}} + 10^{-4})$ (Left = Safe)")
    ax.set_ylabel("China CardiacUDC (N=283) 4-Chamber Dice ↑")
    ax.set_title("(b) Multi-Center Accuracy–Topology–Latency Pareto Frontier")

    plt.tight_layout()
    return _save(fig, fig_dir, "fig2_plugin_pareto", dpi=dpi)


# =========================================================
# Fig 3: (a) Causal Proof of TransSG vs Controls; (b) Band-Limiting & SVF/Vel-Only Trade-Off
# =========================================================
def plot_fig3_causal_ablation(master: Dict, fig_dir: Path, dpi: int = 300) -> List[str]:
    exps = master["experiments"]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.1), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel (a): Causal Controls on Promoted v3.1 (All Same A100 HW) ---
    ax = axes[0]
    causal_specs = [
        ("rb_v05_v31_notrans",             "No-Trans\n(λ=0)",            "#94A3B8"),
        ("rb_v06_v31_extra_pairs_matched", "Extra-Pairs\n(Matched Frames)", "#64748B"),
        ("rb_v08_v31_nodetach",            "No-Detach\nTriplets",        OI["orange"]),
        ("rb_v07_v31_ema_teacher",         "Xiao-Inspired\nEMA (0.99)",  OI["sky"]),
        ("rb_v01_v31_seed42_ckpt",         "StopGrad\nv3.1 (Ours)",      OI["vermilion"]),
        ("rb_v03_v31_raw_ssim",            "Raw-SSIM\n(1-Seed)",         OI["teal"]),
    ]
    xc = np.arange(len(causal_specs))
    w = 0.36
    ted_vals = [exps[e]["ted_dice_mean"] for e, _, _ in causal_specs]
    cu_vals = [exps[e]["cardiacudc_n283"]["overall"]["dice_4ch"] for e, _, _ in causal_specs]
    ef_vals = [exps[e]["clinical"]["ef_dir_vs_mask"]["mae"] for e, _, _ in causal_specs]
    cols = [c for _, _, c in causal_specs]

    ax.bar(xc - w / 2, ted_vals, width=w, color=cols, edgecolor="black", lw=0.75, label="TED Canonical Dice (N=16)", zorder=3)
    ax.bar(xc + w / 2, cu_vals, width=w, color=cols, alpha=0.55, edgecolor="black", lw=0.75, hatch="//", label="China CardiacUDC 4-Ch (N=283)", zorder=3)

    for i, (tv, cv, efv) in enumerate(zip(ted_vals, cu_vals, ef_vals)):
        ax.text(i - w / 2, tv + 0.002, f"{tv:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.text(i + w / 2, cv + 0.002, f"{cv:.3f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(i, 0.806, f"EF {efv:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold",
                color="#0F172A", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#CBD5E1", alpha=0.92))

    # Bracket comparing Extra-Pairs Matched vs StopGrad v3.1
    ax.annotate(
        "Causal lift (not extra frames):\nTED +0.016*, CUDC +0.023***",
        xy=(4 - w / 2, ted_vals[4] + 0.010), xytext=(1.55, 0.916),
        ha="center", va="center", fontsize=7.3, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFF5EE", ec=OI["vermilion"], lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=OI["vermilion"], lw=1.0, connectionstyle="arc3,rad=-0.12"),
        zorder=8,
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl, _ in causal_specs], fontsize=8.0)
    ax.set_ylabel("Anatomical Dice ↑")
    ax.set_ylim(0.80, 0.935)
    ax.set_title("(a) Causal Controls: TransSG vs. Matched Frames & EMA Teacher")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.4)

    # --- Panel (b): Band-Limiting Sigma Sweep + Vel-Only vs No-SVF Trade-Off ---
    ax = axes[1]
    band_specs = [
        ("rb_v10_v31_sigma10",           "σ=1.0"),
        ("rb_v02_v31_vel_only_sigma25",  "Vel-Only\n(σ=2.5)"),
        ("rb_v01_v31_seed42_ckpt",       "Full v3.1\n(σ=2.5)"),
        ("rb_v11_v31_sigma35",           "σ=3.5"),
        ("rb_v09_v31_nosvf",             "No-SVF\n(σ=2.5)"),
        ("rb_v04_v31_nocorr",            "No-Corr\n(σ=2.5)"),
    ]
    xb = np.arange(len(band_specs))
    b_ted = [exps[e]["ted_dice_mean"] for e, _ in band_specs]
    b_cu = [exps[e]["cardiacudc_n283"]["overall"]["dice_4ch"] for e, _ in band_specs]
    b_inv = [exps[e]["topo_analytic_inv_heart_px"] for e, _ in band_specs]
    b_f4 = [exps[e]["cardiacudc_n283"]["overall"]["fold_heart_4dir_pct"] for e, _ in band_specs]

    ax.plot(xb, b_ted, marker="o", lw=2.1, ms=7.0, color=OI["vermilion"], label="TED Dice (N=16) ↑", zorder=5)
    ax.plot(xb, b_cu, marker="s", lw=2.0, ms=6.5, color=OI["blue"], label="China CUDC 4-Ch (N=283) ↑", zorder=5)
    ax.set_ylim(0.830, 0.912)
    ax.set_ylabel("Anatomical Dice ↑", color="#0F172A")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in band_specs], fontsize=8.0)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b_inv_plot = [0.0 if e == "rb_v09_v31_nosvf" else iv for (e, _), iv in zip(band_specs, b_inv)]
    ax2.bar(xb, b_inv_plot, width=0.40, color=OI["purple"], alpha=0.28, edgecolor=OI["wine"], lw=0.8, label="Analytic Inv Residual (px) ↓", zorder=2)
    for i, ((eid, _), iv, fv) in enumerate(zip(band_specs, b_inv, b_f4)):
        if eid == "rb_v09_v31_nosvf":
            ice_h = float(exps[eid]["topo_ice_heart_px"])
            ax2.text(
                i, 0.36, f"N/A\n(Non-SVF;\nICE={ice_h:.2f}px)\nFG 4d:{fv:.3f}%",
                ha="center", va="center", fontsize=6.1, color="#475569", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="#F1F5F9", ec="#94A3B8", alpha=0.95, lw=0.7),
                zorder=6,
            )
        else:
            y_txt = 0.13 if eid == "rb_v04_v31_nocorr" else max(iv * 0.50, 0.14)
            ax2.text(
                i, y_txt, f"{iv:.2f}px\nFG 4d:{fv:.3f}%",
                ha="center", va="center", fontsize=6.3, color="#6B1D4A", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78),
                zorder=6,
            )
    ax2.set_ylim(0.0, 1.55)
    ax2.set_ylabel("Analytic Inverse Residual (px) ↓  [Bar labels: CUDC Cardiac-FG 4-Dir Fold%]", color="#6B1D4A", fontsize=7.6)
    ax2.grid(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", fontsize=7.2)
    ax.set_title("(b) Gaussian LPF σ, Vel-Only Inverse, No-SVF & No-Corr Trade-Offs")

    plt.tight_layout()
    return _save(fig, fig_dir, "fig3_causal_ablation", dpi=dpi)


# =========================================================
# Fig 4: China Multi-Center CardiacUDC (N=283) Qualitative + Quantitative
# =========================================================
def _draw_4ch_contours(ax: plt.Axes, bg_img: np.ndarray, gt_5c: np.ndarray, pred_5c: np.ndarray, disp_px: Optional[np.ndarray] = None):
    ax.imshow(bg_img, cmap="gray", vmin=0.0, vmax=1.0)
    # Subtle warped grid overlay when disp_px is available (step=20px, light alpha)
    if disp_px is not None:
        H, W = bg_img.shape
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        gy = yy + disp_px[0]
        gx = xx + disp_px[1]
        for r in range(16, H, 24):
            ax.plot(gx[r, :], gy[r, :], color="#FDE047", lw=0.45, alpha=0.32)
        for c in range(16, W, 24):
            ax.plot(gx[:, c], gy[:, c], color="#FDE047", lw=0.45, alpha=0.32)

    ch_cols = {1: "#22C55E", 2: "#06B6D4", 3: "#FACC15", 4: "#EC4899"}  # LV lime, LA cyan, RA yellow, RV magenta
    for cls_id, col in ch_cols.items():
        if (gt_5c == cls_id).any():
            ax.contour((gt_5c == cls_id).astype(float), levels=[0.5], colors=[col], linewidths=1.15, linestyles="-", alpha=0.9)
        if (pred_5c == cls_id).any():
            ax.contour((pred_5c == cls_id).astype(float), levels=[0.5], colors=[col], linewidths=1.25, linestyles="--", alpha=0.95)
    ax.set_xlim(0, bg_img.shape[1] - 1)
    ax.set_ylim(bg_img.shape[0] - 1, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def _predict_unet_seg_cpu(ckpt_path: Path, img_np: np.ndarray) -> np.ndarray:
    from paper_benchmark.run_unet_seg_baseline import UNetSeg2D
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    chs = tuple(ckpt.get("channels", (20, 40, 80, 128, 192)))
    model = UNetSeg2D(in_channels=1, num_classes=3, channels=chs).eval()
    model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    with torch.no_grad():
        x = torch.from_numpy(img_np.astype(np.float32)[None, None, ...])
        pred = model(x).argmax(dim=1)[0].numpy().astype(np.int64)
    # Keep only LV (class 1) for 4-chamber overlay (Myo=2 does not exist in CardiacUDC 4-chamber labels)
    return (pred == 1).astype(np.int64)


def plot_fig4_cardiacudc_external(master: Dict, registry_dir: Path, fig_dir: Path, dpi: int = 300) -> List[str]:
    exps = master["experiments"]
    unet_c283 = master["unet_seg_direct"]["cardiacudc_n283"]

    # Load selected representative Site G & Site R ED->ES pairs
    rows = [json.loads(l) for l in CARDIACUDC_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_name = {r["pair_name"]: r for r in rows}
    cases = [
        ("Site G (N=147)\npatient78-4 (ED→ES)", by_name["Site_G_100_patient78-4_ed_to_es_047_to_071"]),
        ("Site R (N=136)\npatient-24-4 (ED→ES)", by_name["Site_R_52_patient-24-4_ed_to_es_000_to_021"]),
    ]

    # Build 8 CPU inference callables (only 2 pairs -> ~6 seconds total on CPU!)
    dev = torch.device("cpu")
    qual_models = [
        ("Identity",                {"identity": True}, False),
        ("DIS Flow",                {"baseline_name": "optflow_dis"}, False),
        ("LapIRN-2D",               {"baseline_name": "LapIRN2D", "exp_dir": str(registry_dir / "rb_b00_lapirn_ckpt"), "ckpt_name": "ep0020.pth.tar"}, False),
        ("CorrMLP-2D\n(2D-SVF)",    {"baseline_name": "CorrMLP2D", "exp_dir": str(registry_dir / "rb_b03_corrmlp_2d"), "ckpt_name": "ep0020.pth.tar"}, False),
        ("CorrMLP (2D-SVF)\n+ TransSG", {"baseline_name": "CorrMLP2D", "exp_dir": str(registry_dir / "rb_b04_corrmlp_trans_sg"), "ckpt_name": "ep0020.pth.tar"}, True),
        ("PhaseCycleDiff\nv3.1 (Ours)", {"proposed_exp_dir": str(registry_dir / "rb_v01_v31_seed42_ckpt"), "ckpt_name": "ep0020.pth.tar"}, True),
        ("PhaseCycleDiff\nv3.1-W",  {"proposed_exp_dir": str(registry_dir / "t2_w07_proposed_v31_weak"), "ckpt_name": "best_dice.pth.tar"}, True),
        ("UNetSeg2D\n(Direct Seg, blind)", {"unet": str(registry_dir / "rb_b06_unet_seg_es" / "checkpoints" / "best_dice.pth.tar")}, False),
    ]

    reg_fns = {}
    for lbl, kw, _ in qual_models:
        if "unet" not in kw:
            fn, _ = build_register_fn(device=dev, **kw)
            reg_fns[lbl] = fn

    # Create combined figure with dedicated whitespace band between qualitative tiles & quantitative panels
    fig = plt.figure(figsize=(16.6, 9.3))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[2.02, 1.25], hspace=0.28)
    gs_top = gs_outer[0].subgridspec(2, 8, hspace=0.18, wspace=0.06)
    gs_bot = gs_outer[1].subgridspec(1, 2, wspace=0.14)

    for r_i, (row_title, item) in enumerate(cases):
        with np.load(item["npz_path"]) as d:
            m_im = d["moving"].astype(np.float32)
            f_im = d["fixed"].astype(np.float32)
            m_s5 = d["moving_seg_5c"].astype(np.int64)
            f_s5 = d["fixed_seg_5c"].astype(np.int64)
        m_t = torch.from_numpy(m_im[None, None, ...])
        f_t = torch.from_numpy(f_im[None, None, ...])
        ms_t = torch.from_numpy(m_s5[None, None, ...])
        fs_t = torch.from_numpy(f_s5[None, None, ...])

        for c_i, (lbl, kw, is_hi) in enumerate(qual_models):
            ax = fig.add_subplot(gs_top[r_i, c_i])
            if "unet" in kw:
                pred_lv = _predict_unet_seg_cpu(Path(kw["unet"]), f_im)
                gt_lv = (f_s5 == 1)
                denom = int(pred_lv.sum()) + int(gt_lv.sum())
                lv_d = (2.0 * int(((pred_lv == 1) & gt_lv).sum()) / denom) if denom > 0 else 0.0
                _draw_4ch_contours(ax, f_im, f_s5, pred_lv, disp_px=None)
                sub_txt = f"LV {lv_d:.3f} | 3Ch N/A"
                ec = OI["crimson"]
            else:
                disp = reg_fns[lbl](m_t, f_t)
                ws = warp_seg_with_pixel_flow(ms_t, disp, num_classes=5, method="bilinear_onehot")
                sa = seg_metrics_multiclass(ws, fs_t, num_classes=5, compute_surface=False)
                js = jacobian_stats(disp, roi_mask=(fs_t > 0).float())
                _draw_4ch_contours(ax, f_im, f_s5, ws[0, 0].numpy(), disp_px=disp[0].numpy())
                sub_txt = f"4Ch {sa['dice']:.3f} | F4d {js['fold_ratio_heart_4dir']*100:.2f}%"
                ec = OI["vermilion"] if is_hi else "#CBD5E1"

            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(ec)
                sp.set_linewidth(1.8 if (is_hi or "unet" in kw) else 0.7)
            if r_i == 0:
                ax.set_title(f"{lbl}\n{sub_txt}", fontsize=7.5, fontweight=("bold" if is_hi else "normal"),
                             color=("#9A3412" if is_hi else ("#991B1B" if "unet" in kw else "#0F172A")), pad=4)
            else:
                ax.set_title(sub_txt, fontsize=7.2, fontweight=("bold" if is_hi else "normal"),
                             color=("#9A3412" if is_hi else ("#991B1B" if "unet" in kw else "#334155")), pad=3)
            if c_i == 0:
                ax.set_ylabel(row_title, fontsize=8.0, fontweight="bold", color="#0F172A", labelpad=5)

    # Legend strip between qualitative and quantitative rows
    ch_handles = [
        Line2D([0], [0], color="#22C55E", lw=2.0, label="LV (1)"),
        Line2D([0], [0], color="#06B6D4", lw=2.0, label="Unseen LA (2)"),
        Line2D([0], [0], color="#FACC15", lw=2.0, label="Unseen RA (3)"),
        Line2D([0], [0], color="#EC4899", lw=2.0, label="Unseen RV (4)"),
        Line2D([0], [0], color="#334155", lw=1.6, ls="-", label="Solid: GT ES Contour"),
        Line2D([0], [0], color="#334155", lw=1.6, ls="--", label="Dashed: Warped / Predicted"),
    ]
    fig.legend(handles=ch_handles, loc="center", bbox_to_anchor=(0.5, 0.392), ncol=6, frameon=True, facecolor="white", fontsize=7.6)

    # Bottom Left Quantitative Panel: Site G vs Site R vs Overall 4-Ch across key methods
    ax_q1 = fig.add_subplot(gs_bot[0, 0])
    q_specs = [
        ("Identity",          "t1_u00_identity",            OI["gray"]),
        ("DIS",               "t1_u04_optflow_dis",         OI["orange"]),
        ("DiffDemons",        "t1_u01_sitk_diff_demons",    OI["teal"]),
        ("LapIRN",            "rb_b00_lapirn_ckpt",         OI["sky"]),
        ("CorrMLP",           "rb_b03_corrmlp_2d",          OI["indigo"]),
        ("CorrMLP\n+TransSG", "rb_b04_corrmlp_trans_sg",    OI["blue"]),
        ("v3.1\n(Ours)",      "rb_v01_v31_seed42_ckpt",     OI["vermilion"]),
        ("v3.1\nRaw-SSIM",    "rb_v03_v31_raw_ssim",        "#A63603"),
        ("v3.1-W",            "t2_w07_proposed_v31_weak",   OI["wine"]),
    ]
    xq = np.arange(len(q_specs))
    w = 0.27
    sg_v = [exps[e]["cardiacudc_n283"]["site_G"]["dice_4ch"] for _, e, _ in q_specs]
    sr_v = [exps[e]["cardiacudc_n283"]["site_R"]["dice_4ch"] for _, e, _ in q_specs]
    u3_v = [exps[e]["cardiacudc_n283"]["overall"]["dice_unseen_3ch"] for _, e, _ in q_specs]
    ax_q1.bar(xq - w, sg_v, width=w, color=OI["blue"], alpha=0.88, edgecolor="black", lw=0.45, label="Site G (N=147)")
    ax_q1.bar(xq,     sr_v, width=w, color=OI["teal"], alpha=0.88, edgecolor="black", lw=0.45, label="Site R (N=136)")
    ax_q1.bar(xq + w, u3_v, width=w, color=OI["vermilion"], alpha=0.92, edgecolor="black", lw=0.45, label="Unseen 3-Ch (LA/RA/RV)")
    ax_q1.set_xticks(xq)
    ax_q1.set_xticklabels([lbl for lbl, _, _ in q_specs], fontsize=7.4)
    ax_q1.set_ylim(0.68, 0.922)
    ax_q1.set_ylabel("Zero-Shot Dice ↑")
    ax_q1.set_title("(b) Multi-Center China CardiacUDC (N=283): Site G, Site R & Unseen 3-Ch")
    ax_q1.legend(loc="upper center", frameon=True, facecolor="white", fontsize=7.3, ncol=3)

    # Bottom Right Quantitative Panel: Per-Chamber Breakdown (LV, LA, RA, RV) incl. UNetSeg2D Collapse!
    ax_q2 = fig.add_subplot(gs_bot[0, 1])
    ch_names = ["LV (Seen in TED)", "Unseen LA", "Unseen RA", "Unseen RV"]
    xc2 = np.arange(len(ch_names))
    c_models = [
        ("UNetSeg2D (Direct Seg Ref., blind)", None, OI["crimson"]),
        ("DIS Flow",               "t1_u04_optflow_dis", OI["orange"]),
        ("LapIRN-2D",              "rb_b00_lapirn_ckpt", OI["sky"]),
        ("CorrMLP (2D-SVF) + TransSG", "rb_b04_corrmlp_trans_sg", OI["blue"]),
        ("PhaseCycleDiff v3.1",    "rb_v01_v31_seed42_ckpt", OI["vermilion"]),
        ("v3.1 (Raw-SSIM, 1-Seed)", "rb_v03_v31_raw_ssim", "#8C2D04"),
    ]
    wc2 = 0.135
    for m_i, (mlbl, eid, col) in enumerate(c_models):
        off = (m_i - (len(c_models) - 1) / 2.0) * wc2
        if eid is None:
            vals = [unet_c283["lv_dice_overall"], 0.0, 0.0, 0.0]
            bars = ax_q2.bar(xc2 + off, vals, width=wc2 * 0.9, color=col, edgecolor="black", lw=0.6, label=mlbl)
            ax_q2.text(xc2[0] + off, vals[0] + 0.02, f"{vals[0]:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=OI["crimson"])
            for k_na in (1, 2, 3):
                ax_q2.text(xc2[k_na] + off, 0.03, "N/A", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=OI["crimson"], rotation=90)
        else:
            ov = exps[eid]["cardiacudc_n283"]["overall"]
            vals = [ov["dice_lv"], ov["dice_la"], ov["dice_ra"], ov["dice_rv"]]
            ax_q2.bar(xc2 + off, vals, width=wc2 * 0.9, color=col, edgecolor="black", lw=0.55, label=mlbl)
    ax_q2.set_xticks(xc2)
    ax_q2.set_xticklabels(ch_names, fontsize=8.0, fontweight="bold")
    ax_q2.set_ylim(0.0, 1.075)
    ax_q2.set_ylabel("Per-Chamber Dice ↑")
    ax_q2.set_title("(c) 4-Chamber Zero-Shot Transfer vs. Direct Segmentation Collapse")
    ax_q2.legend(loc="upper center", frameon=True, facecolor="white", fontsize=6.8, ncol=3)

    fig.suptitle(
        "True Cross-Continent Multi-Center External Validation: Chinese CardiacUDC (N=283; Philips/Hitachi hospitals, no per-video vendor tags)",
        fontsize=10.5, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.subplots_adjust(left=0.045, right=0.99, top=0.905, bottom=0.065)
    return _save(fig, fig_dir, "fig4_cardiacudc_external", dpi=dpi)


# =========================================================
# Fig 5: TED ED->ES Qualitative Comparison + Acoustic Stress Robustness
# =========================================================
def plot_fig5_ted_qualitative_stress(master: Dict, registry_dir: Path, fig_dir: Path, dpi: int = 300) -> List[str]:
    exps = master["experiments"]
    pair = "patient004_4CH_ed_to_es_000_to_026"
    q_cols = [
        ("t1_u00_identity",          "Identity\n(Unregistered)", False),
        ("t1_u04_optflow_dis",       "DIS Flow",                 False),
        ("rb_b04_corrmlp_trans_sg",  "CorrMLP + TransSG",        True),
        ("rb_v01_v31_seed42_ckpt",   "PhaseCycleDiff v3.1",      True),
        ("t2_w07_proposed_v31_weak", "PhaseCycleDiff v3.1-W",    True),
    ]
    # Standardized crop boxes on the 3024x2124 diagnostic PNGs: Grid (R1C3) and Contours (R2C3)
    CROP_GRID = (2296, 800, 2924, 1422)
    CROP_CONT = (2296, 1484, 2924, 2110)

    fig = plt.figure(figsize=(14.6, 8.5))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.85, 1.18], hspace=0.22)
    gs_top = gs_outer[0].subgridspec(2, 5, hspace=0.06, wspace=0.07)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.22)

    for c_i, (eid, lbl, is_hi) in enumerate(q_cols):
        png_p = registry_dir / eid / "figures" / f"{pair}.png"
        df = pd.read_csv(registry_dir / eid / "case_metrics.csv")
        row_m = df[df["pair_name"] == pair].iloc[0]
        im = Image.open(png_p).convert("RGB")
        grid_crop = np.asarray(im.crop(CROP_GRID))
        cont_crop = np.asarray(im.crop(CROP_CONT))

        hdr = f"{lbl}\nDice {row_m['dice_after']:.3f} | HD95 {row_m['hd95_mm_after']:.2f}mm\nFold$_H$ {row_m['fold_ratio_heart']*100:.2f}%"
        for r_i, crop in enumerate([grid_crop, cont_crop]):
            ax = fig.add_subplot(gs_top[r_i, c_i])
            ax.imshow(crop, interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(OI["vermilion"] if is_hi else "#CBD5E1")
                sp.set_linewidth(1.8 if is_hi else 0.75)
            if r_i == 0:
                ax.set_title(hdr, fontsize=7.8, fontweight=("bold" if is_hi else "normal"),
                             color=("#9A3412" if is_hi else "#0F172A"), pad=4, linespacing=1.2)
            if c_i == 0:
                ax.set_ylabel("Warped Grid" if r_i == 0 else "Contours\n(GT/Mov/Warp)", fontsize=8.3, fontweight="bold", labelpad=5)

    # Bottom Left: Multiplicative Gamma/Rayleigh Speckle Stress Sweep
    ax_s1 = fig.add_subplot(gs_bot[0, 0])
    stress_models = [
        ("t1_u04_optflow_dis",       "DIS Flow",                OI["orange"],    "s", 1.7),
        ("t1_u01_sitk_diff_demons",  "SITK DiffDemons",         OI["teal"],      "s", 1.7),
        ("rb_b00_lapirn_ckpt",       "LapIRN-2D",               OI["sky"],       "D", 1.7),
        ("rb_b03_corrmlp_2d",        "CorrMLP-2D",              OI["indigo"],    "o", 1.7),
        ("rb_b04_corrmlp_trans_sg",  "CorrMLP + TransSG",       OI["blue"],      "o", 2.2),
        ("rb_v01_v31_seed42_ckpt",   "PhaseCycleDiff v3.1",     OI["vermilion"], "*", 2.4),
        ("rb_v03_v31_raw_ssim",      "v3.1 (Raw-SSIM)",         "#8C2D04",       "*", 2.4),
        ("t2_w07_proposed_v31_weak", "v3.1-W (Weak)",           OI["wine"],      "P", 2.0),
    ]
    sigmas = [0.0, 0.15, 0.30, 0.45]
    skeys = ["speckle_0.00", "speckle_0.15", "speckle_0.30", "speckle_0.45"]
    for eid, lbl, col, mk, lw in stress_models:
        st = exps[eid]["stress"]
        ys = [st[k]["dice"] for k in skeys]
        ax_s1.plot(sigmas, ys, marker=mk, ms=(7.8 if mk == "*" else 5.5), lw=lw, color=col, label=lbl)
    ax_s1.set_xlabel(r"Multiplicative Gamma/Rayleigh Speckle Severity $\sigma_s$")
    ax_s1.set_ylabel("TED Foreground Dice ↑")
    ax_s1.set_ylim(0.830, 0.908)
    ax_s1.set_title("(b) Zero-Retraining Multiplicative Speckle Stress Sweep")
    ax_s1.legend(loc="lower left", frameon=True, facecolor="white", fontsize=6.9, ncol=2)

    # Bottom Right: Acoustic Shadow & Nonlinear Gain Robustness
    ax_s2 = fig.add_subplot(gs_bot[0, 1])
    xs2 = np.arange(len(stress_models))
    clean_v = [exps[e]["stress"]["speckle_0.00"]["dice"] for e, *_ in stress_models]
    shd_v = [exps[e]["stress"]["shadow_gain"]["dice"] for e, *_ in stress_models]
    s_cols = [c for _, _, c, _, _ in stress_models]
    w2 = 0.36
    ax_s2.bar(xs2 - w2 / 2, clean_v, width=w2, color=s_cols, alpha=0.45, edgecolor="black", lw=0.5, label="Clean")
    ax_s2.bar(xs2 + w2 / 2, shd_v, width=w2, color=s_cols, alpha=0.95, edgecolor="black", lw=0.65, label="Acoustic Shadow+Gain")
    ax_s2.set_xticks(xs2)
    ax_s2.set_xticklabels(["DIS", "Demons", "LapIRN", "CorrMLP", "CorrMLP\n+TSG", "v3.1", "v3.1\nRawSSIM", "v3.1-W"], fontsize=7.0, rotation=20, ha="right")
    ax_s2.set_ylim(0.75, 0.915)
    ax_s2.set_ylabel("TED Foreground Dice ↑")
    ax_s2.set_title("(c) Acoustic Shadow & Gain Stress")
    ax_s2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.2)

    fig.suptitle(
        "TED Large-Deformation ED→ES Qualitative Alignment (patient004, Poor Quality, 26 Frames) & Zero-Retraining Ultrasound Stress Robustness",
        fontsize=10.4, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.subplots_adjust(left=0.05, right=0.99, top=0.89, bottom=0.08)
    return _save(fig, fig_dir, "fig5_ted_qualitative_stress", dpi=dpi)


# =========================================================
# Fig 6: Clinical 5-Fold (N=98) EF vs GT & info.cfg + CardiacUDC FAC + 4-Dir/Closure Topology Audit
# =========================================================
def plot_fig6_clinical_bland_altman(master: Dict, registry_dir: Path, fig_dir: Path, dpi: int = 300) -> List[str]:
    exps = master["experiments"]
    cv_clin = master["table1b_5fold_cv"]["clinical_n98"]

    # Load pooled N=98 clinical_cases.csv for PhaseCycleDiff v3.1
    cdf_v31 = pd.concat(
        [pd.read_csv(registry_dir / f"t4_f{k}_proposed_v31_unsup" / "clinical_cases.csv") for k in range(5)],
        ignore_index=True,
    )
    assert len(cdf_v31) == 98

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))

    # --- (a) 5-Fold (N=98) Direct EF vs. GT-Mask EF ---
    ax = axes[0, 0]
    yt = cdf_v31["ef_gt_mask"].to_numpy(float)
    yp = cdf_v31["ef_pred_direct"].to_numpy(float)
    st_m = cv_clin["proposed_v31_unsup"]["ef_dir_vs_mask"]
    lo, hi = min(yt.min(), yp.min()) - 4, max(yt.max(), yp.max()) + 4
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, alpha=0.75, label="y = x")
    ax.scatter(yt, yp, c=OI["blue"], s=34, alpha=0.82, edgecolors="white", lw=0.5)
    sl, ic = np.polyfit(yt, yp, 1)
    xs = np.linspace(lo, hi, 50)
    ax.plot(xs, sl * xs + ic, color=OI["vermilion"], lw=1.8, label=f"Fit (r={st_m['pearson_r']:.3f}, ICC={st_m['icc_2_1']:.3f})")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("GT-Mask 4CH Area–Length EF (%)")
    ax.set_ylabel("PhaseCycleDiff v3.1 Direct EF (%)")
    ax.set_title(f"(a) 5-Fold N=98 Direct EF vs. GT Mask (MAE={st_m['mae']:.2f}%, Bias={st_m['ba_bias']:+.2f}%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.8)

    # --- (b) 5-Fold (N=98) Direct EF vs. Clinical info.cfg (Bland-Altman) ---
    ax = axes[0, 1]
    yc = cdf_v31["ef_gt_cfg"].to_numpy(float)
    st_c = cv_clin["proposed_v31_unsup"]["ef_dir_vs_cfg"]
    mean_c = 0.5 * (yc + yp)
    diff_c = yp - yc
    ax.scatter(mean_c, diff_c, c=OI["teal"], s=34, alpha=0.82, edgecolors="white", lw=0.5)
    ax.axhline(st_c["ba_bias"], color=OI["blue"], lw=1.6, label=f"Bias: {st_c['ba_bias']:+.2f}% (MAE={st_c['mae']:.2f}%)")
    ax.axhline(st_c["ba_loa_high"], color=OI["vermilion"], ls="--", lw=1.2, label=f"+1.96 SD: {st_c['ba_loa_high']:+.2f}%")
    ax.axhline(st_c["ba_loa_low"], color=OI["vermilion"], ls="--", lw=1.2, label=f"-1.96 SD: {st_c['ba_loa_low']:+.2f}%")
    ax.axhline(0.0, color="gray", ls=":", lw=0.9)
    ax.text(
        0.97, 0.04,
        f"vs. clinical info.cfg (N=98): r={st_c['pearson_r']:.3f}, ICC={st_c['icc_2_1']:.3f}\n"
        f"DiffDemons: 12.4% (r=0.39) | LapIRN: 15.7% (r=0.45) | DIS: 16.7% (r=0.37)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.9, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", alpha=0.94),
    )
    ax.set_xlabel("Mean of Predicted & Clinical info.cfg EF (%)")
    ax.set_ylabel("Predicted − Clinical info.cfg EF (%)")
    ax.set_title("(b) 5-Fold N=98 Bland–Altman vs. Clinical info.cfg EF")
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.5)

    # --- (c) China CardiacUDC (N=283) LV FAC Absolute Error Distribution ---
    ax = axes[1, 0]
    fac_specs = [
        ("Identity",         "t1_u00_identity",            OI["gray"]),
        ("DIS Flow",         "t1_u04_optflow_dis",         OI["orange"]),
        ("LapIRN-2D",        "rb_b00_lapirn_ckpt",         OI["sky"]),
        ("DiffDemons",       "t1_u01_sitk_diff_demons",    OI["teal"]),
        ("CorrMLP\n+TransSG","rb_b04_corrmlp_trans_sg",    OI["blue"]),
        ("v3.1\n(Ours)",     "rb_v01_v31_seed42_ckpt",     OI["vermilion"]),
        ("v3.1\nRaw-SSIM",   "rb_v03_v31_raw_ssim",        "#8C2D04"),
    ]
    box_data = []
    for _, eid, _ in fac_specs:
        df_c = pd.read_csv(registry_dir / eid / "cardiacudc_eval" / "cardiacudc_cases.csv")
        df_c = df_c[(df_c["video_id"] != CARDIACUDC_DUP_VIDEO) & (df_c["pair_type"] == "ed_to_es")]
        box_data.append(df_c["lv_fac_abs_err"].dropna().to_numpy(float))

    bp = ax.boxplot(box_data, patch_artist=True, showfliers=False, widths=0.56,
                    medianprops=dict(color="black", lw=1.6), whiskerprops=dict(lw=1.0), capprops=dict(lw=1.0))
    for patch, (_, _, col) in zip(bp["boxes"], fac_specs):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)
    for i, arr in enumerate(box_data, start=1):
        ax.text(i, np.percentile(arr, 75) + 1.4, f"μ={arr.mean():.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.axhline(master["unet_seg_direct"]["cardiacudc_n283"]["lv_fac_mae"], color=OI["crimson"], ls=":", lw=1.4,
               label=f"UNetSeg2D Collapse MAE = {master['unet_seg_direct']['cardiacudc_n283']['lv_fac_mae']:.1f}%")
    ax.set_xticks(np.arange(1, len(fac_specs) + 1))
    ax.set_xticklabels([lbl for lbl, _, _ in fac_specs], fontsize=7.6)
    ax.set_ylabel("|Pred − GT| LV FAC Error (pp) ↓")
    ax.set_ylim(0, 62)
    ax.set_title("(c) China CardiacUDC (N=283) LV Fractional Area Change Error")
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.4)

    # --- (d) P0 Topology Audit: Pairwise 1-Dir vs 4-Dir Folding + Full-Cycle Composed Closure Folding ---
    ax = axes[1, 1]
    topo_specs = [
        ("DIS Flow",          "t1_u04_optflow_dis",         "optflow_dis"),
        ("SITK DiffDemons",   "t1_u01_sitk_diff_demons",    "sitk_diff_demons"),
        ("LapIRN-2D",         "rb_b00_lapirn_ckpt",         "lapirn_unsup"),
        ("CorrMLP+TransSG",   "rb_b04_corrmlp_trans_sg",    None),
        ("v3 (Gate)",         "s1_proposed_v3_unsup",       "proposed_v3_unsup"),
        ("v3.1 (Ours)",       "rb_v01_v31_seed42_ckpt",     "proposed_v31_unsup"),
    ]
    xt = np.arange(len(topo_specs))
    wt = 0.26
    f1_v = [exps[e]["ted_fold_heart_1d_pct"] for _, e, _ in topo_specs]
    f4_v = [exps[e]["topo_fold_heart_4dir_pct"] for _, e, _ in topo_specs]
    cl_v = [cv_clin[ck]["closure_fold_mean_pct"] if ck else np.nan for _, _, ck in topo_specs]

    ax.bar(xt - wt, f1_v, width=wt, color=OI["sky"], edgecolor="black", lw=0.55, label="TED Pairwise 1-Dir Fold_H (%)")
    ax.bar(xt,      f4_v, width=wt, color=OI["blue"], edgecolor="black", lw=0.55, label="TED Pairwise 4-Dir Fold_H (Liu'24, %)")
    for i, cv_val in enumerate(cl_v):
        if np.isfinite(cv_val):
            ax.bar(i + wt, cv_val, width=wt, color=OI["vermilion"], alpha=0.88, edgecolor="black", lw=0.55,
                   label=("5-Fold N=98 Composed Closure Fold_H (%)" if i == 0 else None))
    for i, (v4, vc) in enumerate(zip(f4_v, cl_v)):
        ax.text(i, v4 + 0.06, f"{v4:.3f}%", ha="center", va="bottom", fontsize=6.6, color="#005587", fontweight="bold")
        if np.isfinite(vc):
            n_nz = cv_clin[topo_specs[i][2]]["closure_fold_nonzero_n"]
            if i == 0:
                ax.text(i + wt - 0.08, vc + 0.07, f"{vc:.2f}%\n({n_nz}/98)", ha="left", va="bottom", fontsize=6.3, color="#9A3412")
            else:
                ax.text(i + wt, vc + 0.06, f"{vc:.2f}%\n({n_nz}/98)", ha="center", va="bottom", fontsize=6.3, color="#9A3412")
    ax.set_xticks(xt)
    ax.set_xticklabels([lbl for lbl, _, _ in topo_specs], fontsize=7.6, rotation=12, ha="right")
    ax.set_ylabel("Heart-ROI Folding (%) ↓")
    ax.set_ylim(0, 4.75)
    ax.set_title("(d) 1-Dir vs. 4-Dir Pairwise Folding & N=98 Composed Closure Audit")
    ax.legend(loc="upper center", frameon=True, facecolor="white", fontsize=7.2)

    plt.tight_layout()
    return _save(fig, fig_dir, "fig6_clinical_bland_altman", dpi=dpi)


def main():
    p = argparse.ArgumentParser("Generate All 6 Route B Publication Figures (300-DPI Vector PDF + PNG)")
    p.add_argument("--registry_dir", type=str, default=str(DEFAULT_REGISTRY))
    p.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--only", type=str, nargs="*", default=None, help="Optional subset: fig1 fig2 fig3 fig4 fig5 fig6")
    args = p.parse_args()

    configure_style()
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    reg_dir = Path(args.registry_dir)
    master = json.loads((out_dir / "routeB_master_stats.json").read_text(encoding="utf-8"))

    want = set(args.only) if args.only else {"fig1", "fig2", "fig3", "fig4", "fig5", "fig6"}
    manifest_path = fig_dir / "figures_manifest.json"
    gen = {}
    if args.only and manifest_path.exists():
        try:
            gen = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            gen = {}
    if "fig1" in want:
        gen["fig1"] = plot_fig1_framework(fig_dir, dpi=args.dpi)
    if "fig2" in want:
        gen["fig2"] = plot_fig2_plugin_pareto(master, fig_dir, dpi=args.dpi)
    if "fig3" in want:
        gen["fig3"] = plot_fig3_causal_ablation(master, fig_dir, dpi=args.dpi)
    if "fig4" in want:
        gen["fig4"] = plot_fig4_cardiacudc_external(master, reg_dir, fig_dir, dpi=args.dpi)
    if "fig5" in want:
        gen["fig5"] = plot_fig5_ted_qualitative_stress(master, reg_dir, fig_dir, dpi=args.dpi)
    if "fig6" in want:
        gen["fig6"] = plot_fig6_clinical_bland_altman(master, reg_dir, fig_dir, dpi=args.dpi)

    gen = {k: gen[k] for k in sorted(gen.keys())}
    manifest_path.write_text(json.dumps(gen, indent=2), encoding="utf-8")
    print(f"[DONE] Rendered Route B figures -> {fig_dir}")
    print(json.dumps(gen, indent=2))


if __name__ == "__main__":
    main()
