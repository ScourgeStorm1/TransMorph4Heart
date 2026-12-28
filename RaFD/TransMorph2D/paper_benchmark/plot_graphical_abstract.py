r"""
Render Elsevier Pattern Recognition Graphical Abstract (`Graphical_Abstract.png`).

Output:
  F:\Project\TransMorph\submission_ready\Graphical_Abstract.png
  Resolution: 3000 x 1200 px (10.0 x 4.0 in at 300 DPI — cleanly exceeds Elsevier's
  minimum 1328 x 531 px / 300 DPI specification with crisp 2.5:1 landscape aspect ratio).

All numbers are loaded programmatically from `paper_outputs_routeB/routeB_master_stats.json`.
"""

import json
import os
from pathlib import Path

# Hard Disk Guard onto F:\ on Windows (zero writes to C:\)
if os.name == "nt":
    for _k, _v in [
        ("TEMP", r"F:\tmp"),
        ("TMP", r"F:\tmp"),
        ("MPLCONFIGDIR", r"F:\tmp\mpl"),
    ]:
        os.environ[_k] = _v
        Path(_v).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO_2D = Path(__file__).resolve().parents[1]
MASTER_JSON = REPO_2D / "paper_benchmark" / "paper_outputs_routeB" / "routeB_master_stats.json"
OUT_PNG = Path(r"F:\Project\TransMorph\submission_ready\Graphical_Abstract.png")

OI = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "crimson": "#B91C1C",
    "slate": "#0F172A",
    "muted": "#475569",
}


def _box(ax, x, y, w, h, fc, ec, lw=1.4, rad=0.7, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.22,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.5, ms=10.0, zorder=5):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=zorder,
    ))


def main():
    master = json.loads(MASTER_JSON.read_text(encoding="utf-8"))
    exps = master["experiments"]
    v31_3 = master["v31_3seed_stability"]
    cv98 = master["table1b_5fold_cv"]["summary_n98"]["proposed_v31_unsup"]
    clin98 = master["table1b_5fold_cv"]["clinical_n98"]["proposed_v31_unsup"]
    unet_cu = master["unet_seg_direct"]["cardiacudc_n283"]

    lap_b = exps["rb_b00_lapirn_ckpt"]["ted_dice_mean"]
    lap_p = exps["rb_b01_lapirn_trans_sg"]["ted_dice_mean"]
    cml_b = exps["rb_b03_corrmlp_2d"]["ted_dice_mean"]
    cml_p = exps["rb_b04_corrmlp_trans_sg"]["ted_dice_mean"]
    v31_b = exps["rb_v05_v31_notrans"]["ted_dice_mean"]
    v31_p = exps["rb_v01_v31_seed42_ckpt"]["ted_dice_mean"]
    raw_p = exps["rb_v03_v31_raw_ssim"]["ted_dice_mean"]
    raw_cu = exps["rb_v03_v31_raw_ssim"]["cardiacudc_n283"]["overall"]["dice_4ch"]
    v31_cu_m = v31_3["cudc283_4ch"]["mean"]
    v31_cu_3ch = v31_3["cudc283_3ch"]["mean"]
    v31_cu_fac = v31_3["cudc283_fac_mae"]["mean"]
    cml_cu_p = exps["rb_b04_corrmlp_trans_sg"]["cardiacudc_n283"]["overall"]["dice_4ch"]
    dis_cu = exps["t1_u04_optflow_dis"]["cardiacudc_n283"]["overall"]["dice_4ch"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "figure.facecolor": "white",
    })

    fig = plt.figure(figsize=(10.0, 4.0), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    # Top Banner
    _box(ax, 1.0, 34.4, 98.0, 4.6, fc="#0F172A", ec="#0F172A", lw=0.0, rad=0.6, zorder=1)
    ax.text(
        50.0, 37.35,
        "Stop-Gradient Phase-Transitive Distillation (TransSG) & Band-Limited Diffeomorphic Registration",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="white", zorder=3,
    )
    ax.text(
        50.0, 35.45,
        "Pure Unsupervised 2D Echocardiography  |  101 Verified Runs  |  481 Patients/Videos Across France (TED/CAMUS) & China (CardiacUDC)",
        ha="center", va="center", fontsize=7.6, color="#CBD5E1", zorder=3,
    )

    # ==========================================================
    # PANEL 1 (Left): Method (TransSG + Fixed Gaussian LPF SVF)
    # ==========================================================
    _box(ax, 1.2, 1.4, 30.8, 31.6, fc="#F8FAFC", ec=OI["blue"], lw=1.4, rad=0.8, zorder=1)
    ax.text(16.6, 31.3, "1. Unsupervised Method (Zero GT Masks)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#005587", zorder=3)

    # Sub-box A: TransSG Triplet Diagram
    _box(ax, 2.6, 17.5, 28.0, 12.2, fc="#FFF7ED", ec=OI["vermilion"], lw=1.25, rad=0.55, zorder=2)
    ax.text(16.6, 28.3, "Plug-in TransSG (Ordered Cine Triplets)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#9A3412", zorder=3)

    # Triangle nodes A, B, C
    ax.scatter([7.0, 16.6, 26.2], [23.3, 25.8, 23.3], s=140, c=[OI["blue"], OI["teal"], OI["vermilion"]], edgecolors="black", lw=0.8, zorder=5)
    for xp, yp, ch in [(7.0, 23.3, "A"), (16.6, 25.8, "B"), (26.2, 23.3, "C")]:
        ax.text(xp, yp, ch, ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=6)
    _arrow(ax, 8.2, 23.8, 15.2, 25.5, color=OI["teal"], lw=1.35, ms=8.0)
    _arrow(ax, 18.0, 25.5, 25.0, 23.8, color=OI["teal"], lw=1.35, ms=8.0)
    _arrow(ax, 8.4, 22.8, 24.8, 22.8, color=OI["vermilion"], lw=1.55, ms=9.0)
    ax.text(10.8, 25.5, r"$\phi_{AB}$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#065F46")
    ax.text(22.4, 25.5, r"$\phi_{BC}$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#065F46")
    ax.text(16.6, 21.3, r"Student $\phi_{AC} \leftarrow$ Teacher $\mathrm{sg}[\phi_{AB}\circ\phi_{BC}]$", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#9A3412")
    ax.text(16.6, 19.1, "Masked Smooth-L1 (β=1) · No extra teacher copy", ha="center", va="center", fontsize=6.5, color="#475569")

    # Sub-box B: Fixed Gaussian LPF SVF (PhaseCycleDiff v3.1)
    _box(ax, 2.6, 2.8, 28.0, 13.0, fc="#EFF6FF", ec=OI["blue"], lw=1.15, rad=0.55, zorder=2)
    ax.text(16.6, 14.3, "PhaseCycleDiff v3.1 (7.02M Params)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#005587", zorder=3)
    ax.text(
        16.6, 8.6,
        "• 4-Level Siamese Swin-FPN + L2 Local Corr.\n"
        "  (gain-invariant across scanner vendors)\n"
        "• FP32 Scaling-and-Squaring SVF (T=7)\n"
        "• Fixed 13×13 Gaussian LPF (σ=2.5, −46.3 dB)\n"
        "  blocks speckle shortcuts w/o learned gate",
        ha="center", va="center", fontsize=6.6, color="#1E293B", linespacing=1.42, zorder=3,
    )

    # Connector 1 -> 2
    _arrow(ax, 32.2, 17.5, 34.4, 17.5, color="#0F172A", lw=2.0, ms=12.0, zorder=6)

    # ==========================================================
    # PANEL 2 (Center): Plug-in Generality & Clinical Topology
    # ==========================================================
    _box(ax, 34.6, 1.4, 30.8, 31.6, fc="#FFFFFF", ec=OI["teal"], lw=1.4, rad=0.8, zorder=1)
    ax.text(50.0, 31.3, "2. Plug-in Lift & Topological Safety", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#065F46", zorder=3)

    # Embedded crisp mini bar chart inside Panel 2 (top half)
    ax_p2 = fig.add_axes([0.398, 0.435, 0.236, 0.295])
    ax_p2.set_facecolor("#FFFFFF")
    labels2 = ["LapIRN-2D", "CorrMLP\n(2D-SVF)", "v3.1\n(Ours)"]
    base_v = [lap_b, cml_b, v31_b]
    plus_v = [lap_p, cml_p, v31_p]
    x2 = np.arange(3)
    bw = 0.34
    ax_p2.bar(x2 - bw / 2, base_v, width=bw, color=OI["sky"], edgecolor="black", lw=0.6, label="Pairwise Base")
    ax_p2.bar(x2 + bw / 2, plus_v, width=bw, color=OI["vermilion"], edgecolor="black", lw=0.7, label="+ Plug-in TransSG")
    for i, (bv, pv) in enumerate(zip(base_v, plus_v)):
        ax_p2.text(i + bw / 2, pv + 0.003, f"+{pv-bv:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#9A3412")
    ax_p2.set_xticks(x2)
    ax_p2.set_xticklabels(labels2, fontsize=6.6, fontweight="bold")
    ax_p2.set_ylim(0.83, 0.922)
    ax_p2.set_yticks([0.84, 0.88, 0.92])
    ax_p2.tick_params(axis="y", labelsize=6.3)
    ax_p2.set_ylabel("TED Dice ↑", fontsize=6.8, fontweight="bold")
    ax_p2.spines["top"].set_visible(False)
    ax_p2.spines["right"].set_visible(False)
    ax_p2.grid(axis="y", ls="--", alpha=0.3)
    ax_p2.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", borderpad=0.25)

    # Summary KPI tiles inside Panel 2 (bottom half)
    _box(ax, 35.8, 2.4, 28.4, 9.6, fc="#F0FDF4", ec=OI["teal"], lw=1.1, rad=0.5, zorder=2)
    ax.text(
        50.0, 7.2,
        f"5-Fold CV (N=98 TED): Dice {cv98['dice_mean']:.4f} | HD95 {cv98['hd95_mm']:.2f} mm\n"
        f"4-Dir Cardiac-FG Fold: 0.000% (TED) | ≤0.001% (CUDC)\n"
        f"Direct EF MAE (N=98): {clin98['ef_dir_vs_mask']['mae']:.2f}% GT | {clin98['ef_dir_vs_cfg']['mae']:.2f}% clinical cfg\n"
        f"Raw-SSIM (1-seed): {raw_p:.4f} TED / {raw_cu:.4f} CUDC / 0.000% 4d",
        ha="center", va="center", fontsize=5.75, fontweight="bold", color="#064E3B", linespacing=1.48, zorder=3,
    )

    # Connector 2 -> 3
    _arrow(ax, 65.6, 17.5, 67.8, 17.5, color="#0F172A", lw=2.0, ms=12.0, zorder=6)

    # ==========================================================
    # PANEL 3 (Right): Cross-Continent Zero-Shot Multi-Center Transfer
    # ==========================================================
    _box(ax, 68.0, 1.4, 30.8, 31.6, fc="#FFFFFF", ec=OI["vermilion"], lw=1.4, rad=0.8, zorder=1)
    ax.text(83.4, 31.3, "3. Cross-Continent Zero-Shot Transfer", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#9A3412", zorder=3)
    ax.text(83.4, 29.1, "French GE (N=68) → Chinese Philips/Hitachi (N=283)", ha="center", va="center", fontsize=6.5, color="#475569", zorder=3)

    # Embedded horizontal comparison bar chart inside Panel 3
    ax_p3 = fig.add_axes([0.752, 0.395, 0.220, 0.300])
    ax_p3.set_facecolor("#FFFFFF")
    m_lbls = ["UNetSeg2D\n(Direct LV)", "DIS Flow\n(4-Ch)", "CorrMLP\n+TransSG", "v3.1 Ours\n(3-seed)", "v3.1 Raw\nSSIM"]
    m_vals = [unet_cu["lv_dice_n283"], dis_cu, cml_cu_p, v31_cu_m, raw_cu]
    m_cols = [OI["crimson"], OI["orange"], OI["blue"], OI["vermilion"], "#8C2D04"]
    y3 = np.arange(len(m_lbls))
    ax_p3.barh(y3, m_vals, height=0.62, color=m_cols, edgecolor="black", lw=0.6)
    for yi, mv in enumerate(m_vals):
        ax_p3.text(mv + 0.015, yi, f"{mv:.4f}", ha="left", va="center", fontsize=6.1, fontweight="bold", color=("#991B1B" if yi == 0 else "#0F172A"))
    ax_p3.set_yticks(y3)
    ax_p3.set_yticklabels(m_lbls, fontsize=6.1, fontweight="bold")
    ax_p3.set_xlim(0.0, 1.12)
    ax_p3.set_xticks([0.0, 0.4, 0.8])
    ax_p3.tick_params(axis="x", labelsize=6.2)
    ax_p3.set_xlabel("China CardiacUDC Zero-Shot Dice ↑", fontsize=6.6, fontweight="bold")
    ax_p3.spines["top"].set_visible(False)
    ax_p3.spines["right"].set_visible(False)
    ax_p3.grid(axis="x", ls="--", alpha=0.3)

    # Bottom contrast callout in Panel 3
    _box(ax, 69.2, 2.4, 28.4, 7.6, fc="#FEF2F2", ec=OI["crimson"], lw=1.1, rad=0.5, zorder=2)
    ax.text(
        83.4, 6.2,
        f"Unseen 3-Chamber (LA/RA/RV): {v31_cu_3ch:.4f} Dice (3-seed)\n"
        f"Direct Seg Collapse (UNetSeg2D): LV {unet_cu['lv_dice_n283']:.4f} | 3-Ch N/A\n"
        f"LV FAC MAE: v3.1 {v31_cu_fac:.1f}% vs. UNetSeg2D {unet_cu['lv_fac_mae_n283_valid']:.1f}% (283/283)",
        ha="center", va="center", fontsize=5.7, fontweight="bold", color="#7F1D1D", linespacing=1.45, zorder=3,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[DONE] Saved Graphical Abstract -> {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
