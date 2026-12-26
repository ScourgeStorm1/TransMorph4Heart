# TransMorph4Heart — Colab A100-80GB Complete Offload Handoff (51/51 VERIFIED)

- **Completed At (UTC)**: 2026-12-26
- **Hardware**: NVIDIA A100-SXM4-80GB (BF16 backbone + FP32 STN/SVF/losses)
- **Protocol Compliance**: 100% CCF-A locked (`epochs=20`, `batch_size=16`, `lr=2e-4`, `cosine`, `seed=42`, `train_sim_roi=sector`; Track A pure unsup `ep0020.pth.tar`; Track B weakly-sup `best_dice.pth.tar`)
- **Drive Directory**: `/content/drive/MyDrive/Colab-Notebooks/TransMorph4Heart/tm4heart_results/`
- **Audit Result**: **51/51 runs VERIFIED**, **0 NaN/Inf**, **98/98 patients (392 pairs) x 7 methods complete**, **CAMUS 4CH/2CH (200 pairs / 100 pats) x 16 runs verified**, **ONLY retained checkpoint**: `t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar` (27.24 MB, verified loadable; isolated single-GPU A100 latency = `49.288 ms/pair`).

---

## Stage A-rem — Table 2 Weakly-Supervised Remainder (4/4 DONE)

| exp_id | Method | Params (M) | Lat (ms) | Dice ↑ | ED→ES ↑ | HD95 (mm) ↓ | Fold%_H ↓ | ESProp ↑ | EF MAE ↓ | C4CH (LV+Myo/LA) ↑ | C2CH (LV+Myo/LA) ↑ | Stress σ=0.30 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `t2_w04_transmorph_bspl` | TransMorph-BSpl-2D | 7.754 | 14.422 | 0.8849 | 0.8454 | 4.52 | 0.0031% | 0.8469 | 10.34% | 0.864/0.8554 | 0.8545/0.8474 | 0.8725 |
| `t2_w05_transmorph_small` | TransMorph-Small (sigma=2.5) | 7.7767 | 15.431 | 0.8696 | 0.8249 | 5.31 | 0.0314% | 0.8427 | 14.532% | 0.8439/0.8268 | 0.8374/0.822 | 0.8527 |
| `t2_w06_transmorph_diff` | TransMorphDiff-Small | 7.7605 | 18.385 | 0.8718 | 0.8294 | 5.19 | 0.0005% | 0.8339 | 13.964% | 0.8504/0.8318 | 0.8407/0.8249 | 0.8508 |
| `t2_w07_proposed_v3_weak` | SpeckleCycleDiff (Ours) | 7.0341 | 49.288 | 0.8946 | 0.8703 | 3.99 | 0.0119% | 0.87 | 6.548% | 0.8858/0.8706 | 0.8747/0.862 | 0.8908 |

## Stage B — Table 3 Same-HW A100 Reference + 11 Ablations (12/12 DONE)

| exp_id | Dice ↑ | ED→ES ↑ | HD95 (mm) ↓ | Fold%_H ↓ | ICE_H (px) ↓ | ESProp ↑ | EF MAE ↓ | C4CH ↑ | C2CH ↑ | Stress σ=0.30 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t3_a00_full_ref` | 0.8804 | 0.8511 | 4.52 | 0.0131% | 0.745 | 0.8492 | 7.337% | 0.8726 | 0.8624 | 0.8762 |
| `t3_a01_no_corr` | 0.8792 | 0.8507 | 4.56 | 0.0133% | 0.720 | 0.849 | 7.62% | 0.8712 | 0.8648 | 0.8744 |
| `t3_a02_single_scale` | 0.8458 | 0.8025 | 5.68 | 0.0007% | 0.193 | 0.8069 | 14.447% | 0.8304 | 0.8348 | 0.8397 |
| `t3_a03_no_svf` | 0.8828 | 0.8544 | 4.37 | 0.1841% | 0.736 | 0.8523 | 7.931% | 0.8736 | 0.8639 | 0.8793 |
| `t3_a04_no_gate_raw` | 0.8806 | 0.8502 | 4.48 | 0.0108% | 0.721 | 0.8544 | 7.617% | 0.8712 | 0.8623 | 0.8769 |
| `t3_a05_fixed_sigma25` | 0.8883 | 0.8596 | 4.35 | 0.0000% | 0.617 | 0.8634 | 7.813% | 0.8796 | 0.8683 | 0.8845 |
| `t3_a06_const_gate05` | 0.8818 | 0.8525 | 4.46 | 0.0069% | 0.717 | 0.8539 | 6.741% | 0.8736 | 0.8653 | 0.8775 |
| `t3_a07_no_despeckle_ssim` | 0.8895 | 0.8621 | 4.21 | 0.0530% | 0.814 | 0.8591 | 7.05% | 0.8796 | 0.8687 | 0.8834 |
| `t3_a08_no_mind` | 0.8837 | 0.8555 | 4.47 | 0.0356% | 0.831 | 0.8574 | 6.597% | 0.8758 | 0.8664 | 0.8789 |
| `t3_a09_no_trans` | 0.8637 | 0.8210 | 5.27 | 0.0283% | 0.788 | 0.8528 | 12.716% | 0.8503 | 0.8432 | 0.8566 |
| `t3_a10_trans_nodetach` | 0.8712 | 0.8363 | 4.78 | 0.0030% | 0.508 | 0.8445 | 10.115% | 0.8615 | 0.8535 | 0.867 |
| `t3_a11_no_balance` | 0.8790 | 0.8475 | 4.56 | 0.0123% | 0.759 | 0.8535 | 8.413% | 0.8697 | 0.8604 | 0.8751 |

## Stage C — Table 4 Stratified 5-Fold CV Across All 98 Unseen Patients (35/35 DONE)

# Quantitative Registration Comparison (Reference: `SpeckleCycleDiff v3 (Ours)`)

| Method | N_pat | Dice ↑ | LV ↑ | Myo ↑ | ED→ES ↑ | ES→ED ↑ | HD95 (mm) ↓ | ASSD (mm) ↓ | SSIM ↑ | LNCC ↑ | Fold%_H ↓ | logJacStd ↓ | ICE_H (px) ↓ | p_Holm (Dice, Pat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Identity | 98 | 0.7603±0.1031 | 0.8284 | 0.6923 | 0.6896 | 0.6896 | 7.81 | 3.64 | 0.6343 | 0.1785 | 0.000% | 0.000 | 0.000 | 5.00e-17 (***) |
| DIS Optical Flow | 98 | 0.8829±0.0644 | 0.9183 | 0.8475 | 0.8277 | 0.8614 | 5.04 | 1.70 | 0.7278 | 0.2323 | 1.289% | 1.262 | 2.669 | 7.97e-01 (ns) |
| SITK DiffDemons | 98 | 0.8658±0.0641 | 0.9048 | 0.8267 | 0.8178 | 0.8374 | 5.90 | 1.95 | 0.7827 | 0.2783 | 0.000% | 0.567 | 3.538 | 6.47e-11 (***) |
| VoxelMorph-Diff-2D | 98 | 0.8308±0.0848 | 0.8751 | 0.7864 | 0.7710 | 0.7732 | 6.55 | 2.56 | 0.6656 | 0.1931 | 0.000% | 0.110 | 0.125 | 9.16e-17 (***) |
| TransMorphDiff-Small | 98 | 0.7889±0.1007 | 0.8484 | 0.7295 | 0.7187 | 0.7201 | 7.29 | 3.09 | 0.7611 | 0.2642 | 0.005% | 0.358 | 0.477 | 5.00e-17 (***) |
| LapIRN-2D | 98 | 0.8670±0.0657 | 0.9060 | 0.8281 | 0.8188 | 0.8279 | 5.50 | 1.92 | 0.7554 | 0.2590 | 0.028% | 0.335 | 0.524 | 1.24e-11 (***) |
| SpeckleCycleDiff v3 (Ours) | 98 | 0.8851±0.0366 | 0.9234 | 0.8468 | 0.8578 | 0.8668 | 4.38 | 1.57 | 0.7876 | 0.2945 | 0.013% | 0.503 | 0.718 | ref |

### Stage C Full-Cohort Clinical Tracking & EF Summary (All 98 Unique Patients)

| Method | N_pat | ES Prop Dice ↑ | Cycle Mean Dice ↑ | Closure Drift (mm) ↓ | EF MAE (%) ↓ | EF Pearson r ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Identity | 98 | 0.6896 | 0.8216 | 0.000 | 46.67 | N/A |
| DIS Optical Flow | 98 | 0.8843 | 0.9090 | 3.672 | 19.64 | 0.4539 |
| SITK DiffDemons | 98 | 0.8713 | 0.8869 | 5.844 | 13.13 | 0.5499 |
| VoxelMorph-Diff-2D | 98 | 0.8239 | 0.8760 | 3.271 | 31.72 | 0.5270 |
| TransMorphDiff-Small | 98 | 0.8242 | 0.8732 | 3.305 | 40.28 | 0.3686 |
| LapIRN-2D | 98 | 0.8635 | 0.8897 | 4.242 | 18.84 | 0.6036 |
| SpeckleCycleDiff v3 (Ours) | 98 | 0.8600 | 0.8831 | 4.543 | 7.73 | 0.8076 |

---

## Local Merge Instructions (Windows PowerShell / Local Agent)

1. Download `colab_all_remaining_results.zip` from Google Drive `MyDrive/Colab-Notebooks/TransMorph4Heart/tm4heart_results/`.
2. Extract directly into `F:\Project\TransMorph\TransMorph4Heart\RaFD\TransMorph2D\paper_benchmark\results_registry\`:
```powershell
Expand-Archive -Path colab_all_remaining_results.zip -DestinationPath F:\Project\TransMorph\TransMorph4Heart\RaFD\TransMorph2D\paper_benchmark\results_registry -Force
```
3. Upsert `master_results_colab.csv` rows into local `master_results.csv` (matching identical `MASTER_CSV_FIELDS` schema).
4. `t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar` (27.24 MB) and `table4_5fold_stats/{table_comparison.md,table_comparison.tex,stats_summary.json}` are included directly inside the zip.

## Archive Checksums (SHA-256)
- `colab_all_remaining_results.zip` (453.70 MB, 1001 files, all 51 runs + stats + `t2_w07` ckpt): `278365393bedd041e2f70355c00b4d33c26c74b372d6542a4d8b69385f5ba530`
- `colab_stageC_results.zip` (189.92 MB, 530 files, all 35 Stage C runs + stats): `bd0cb489e0f4b11bc0c68d680e934cbb8e1840ee9c4b1b361aba0f6f8673f927`
