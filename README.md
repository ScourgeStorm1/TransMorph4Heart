# PhaseCycleDiff & TransSG: Phase-Transitive Stop-Gradient Distillation and Band-Limited Multi-Scale Diffeomorphic Registration for 2D Echocardiography

Official PyTorch implementation and reproducible benchmark suite for:

> **Phase-Transitive Stop-Gradient Distillation and Band-Limited Multi-Scale Diffeomorphic Registration for 2D Echocardiography**  
> Ruanhe Cheng  
> *Manuscript submitted to Pattern Recognition (Elsevier)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](requirements.txt)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)](requirements.txt)
[![Pretrained Weights v1.0.0](https://img.shields.io/badge/Weights-Release%20v1.0.0-purple.svg)](https://github.com/ScourgeStorm1/TransMorph4Heart/releases/tag/v1.0.0)

---

## Overview

Deformable cardiac motion estimation in 2D transthoracic echocardiography must simultaneously overcome severe acoustic speckle, large end-diastole to end-systole (ED-to-ES) ventricular contractions, strict anatomical topology preservation, and cross-vendor multi-center domain shift. This repository provides two complementary, fully unsupervised mechanisms validated across **101 controlled experiments** and **481 patients/videos** spanning two continents and three clinical cohorts (French TED, French CAMUS, and Chinese multi-center CardiacUDC):

1. **Stop-Gradient Phase-Transitive Triplet Distillation (`TransSG`)**: An architecture-agnostic unsupervised training paradigm that samples ordered cardiac-phase triplets `(A, B, C)` from unlabeled cine sequences and distills composed short-stride deformations `sg[phi_AB o phi_BC]` into the long-range student `phi_AC` via masked Smooth-L1 (`beta=1`) supervision with **zero extra teacher-weight copy** (`28.1 MB` FP32 saved vs. EMA teacher).
2. **Band-Limited Multi-Scale Correlation-SVF (`PhaseCycleDiff v3.1`)**: A 4-level Siamese Swin-FPN + L2 local correlation + FP32 scaling-and-squaring SVF (`T=7`) architecture regularized by a fixed `13x13` Gaussian low-pass filter (`sigma=2.5`, `-46.25 dB` response at Nyquist), achieving **0.000% 4-direction cardiac-foreground folding** on TED and **<=0.001%** (`0.000%` with Raw SSIM) on zero-shot cross-continent Chinese CardiacUDC.

---

## Key Benchmark Results

All numbers below are programmatically compiled from raw evaluation logs (`RaFD/TransMorph2D/paper_benchmark/paper_outputs_routeB/routeB_master_stats.json` and `master_results_100runs.csv`).

### 1. Model-Agnostic Plug-in `TransSG` Lift (Trained on 68 French TED Patients, Unsupervised)

| Architecture / Variant | TED Canonical Dice (N=16) | TED ED->ES Dice | TED HD95 (mm) | TED EF MAE (GT) | CAMUS 4CH / 2CH (N=100) | China CardiacUDC 4-Ch (N=283) | 4-Dir Fold_FG (TED / CUDC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LapIRN-2D (Pairwise Base) | 0.8555 | 0.8003 | 5.57 | 21.27% | 0.8281 / 0.8242 | 0.8166 | 0.054% / 0.184% |
| LapIRN-2D (Joint `reg=0.25, jac=5.0`) | 0.8509 | 0.7973 | 5.67 | 20.92% | 0.8233 / 0.8201 | 0.8128 | 1.165% / 0.883% |
| **LapIRN-2D + TransSG** | **0.8809** (`p=7.63e-4`) | **0.8471** | **4.40** | **11.55%** | **0.8608 / 0.8504** | **0.8191** | 0.145% / 0.292% |
| CorrMLP-2D (2D-SVF Adapt., Base) | 0.8733 | 0.8340 | 5.00 | 13.15% | 0.8594 / 0.8513 | 0.8453 | 0.023% / 0.182% |
| CorrMLP-2D (Joint `reg=0.25, jac=5.0`) | 0.8698 | 0.8301 | 5.07 | 12.87% | 0.8544 / 0.8476 | 0.8410 | 0.629% / 1.246% |
| **CorrMLP-2D (2D-SVF) + TransSG** | **0.8956** (`p=3.05e-4`) | **0.8703** | **4.18** | **6.63%** | **0.8879 / 0.8761** | **0.8572** (`p=1.02e-16`) | 0.047% / 0.224% |
| PhaseCycleDiff v3.1 (No-Trans) | 0.8730 | 0.8315 | 5.05 | 12.89% | 0.8570 / 0.8495 | 0.8347 | 0.002% / 0.001% |
| **PhaseCycleDiff v3.1 (Full, 3-seed)** | **0.8899 +/- 0.0007** | **0.8614 +/- 0.0014** | **4.28 +/- 0.03** | **7.51% +/- 0.49%** | **0.8808 / 0.8693** | **0.8565 +/- 0.0007** | **0.000% / <=0.001%** |
| **PhaseCycleDiff v3.1 (Raw-SSIM, 1-seed)** | **0.8973** (`p=1.53e-4`) | **0.8706** | **4.07** | **6.83%** | **0.8863 / 0.8751** | **0.8585** (`p=1.95e-6`) | **0.000% / 0.000%** |

### 2. Full-Cohort 5-Fold CV (`N=98` TED Patients) & Zero-Shot Multi-Center Transfer (`N=283` Chinese CardiacUDC)

- **TED 5-Fold Cross-Validation (`N=98`, 392 pairs, zero patient overlap)**: `PhaseCycleDiff v3.1` achieves **`0.8955 +/- 0.0370` Dice**, **`4.16 mm` HD95**, **`0.000%` cardiac-foreground folding**, **`7.34%` Direct EF MAE vs. GT masks** (`r=0.817`) and **`7.69%` MAE vs. clinical `info.cfg` EF** (`r=0.694`), remaining significant on strict unexposed subsets (`N=84`: `0.8951`, `p_Holm=2.78e-4`; `N=68`: `0.8961`, `p_Holm=5.33e-3`).
- **True Cross-Continent Multi-Center External Benchmark (Chinese CardiacUDC, `N=283` deduplicated videos across Philips/Hitachi hospitals, zero retraining from French GE Vivid E95 TED)**:
  - `PhaseCycleDiff v3.1` (3-seed): **`0.8565` 4-Chamber Dice** (`Unseen LA/RA/RV: 0.8575`), **`12.36% +/- 0.16%` LV FAC MAE** (`seed42: 12.54%`), **`<=0.001%` 4-dir cardiac-foreground folding**.
  - `PhaseCycleDiff v3.1 (Raw-SSIM)`: **`0.8585` 4-Chamber Dice**, **`0.000%` 4-dir folding**.
  - Supervised direct segmentation reference (`UNetSeg2D`, trained on identical 68 French TED patients): collapses to **`0.1032` LV Dice**, **`48.62%` LV FAC MAE** (`283/283` valid videos), and **`N/A`** on unseen LA/RA/RV chambers.

---

## Repository Structure

```text
TransMorph4Heart/
├── LICENSE                                  # MIT License (Junyu Chen 2021; Ruanhe Cheng 2026)
├── README.md                                # Project overview & reproduction guide
├── requirements.txt                         # Minimal reproducible dependencies
├── prepare_TED.py                           # TED (.mhd/.raw) isotropic resampling & canonical split prep
└── RaFD/TransMorph2D/
    ├── README.md                            # 2D registration package documentation
    ├── tm2d/                                # Core modular 2D registration package
    │   ├── proposed/                        # PhaseCycleDiff v3/v3.1, Siamese Swin-FPN, L2 Corr, SVF, TransSG
    │   ├── baselines/                       # VoxelMorph-2D, LapIRN-2D, CorrMLP-2D (2D-SVF), TransMorph-2D, Classical ITK/Flow
    │   ├── coords.py                        # FP32 grids, spatial warper, velocity/displacement transforms
    │   ├── losses.py                        # MIND-SSC, LNCC, SSIM, 1/s^3 Bending, Jacobian hinge, Pairwise IC, TransSG
    │   ├── metrics.py                       # Multiclass Dice/HD95/ASSD, 1-dir & 4-dir discrete Jacobian (Liu IJCV'24), ICE
    │   ├── data.py                          # Pair, triplet, and full-cycle datasets with ultrasound augmentation
    │   └── engine.py                        # Unified training & evaluation engine
    ├── paper_benchmark/                     # Complete Route B benchmark, statistics, and plotting scripts
    │   ├── MASTER_PROTOCOL.md               # Experimental design & evaluation contract
    │   ├── data_prep_5fold.py               # Stratified 5-fold CV, triplet, and full-cycle manifest builder
    │   ├── data_prep_camus.py               # Same-center disjoint-patient CAMUS 4CH/2CH builder
    │   ├── data_prep_cardiacudc.py          # Apache-2.0 MedOtter/CardiacUDC multi-center external builder
    │   ├── run_suite.py                     # Unified benchmark runner (classical, deep, weak, 5-fold)
    │   ├── run_unet_seg_baseline.py         # Direct segmentation reference (UNetSeg2D)
    │   ├── clinical_eval.py                 # Full-cycle EF/FAC/strain, CAMUS, CardiacUDC, 4-dir topo & analytic inverse
    │   ├── compile_routeB_tables.py         # Reproducible statistical compiler (Wilcoxon, Holm-Bonferroni, LaTeX/MD tables)
    │   ├── plot_routeB_figures.py           # 300-DPI vector PDF figure generator (Figs. 1-6)
    │   ├── fetch_official_bibtex.py         # Crossref / HAL / NeurIPS / OpenAlex official BibTeX verifier
    │   ├── profile_rtx3080_latency.py       # Isolated single-GPU latency & peak VRAM profiler
    │   └── paper_outputs_routeB/            # Compiled stats JSON, 100-run master CSV, 7 tables, 6 figures, audit ledgers
    ├── tests/                               # Unit & integration tests (model, SVF, losses, baselines)
    ├── train_TransMorph.py                  # Training CLI entrypoint
    └── infer_TransMorph.py                  # Evaluation & visualization CLI entrypoint
```

---

## Pretrained Checkpoints ([Release v1.0.0](https://github.com/ScourgeStorm1/TransMorph4Heart/releases/tag/v1.0.0))

Five core checkpoints trained on the canonical 68-patient French TED split (`seed=42`, pure model state dictionaries without optimizer bloat, `89.4 MB` total) are hosted on GitHub Releases with full [`SHA256SUMS.txt`](https://github.com/ScourgeStorm1/TransMorph4Heart/releases/download/v1.0.0/SHA256SUMS.txt):

| Checkpoint | Model & Supervision Track | TED Dice (N=16) | TED 4-Dir Fold_FG | China CardiacUDC 4-Ch (N=283) | Size | SHA256 (prefix) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| [`phasecyclediff_v31_unsup_seed42.pth.tar`](https://github.com/ScourgeStorm1/TransMorph4Heart/releases/download/v1.0.0/phasecyclediff_v31_unsup_seed42.pth.tar) | **PhaseCycleDiff v3.1** (Flagship, Track A Pure Unsupervised) | 0.8897 | 0.000% | 0.8558 (`<=0.001%` fold) | 27.2 MB | `befbf171ca0e760e` |
| [`phasecyclediff_v31_weak_seed42.pth.tar`](https://github.com/ScourgeStorm1/TransMorph4Heart/releases/download/v1.0.0/phasecyclediff_v31_weak_seed42.pth.tar) | **PhaseCycleDiff v3.1-W** (Track B Weakly-Supervised, `lambda_dice=0.5`) | 0.9023 | 0.000% | 0.8605 (`0.000%` fold) | 27.2 MB | `7ebc734bbbedbf27` |
| [`corrmlp2d_transsg_unsup_seed42.pth.tar`](https://github.com/ScourgeStorm1/TransMorph4Heart/releases/download/v1.0.0/corrmlp2d_transsg_unsup_seed42.pth.tar) | **CorrMLP-2D (2D-SVF) + TransSG** (Track A, `28.0 ms`) | 0.8956 | 0.047% | 0.8572 (`0.224%` fold) | 17.2 MB | `7a6a09974294d7f6` |
| [`lapirn2d_transsg_unsup_seed42.pth.tar`](https://github.com/ScourgeStorm1/TransMorph4Heart/releases/download/v1.0.0/lapirn2d_transsg_unsup_seed42.pth.tar) | **LapIRN-2D + TransSG** (Track A, `12.5 ms`) | 0.8809 | 0.145% | 0.8191 (`0.292%` fold) | 10.1 MB | `4e51c2b8c5891576` |
| [`unetseg2d_ted_supervised_seed42.pth.tar`](https://github.com/ScourgeStorm1/TransMorph4Heart/releases/download/v1.0.0/unetseg2d_ted_supervised_seed42.pth.tar) | **UNetSeg2D** (Direct Segmentation Reference, 1,658 TED frames) | ES 0.8473 | N/A | LV 0.1032 (domain shift ref) | 7.8 MB | `5bb1ed4f596a46a9` |

---

## Installation & Quick Verification

```bash
git clone https://github.com/ScourgeStorm1/TransMorph4Heart.git
cd TransMorph4Heart

# Create a Python 3.10-3.12 environment and install dependencies
pip install -r requirements.txt

# Run unit tests (architecture, SVF integration, losses, baselines)
cd RaFD/TransMorph2D
pytest -q tests/test_proposed_v3.py tests/test_baselines.py
```

---

## Dataset Preparation (No Raw Patient Data Redistributed)

All three datasets are publicly distributed by their original authors; this repository contains preprocessing scripts only:

1. **TED (Temporal Echocardiography Dataset, 98 4CH patients — CREATIS / Painchaud et al., IEEE TMI 2022)**:
   - Download directly from the official CREATIS repository and prepare canonical (`68/14/16`, seed 42) and stratified 5-fold (`N=98`) splits plus monotonic triplets:
   ```bash
   python prepare_TED.py \
     --ted_root /path/to/TED/database \
     --out_root /path/to/TED_2D_phases \
     --mode phases --target_size 256 256 --augment_train_strides 4 8 12 --seed 42

   python RaFD/TransMorph2D/paper_benchmark/data_prep_5fold.py \
     --ted_root /path/to/TED/database \
     --out_root /path/to/TED_2D_5fold
   ```
2. **CAMUS (Same-Center Disjoint-Patient 4CH & Unseen-View 2CH, `N=100` — CREATIS / Leclerc et al., IEEE TMI 2019)**:
   - Download from the official CAMUS portal and run `RaFD/TransMorph2D/paper_benchmark/data_prep_camus.py` (automatically audits and removes TED patient overlap).
3. **CardiacUDC (Multi-Center Chinese External Benchmark, `N=283` deduplicated videos — Yang et al., ICCV 2023; Apache-2.0 mirror `MedOtter/CardiacUDC`)**:
   ```bash
   python RaFD/TransMorph2D/paper_benchmark/data_prep_cardiacudc.py \
     --out_dir /path/to/CardiacUDC_ext
   ```
   *(Raw evaluation runs over all 284 published videos; `compile_routeB_tables.py` deterministically filters the upstream bitwise-identical duplicate `Site_R_126/patient-90-4`, documented in `paper_outputs_routeB/cardiacudc_n283_video_ids.json`, to produce the `N=283` / `566`-pair external benchmark.)*

---

## Reproducing Experiments, Tables & Figures

```bash
cd RaFD/TransMorph2D

# Train PhaseCycleDiff v3.1 (Pure Unsupervised + TransSG)
python paper_benchmark/run_suite.py --exp_id rb_v01_v31_seed42_ckpt

# Train CorrMLP-2D (2D-SVF Adaptation) + Plug-in TransSG
python paper_benchmark/run_suite.py --exp_id rb_b04_corrmlp_trans_sg

# Run clinical, CAMUS, CardiacUDC, and 4-dir topology / analytic inverse evaluations
python paper_benchmark/clinical_eval.py --mode self_test

# Recompile all 7 publication tables and 6 300-DPI vector PDF figures from registry outputs
python paper_benchmark/compile_routeB_tables.py
python paper_benchmark/plot_routeB_figures.py --dpi 300
```

---

## Citation

If you find this code or benchmark useful in your research, please cite our manuscript (BibTeX will be updated with DOI upon publication):

```bibtex
@article{cheng2026phasecyclediff,
  author  = {Cheng, Ruanhe},
  title   = {Phase-Transitive Stop-Gradient Distillation and Band-Limited Multi-Scale Diffeomorphic Registration for 2{D} Echocardiography},
  journal = {Pattern Recognition (Under Review)},
  year    = {2026},
  url     = {https://github.com/ScourgeStorm1/TransMorph4Heart}
}
```

### Upstream Attribution

The legacy TransMorph baseline backbones in this repository originate from the official [TransMorph](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration) implementation:

```bibtex
@article{chen2022transmorph,
  author  = {Chen, Junyu and Frey, Eric C. and He, Yufan and Segars, William P. and Li, Ye and Du, Yong},
  title   = {{TransMorph}: Transformer for Unsupervised Medical Image Registration},
  journal = {Medical Image Analysis},
  volume  = {82},
  pages   = {102615},
  year    = {2022},
  doi     = {10.1016/j.media.2022.102615}
}
```

## Contact

- **Ruanhe Cheng** — `chengruanhe@outlook.com` / `rchengai@connect.ust.hk`
