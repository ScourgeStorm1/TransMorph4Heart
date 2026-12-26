# Master Experimental Protocol & Interface Contract
**Study**: Physics-Informed Speckle-Gated Diffeomorphic Registration with Unsupervised Phase-Transitive Cycle Consistency for 2D Echocardiography (`SpeckleCycleDiff`)  
**Target Standard**: CCF-A / IEEE TMI / MedIA scientific rigor (compatible with 0-fee Hybrid Journal subscription tracks: *Pattern Recognition Letters*, *Image and Vision Computing*, *Artificial Intelligence in Medicine*, *Computer Vision and Image Understanding*, *Medical Image Analysis* non-OA).  
**Owner**: `@architect` | **Version**: 1.0 (Locked)

---

## 1. Environment, Reproducibility & Hard Storage Guard

- **Repository Root**: `F:\Project\TransMorph\TransMorph4Heart`
- **2D Package Root**: `F:\Project\TransMorph\TransMorph4Heart\RaFD\TransMorph2D`
- **Python Interpreter**: `F:\conda_envs\312base\python.exe` (PyTorch 2.9.0+cu126, SimpleITK 2.6.0, SciPy 1.16.3, Pandas 2.3.3, Matplotlib 3.10.7, scikit-learn 1.7.2)
- **Hardware**: NVIDIA GeForce RTX 3080 Laptop GPU (16 GB VRAM); sequential single-GPU training exclusively owned by `@exp-runner`.
- **Precision Policy**: BF16 autocast (`torch.bfloat16`, NO FP16 GradScaler) for Swin/Conv backbones; **mandatory FP32** (`torch.amp.autocast(enabled=False)`) for all coordinate grids, `grid_sample` / STN warpers, SVF scaling-and-squaring ($T=7$), flow composition, Jacobian determinants, and loss reductions.
- **Coordinate Sign Convention (IMMUTABLE)**:
  - Pixel displacement tensor `disp_px` has shape `[B, 2, H, W]` where `disp_px[:, 0] = dH` (vertical row offset in pixels) and `disp_px[:, 1] = dW` (horizontal column offset in pixels).
  - Backward warping convention (matching `tm2d/coords.py::warp_with_pixel_flow`):
    $$I_{\text{warped}}(h, w) = I_{\text{moving}}\big(h + dH(h, w),\; w + dW(h, w)\big)$$
  - Every baseline (`tm2d/baselines/`) and proposed model (`tm2d/proposed/`) MUST verify this exact convention on a synthetic shifted shape (`Dice > 0.99`).
- **Disk Guard & Evaluate-Then-Prune Policy (MANDATORY)**:
  - `C:\` has only **~10.15 GB free** -> **ZERO writes to `C:\`**. Every script/shell session MUST set:
    ```powershell
    $env:PIP_CACHE_DIR="F:\pip_cache"
    $env:TEMP="F:\tmp"
    $env:TMP="F:\tmp"
    $env:TORCH_HOME="F:\torch_cache"
    $env:MPLCONFIGDIR="F:\tmp\mpl"
    ```
  - All temporary checkpoints MUST reside under `paper_benchmark/_tmp_ckpt/<exp_id>/` (git-ignored).
  - **Evaluate-Then-Prune**: Immediately after a run finishes test evaluation AND passes integrity validation (`summary.json`, `case_metrics.csv`, `summary_by_pair_type.csv`, `summary_by_quality.csv`, exact row count, zero unexpected NaNs, and optional `clinical_metrics.json` exported BEFORE pruning if clinical evaluation is scheduled for that model), **DELETE all `.pth.tar` files** for baselines, ablations, and CV folds 1–4. Retain checkpoints ONLY for the final winning proposed model on the canonical split (Pure Unsupervised + Weakly-Supervised) and CV Fold 0.
  - Log `C:\` and `F:\` free GB after every run.

---

## 2. Dataset Audit, Exact Geometry & Split Specifications

### 2.1 Raw TED Dataset Audit (Verified across all 98 patients)
- **Root**: `F:\Project\TransMorph\data\TED\database` (5.68 GB raw `.mhd`/`.raw`)
- **Cohort**: 98 patients (`patient001`–`patient098`), apical 4-chamber (4CH) full cardiac cycle sequences, 0 anomalies.
- **Temporal Structure**: $T \in [24, 78]$ frames (median 47); 0-indexed `ED = 0` for all 98/98 patients; `ES` at frame $10$–$34$ (median 19); diastolic tail $T - 1 - \text{ES} \in [8, 50]$ (median 25).
- **Annotations**: Dense frame-by-frame 3-class masks `{0: Background, 1: LV Endocardium/Cavity, 2: LV Myocardium}`.
- **Clinical Metadata (`*_4CH_info.cfg`)**:
  - `ImageQuality`: **Good = 63**, **Medium = 23**, **Poor = 12** (Total = 98).
  - Reference `EF`: range $[13.0, 75.0]\%$, mean $43.4\%$, present for all 98/98 patients.
- **Physical Spacing & Preprocessing Geometry (EXACT — addresses Audit Finding A)**:
  - Native spacing for all 98 patients: $dW_{\text{raw}} = 0.308\text{ mm}$, $dH_{\text{raw}} = 0.154\text{ mm}$ (2:1 anisotropic sector; 31 distinct native matrix shapes).
  - Preprocessing matches `prepare_TED.py` bit-for-bit:
    1. Per-frame intensity min-max normalization to $[0, 1]$.
    2. First resample anisotropic frame to isotropic physical geometry at $s_{\text{iso}} = \max(dH_{\text{raw}}, dW_{\text{raw}}) = 0.308\text{ mm}$ (downsampling finer axis without upsampling).
    3. Resize directly (without padding) to `256 × 256` (bilinear for intensity, nearest-neighbor for `{0, 1, 2}` labels) while tracking **exact post-resize per-axis physical spacing** $(dH_{\text{mm}}, dW_{\text{mm}})$ per patient ($dH_{\text{mm}} \in [0.429, 0.780]\text{ mm}$, $dW_{\text{mm}} \in [0.460, 1.046]\text{ mm}$).
  - **CRITICAL GEOMETRY RULE**: Because step 3 resizes directly to `256 × 256` without padding, post-resize pixels are **slightly anisotropic** ($|dH_{\text{mm}} - dW_{\text{mm}}| \in [0.001, 0.341]\text{ mm}$). Therefore:
    - Do **NOT** describe the `256 × 256` grid as isotropic in the manuscript; describe it accurately as *"isotropic physical pre-resampling followed by resizing to $256 \times 256$ with exact patient-specific per-axis spacing $(dH_{\text{mm}}, dW_{\text{mm}})$ preserved for all physical-unit metrics."*
    - ALL physical calculations (`tm2d/metrics.py` HD95/ASSD, `clinical_eval.py` area $A = N_{\text{px}} \cdot dH \cdot dW$, long-axis length $L$ in $(r \cdot dH, c \cdot dW)$ coordinates, and displacement/closure drift $\sqrt{(u_H \cdot dH)^2 + (u_W \cdot dW)^2}$) **MUST** use per-axis $(dH_{\text{mm}}, dW_{\text{mm}})$, NEVER a scalar average spacing.

### 2.2 Split 1: Canonical Split (Main Benchmarks & Controlled Ablations — Tables 1, 2, 3, 5, 6)
- **Location**: `F:\Project\TransMorph\data\TED\TED_2D_phases\` (READ-ONLY, NEVER overwrite!).
- **Partition (`seed=42`, patient-disjoint)**:
  - **Train**: 68 patients, 2,769 pairs (`ed_to_es`: 68, `es_to_ed`: 68, `ed_to_mid`: 68, `mid_to_es`: 68, `stride_4`: 1,443, `stride_8`: 653, `stride_12`: 401).
  - **Val**: 14 patients, 56 canonical phase pairs (Good=10, Medium=4, Poor=0).
  - **Test**: 16 patients, 64 canonical phase pairs (`ed_to_es`: 16, `es_to_ed`: 16, `ed_to_mid`: 16, `mid_to_es`: 16; Good=10, Medium=3, Poor=3).
- **Companion Canonical Triplets & Cycles** (created by `data_prep_5fold.py` under `TED_2D_5fold/canonical/`):
  - `train_triplets.jsonl`: strictly from the EXACT same 68 canonical Train patients (zero leakage into Val/Test!).
  - `val_cycles.jsonl` (14 patients) & `test_cycles.jsonl` (16 patients): full ordered cardiac sequences for clinical tracking & EF evaluation.

### 2.3 Split 2: Stratified 5-Fold Patient-Level Cross-Validation (Table 4 & Full-Cohort Clinical/Robustness)
- **Location**: `F:\Project\TransMorph\data\TED\TED_2D_5fold\` (compact shared pool, total disk footprint `< 450 MB`, strictly `< 1.5 GB`).
- **Stratification (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `ImageQuality`)**:
  - Every fold $k \in \{0, 1, 2, 3, 4\}$ assigns 19–20 held-out **Test** patients with balanced `{Good, Medium, Poor}` representation (2–3 Poor, 4–5 Medium, 12–13 Good per fold).
  - From the remaining 78–79 non-test patients in fold $k$, a stratified 15% subset (~12 patients, guaranteed $\ge 1$ Poor patient in every fold's Val — eliminating the canonical Val `Poor=0` limitation!) is carved out as **Val**, leaving ~66–67 **Train** patients.
  - **Hard Invariants (programmatically verified by `data_prep_5fold.py` & audited by `@verifier`)**:
    1. $\text{Train}_k \cap \text{Val}_k = \emptyset$, $\text{Train}_k \cap \text{Test}_k = \emptyset$, $\text{Val}_k \cap \text{Test}_k = \emptyset$ for all $k$.
    2. $\bigsqcup_{k=0}^{4} \text{Test}_k = \text{All 98 unique patients}$ (392 total unseen test phase pairs across 5 folds, 4 per patient).
    3. Every triplet in `fold_k/train_triplets.jsonl` belongs exclusively to $\text{Train}_k$ patients and has strictly identical `patient_id` for frames `(A, B, C)`.

### 2.4 External Dataset Availability Audit (CAMUS — Security & Compliance Compliant)
- **Direct CREATIS Girder API (`humanheart-project.creatis.insa-lyon.fr/database/api/v1`)**: Timed out on TLS handshake from this environment (network/routing timeout, not auth-gated).
- **Official Community Mirror (`huggingface.co/datasets/zeahub/camus`, License: CC BY-NC-SA 4.0)**: Verified via unauthenticated read-only metadata GET (`HTTP 200`, `private=false`, `gated=false`, zero login/CAPTCHA required!). Contains 500 CAMUS patients (`train`: 1–400, `val`: 401–450, `test`: 451–500) with BOTH **apical 2CH** (completely unseen anatomical view!) and **apical 4CH** sequences + multi-label segmentations (`["unannotated", "LV_endo", "LV_myo", "LA"]`, mappable to `{0=BG, 1=LV_endo, 2=LV_myo}`) + physical Cartesian pixel coordinates in meters.
- **Compliance & Overlap Caution**: Because TED (98 patients) is a temporal annotation extension derived from a subset of CAMUS 4CH exams, **any cross-cohort 4CH evaluation on CAMUS MUST verify zero patient/image overlap against all 98 TED patients** (via normalized cross-correlation / structural hash deduplication), whereas **CAMUS 2CH (`patient0451..0500`, 50 patients, 100 ED↔ES pairs)** is inherently a 100% unseen anatomical view!
- **Status (VERIFIED & PACKED)**: Built via `paper_benchmark/data_prep_camus.py` into `F:\Project\TransMorph\data\CAMUS_test\` (**33.14 MB total**, temp download dir deleted, `C:\` untouched). Calibrated eroded-interior overlap audit (`camus_audit.json`) confirmed **0/100 patient overlap** across CAMUS `val` (`401–450`) + `test` (`451–500`) against all 98 TED patients (`max interior_grad_ncc = 0.4833`, `max interior_sector_ncc = 0.7304` vs. empirically verified CAMUS-train↔TED duplicate controls `0.9996–0.9998` / `0.9999`!). Exports `camus_2ch_ed_es.jsonl` (100p, 200 pairs, unseen 2CH view), `camus_4ch_disjoint_ed_es.jsonl` (100p, 200 pairs, unseen 4CH cohort), official 50-patient `test` subsets (`camus_test50_*`), and 4-class `{0,1,2,3}` masks (`moving_seg_4c`/`fixed_seg_4c`) preserving unseen Left Atrium (`label=3`) for zero-shot anatomical transfer via `clinical_eval.py --mode camus_4c`.

---

## 3. Strict Unsupervised Purity & Fair Comparison Rules (CCF-A Anti-Rejection Rules)

> **CRITICAL CONTRACT FOR `@exp-runner`, `@baselines`, `@method-dev`, AND `@verifier`**:
> These rules prevent the #1–#4 reasons medical image registration papers are desk-rejected at TMI/MedIA/CVPR/MICCAI.

1. **ZERO Ground-Truth Mask Leakage in Pure Unsupervised Track (Track A, `lambda_dice = 0.0`)**:
   - In `tm2d/losses.py`, `train_sim_roi="heart_dilate_sector"` reads `target_seg > 0`!
   - Therefore, for **ALL Pure Unsupervised runs (Track A, Table 1, Table 3 Unsup, Table 4 Unsup)**, `--train_sim_roi` **MUST BE `"sector"`** (pure image-based ultrasound fan-beam mask `|I| > 1e-6`, **ZERO GT label usage**) or `"none"`. Any Track A run using `heart*` ROI is INVALID and will be rejected by `@verifier`!
   - **Deterministic Annotation-Free Checkpoint Selection (Track A)**: Because our central finding is the *Speckle Shortcut* (where raw SSIM anti-correlates with anatomical accuracy), do **NOT** select Track A test checkpoints via `val_dice` or `best_ssim`. Lock ONE uniform, 100% annotation-free rule across ALL Track A models in Tables 1, 3, and 4: **`last_epoch` under cosine LR annealing** (`"ckpt_selection": "last_epoch"` in `summary.json`). Validation Dice and SSIM are logged strictly as diagnostic learning curves, never for model selection in Track A.
2. **Matched Weakly-Supervised Budget (Track B, Table 2 & Table 4 Weak)**:
   - Every deep baseline (`VoxelMorph2D`, `VoxelMorphDiff2D`, `LapIRN2D`, `TransMorphBSpl2D`, `TransMorph-Small`, `TransMorphDiff-Small`) AND our proposed `SpeckleCycleDiff` MUST receive the **EXACT SAME** `lambda_dice = 0.5` (and identical `train_sim_roi = "sector"`, identical epochs, batch size, optimizer `AdamW`, cosine LR schedule, `EchoAugment2D`, `--balance_pair_types`, `seed = 42`).
   - Only architecture-inherent regularization scaling (e.g., KL/velocity smoothness weight for SVF/Diff models vs bending/grad smoothness for direct displacement models) may follow each model's published formulation and MUST be documented in `config.json`.
3. **Unified Evaluation Engine**:
   - EVERY model (Identity, Classical ITK/Flow, Deep Baselines, Proposed) MUST be evaluated through the exact same warping (`bilinear_onehot` for segmentation, FP32 `warp_with_pixel_flow` / `RegistrationAdapter.warp_seg`), exact same absent-class-safe Dice/HD95/ASSD in physical mm (`tm2d/metrics.py`), exact same Jacobian determinant & ICE computation, and exact same test manifest (`test_pairs.jsonl`).
4. **Statistical Independence**:
   - Primary paired Wilcoxon signed-rank tests MUST be aggregated at the **patient level** ($N=98$ independent patients in 5-fold CV; $N=16$ patients on canonical split) by averaging each patient's 4 phase pairs first, avoiding pseudo-replication across correlated intra-patient pairs. Secondary pair-level p-values ($N=392$ / $N=64$) are reported alongside in `clinical_eval.py` outputs. Multiple comparisons against Ours are adjusted via **Holm-Bonferroni** family-wise error correction.

---

## 4. Locked Interface Contracts (Inter-Agent Synchronization)

### 4.1 `TED_2D_5fold` Directory & File Schemas (`data_prep_5fold.py`)
Root: `F:\Project\TransMorph\data\TED\TED_2D_5fold\`
```text
TED_2D_5fold/
├── 5fold_summary.json              # Full patient split audit, leakage checks, quality counts, disk size
├── all_cycles.jsonl                # All 98 patient full cardiac cycles
├── sequences/                      # 98 compact full-cycle .npz files (~100 MB total)
│   └── patient001_4CH_seq.npz      # images: uint8 [T,256,256] (0..255), segs: uint8 [T,256,256] ({0,1,2}),
│                                   # spacing: float32 [2] (dH_mm, dW_mm), ed_idx, es_idx, mid_idx, ef, image_quality
├── pair_pool/                      # Shared deduplicated pairs across all 98 patients (~180 MB total)
│   └── patient001/
│       └── patient001_4CH_ed_to_es_000_to_014.npz
│                                   # 100% compatible with tm2d/data.py::CAMUSInferDataset!
│                                   # moving/fixed: float16 [256,256] in [0,1] (read as float32 by npzload!)
│                                   # moving_seg/fixed_seg: uint8 [256,256] ({0,1,2}), spacing: float32 [2]
├── canonical/                      # Mirrors exact TED_2D_phases 68/14/16 split (zero overlap)
│   ├── train_triplets.jsonl        # Triplets strictly from canonical 68 Train patients
│   ├── val_cycles.jsonl            # 14 canonical Val patient sequences
│   └── test_cycles.jsonl           # 16 canonical Test patient sequences
└── fold_0/ .. fold_4/              # Stratified 5-fold patient-level splits
    ├── train_pairs.jsonl           # Points to pair_pool/*.npz (66-67 patients, canonical + stride 4/8/12)
    ├── val_pairs.jsonl             # Points to pair_pool/*.npz (12 patients, 4 canonical pairs each = 48)
    ├── test_pairs.jsonl            # Points to pair_pool/*.npz (19-20 patients, 4 canonical pairs each = 76-80)
    ├── train_triplets.jsonl        # Monotonic same-patient triplets strictly from fold_k Train patients
    ├── val_cycles.jsonl            # Fold_k Val patient full-cycle manifest
    └── test_cycles.jsonl           # Fold_k Test patient full-cycle manifest
```

### 4.2 Exact `train_triplets.jsonl` Schema (For `@method-dev::tm2d/proposed/triplet_data.py`)
Each line in `train_triplets.jsonl` is a JSON object matching schema (a) synced in `#9`:
```json
{
  "patient_id": "patient001",
  "view": "4CH",
  "triplet_name": "patient001_4CH_ed_mid_es_000_007_014",
  "triplet_type": "ed_mid_es",
  "direction": "forward",
  "seq_npz_path": "F:\\Project\\TransMorph\\data\\TED\\TED_2D_5fold\\sequences\\patient001_4CH_seq.npz",
  "idx_a": 0,
  "idx_b": 7,
  "idx_c": 14,
  "lbl_a": "ED",
  "lbl_b": "MID",
  "lbl_c": "ES",
  "spacing": [0.512, 0.584],
  "image_quality": "Medium",
  "ef": 40.0
}
```
- **Sequence `.npz` Keys**: `images` (`uint8 [T, 256, 256]`, divide by `255.0` to get `[0.0, 1.0]` `float32`!), `segs` (`uint8 [T, 256, 256]`, `{0, 1, 2}`), `spacing` (`float32 [2]` `(dH_mm, dW_mm)`), `ed_idx` (`int32`), `es_idx` (`int32`), `mid_idx` (`int32`), `num_frames` (`int32`), `patient_id` (`str`), `view` (`str`), `image_quality` (`str`), `ef` (`float32`).
- **Triplet Types Generated per Training Patient**:
  1. `ed_mid_es`: `(ED, MID, ES)` — systolic contraction anchor (`direction="forward"`).
  2. `es_mid_ed`: `(ES, MID, ED)` — reverse contraction anchor (`direction="reverse"`).
  3. `ed_es_ed2`: `(ED, ES, T-1)` — full cardiac cycle end-to-end anchor (`direction="forward"`).
  4. `es_diast_ed2`: `(ES, (ES+T-1)//2, T-1)` — diastolic relaxation anchor (`direction="forward"`).
  5. `stride_4_4`: `(t, t+4, t+8)` stepping by 3 across $[0, T-9]$.
  6. `stride_6_6`: `(t, t+6, t+12)` stepping by 4 across $[0, T-13]$.
  7. `stride_8_8`: `(t, t+8, t+16)` stepping by 5 across $[0, T-17]$.
  8. `rev_stride_6_6`: `(t+12, t+6, t)` stepping by 6 across $[0, T-13]$ (`direction="reverse"`).

### 4.3 Exact `results_registry` Schema (For `@exp-runner`, `@baselines`, `@method-dev`, `@architect`)
Every experiment run writes an immutable directory:
`F:\Project\TransMorph\TransMorph4Heart\RaFD\TransMorph2D\paper_benchmark\results_registry\<exp_id>\`

Required files per `<exp_id>`:
1. `summary.json`: Exact output of `tm2d.engine.export_eval_report(...)`, enriched with top-level provenance keys:
   ```json
   {
     "exp_id": "t1_u11_proposed_unsup",
     "table_id": "Table1",
     "track": "unsup",
     "method_name": "SpeckleCycleDiff (Ours)",
     "method_family": "Proposed",
     "fold": "canonical",
     "seed": 42,
     "lambda_dice": 0.0,
     "train_sim_roi": "sector",
     "ckpt_selection": "last_epoch",
     "params_m": 12.45,
     "latency_ms_mean": 11.2,
     "latency_ms_std": 0.8,
     "train_time_sec": 285.0,
     "checkpoint_pruned": false,
     "overall": { ... },
     "by_pair_type": { ... },
     "by_quality": { ... }
   }
   ```
2. `case_metrics.csv`: Columns `pair_name, patient_id, pair_type, image_quality` + all 46 `EVAL_METRIC_KEYS` from `tm2d/engine.py`, sorted by `pair_name`.
3. `summary_metrics.csv`, `summary_by_pair_type.csv`, `summary_by_quality.csv`.
4. `clinical_metrics.json` & `clinical_cases.csv` (for models evaluated via `clinical_eval.py` on full cardiac cycles / EF).
5. `stress_test.json` (for models evaluated via `clinical_eval.py --mode stress` under multiplicative Rayleigh/Gamma speckle corruption).
6. `figures/` (up to 8 representative 3×4 diagnostic PNGs; plus optional `gate_maps/` for `SpeckleCycleDiff`).
7. Live master ledger: `paper_benchmark/results_registry/master_results.csv`.

### 4.4 Canonical Model Keys (Aligned across `@baselines`, `@method-dev`, `@exp-runner`)
| Canonical Key | Family | Module | Citation / Reference |
|---|---|---|---|
| `identity` | Unregistered | `tm2d/engine.py` | Zero-flow reference |
| `sitk_diff_demons` | Classical | `tm2d/baselines/classical.py` | Vercauteren et al., NeuroImage 2009 (SimpleITK DiffeomorphicDemons) |
| `sitk_sym_demons` / `sitk_bspline` | Classical | `tm2d/baselines/classical.py` | Thirion / Rueckert B-Spline FFD (SimpleITK Multi-Res) |
| `optflow_dis` / `optflow_farneback` | Classical | `tm2d/baselines/classical.py` | Kroeger ECCV 2016 / Farneback SCIA 2003 (if enabled) |
| `VoxelMorph2D` | Deep CNN | `tm2d/baselines/voxelmorph.py` | Balakrishnan et al., IEEE TMI 2019 |
| `VoxelMorphDiff2D` | Deep Diff-CNN | `tm2d/baselines/voxelmorph.py` | Dalca et al., MedIA 2019 |
| `LapIRN2D` | Deep Pyramid | `tm2d/baselines/lapirn.py` | Mok & Chung, MICCAI 2020 |
| `TransMorphBSpl2D` | Deep Trans-BSpl | `tm2d/baselines/transmorph_bspl.py` | Chen et al., MedIA 2022 |
| `TransMorph-Small` | Deep Transformer | `models/TransMorph.py` | Chen et al., MedIA 2022 |
| `TransMorphDiff-Small` | Deep Diff-Trans | `models/TransMorph_diff.py` | Chen et al., MedIA 2022 |
| `SpeckleCycleDiff` | **Proposed** | `tm2d/proposed/speckle_diff.py` | **Ours (Dual-Band Speckle-Gated SVF + MIND-SSIM-LNCC + Transitive Cycle)** |

---

## 5. Unified Evaluation Metrics Protocol

All models are evaluated identically on every test pair $(I_m, I_f)$ at $256 \times 256$ with exact per-axis spacing $(dH_{\text{mm}}, dW_{\text{mm}})$:

| Category | Metric Key (`case_metrics.csv`) | Unit / Direction | Definition |
|---|---|---|---|
| **Anatomical Overlap** | `dice_after`, `dice_c1_after`, `dice_c2_after` | $[0, 1]$ $\uparrow$ | Strict foreground Dice (Overall = mean of LV `c1` and Myo `c2`; absent classes skipped). |
| **Phase Breakdown** | `by_pair_type.{ed_to_es,es_to_ed,ed_to_mid,mid_to_es}.dice_after` | $[0, 1]$ $\uparrow$ | Isolates large systolic (`ed_to_es`) & diastolic (`es_to_ed`) deformations from half-cycle pairs. |
| **Boundary Error** | `hd95_mm_after`, `assd_mm_after` | mm $\downarrow$ | 95th-percentile Hausdorff & Average Symmetric Surface Distance using exact per-axis `(dH_mm, dW_mm)`. |
| **Image Similarity** | `ssim_after`, `lncc_after` | $[0, 1]$ $\uparrow$ | Structural Similarity (win=11) & Local Normalized Cross-Correlation (win=9). |
| **Topology Safety** | `fold_ratio`, `fold_ratio_heart` | % $\downarrow$ (reported $\times 100$) | Fraction of pixels with discrete $\det J_\phi \le 0$ globally and inside the cardiac ROI (`fixed_gt > 0`). |
| **Deformation Regularity** | `log_jac_std` | $\downarrow$ | Standard deviation of $\log(\max(\det J_\phi, 10^{-6}))$. |
| **Inverse Consistency** | `ice_px`, `ice_heart_px` | px $\downarrow$ | Bidirectional $\|u_{A\to B}(x) + u_{B\to A}(x + u_{A\to B}(x))\|_2$ globally and inside heart ROI. |
| **Efficiency** | `params_m`, `latency_ms_mean` | M / ms $\downarrow$ | Trainable parameter count (millions) & single-pair inference latency (batch=1, CUDA-synced after 10-pass warmup). |
| **Clinical Downstream** | `es_prop_dice`, `cycle_mean_dice`, `closure_drift_mm`, `ef_mae_mask`, `ef_mae_cfg`, `ef_pearson_r`, `fac_mae` | mixed | Computed by `clinical_eval.py` (see Section 7). |

---

## 6. Fill-in-the-Blanks Experiment Matrix (6 Publication Tables)

> **Training Hyperparameter Budget (Standardized across all deep models)**:
> `epochs = 25` (or `20` if Stage 0 timing confirms convergence plateau by ep 20 — locked once Stage 0 finishes!), `batch_size = 16`, `optimizer = AdamW`, `weight_decay = 1e-5`, `lr = 2e-4` (or `3e-4` for CNN baselines if validated on Val), `lr_schedule = cosine`, `grad_clip = 1.0`, `amp = True (BF16)`, `seed = 42`, `EchoAugment2D = True`, `balance_pair_types = True`.

### Table 1: Main Comparison — Pure Unsupervised Track (`lambda_dice = 0.0`, `train_sim_roi = sector`, Canonical Test: 16 Patients / 64 Pairs)

| Exp ID | Method | Family | Params (M) | Lat (ms) | Dice $\uparrow$ | LV $\uparrow$ | Myo $\uparrow$ | ED→ES $\uparrow$ | ES→ED $\uparrow$ | HD95 (mm) $\downarrow$ | ASSD (mm) $\downarrow$ | SSIM $\uparrow$ | LNCC $\uparrow$ | Fold% $\downarrow$ | Fold%_H $\downarrow$ | logJacStd $\downarrow$ | ICE_H (px) $\downarrow$ | Prune Ckpt? |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `t1_u00_identity` | Identity (Unreg.) | Ref | 0.00 | 0.0 | 0.7408 | 0.8086 | 0.6729 | 0.6622 | 0.6622 | 7.69 | 3.82 | 0.6285 | 0.1797 | 0.000 | 0.000 | 0.000 | 0.000 | N/A |
| `t1_u01_sitk_diff_demons` | SITK DiffDemons | Classical | 0.00 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | N/A |
| `t1_u02_sitk_bspline` | SITK B-Spline / SymDemons | Classical | 0.00 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | N/A |
| `t1_u03_optflow_dis` | DIS / Farneback Flow | Classical | 0.00 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | N/A |
| `t1_u04_vm2d_unsup` | VoxelMorph-2D | Deep CNN | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t1_u05_vmdiff2d_unsup` | VoxelMorph-Diff-2D | Diff CNN | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t1_u06_lapirn2d_unsup` | LapIRN-2D | Pyramid | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t1_u07_tmbspl2d_unsup` | TransMorph-BSpl-2D | Trans-BSpl | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t1_u08_tm_small_unsup` | TransMorph-Small (SSIM+Grad) | Trans | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t1_u09_tm_smooth_unsup` | TransMorph-Small ($\sigma=2.5$+Bal) | Trans | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t1_u10_tmdiff_small_unsup` | TransMorphDiff-Small (Bal) | Diff-Trans | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t1_u11_proposed_unsup` | **SpeckleCycleDiff (Ours)** | **Proposed** | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | **KEEP** |

### Table 2: Main Comparison — Weakly-Supervised Track (Matched `lambda_dice = 0.5`, `train_sim_roi = sector`, Canonical Test: 16 Patients / 64 Pairs)

| Exp ID | Method | Params (M) | Lat (ms) | Dice $\uparrow$ | LV $\uparrow$ | Myo $\uparrow$ | ED→ES $\uparrow$ | ES→ED $\uparrow$ | HD95 (mm) $\downarrow$ | ASSD (mm) $\downarrow$ | SSIM $\uparrow$ | LNCC $\uparrow$ | Fold% $\downarrow$ | Fold%_H $\downarrow$ | logJacStd $\downarrow$ | ICE_H (px) $\downarrow$ | Prune Ckpt? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `t2_w01_vm2d_weak` | VoxelMorph-2D | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t2_w02_vmdiff2d_weak` | VoxelMorph-Diff-2D | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t2_w03_lapirn2d_weak` | LapIRN-2D | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t2_w04_tmbspl2d_weak` | TransMorph-BSpl-2D | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t2_w05_tm_smooth_weak` | TransMorph-Small ($\sigma=2.5$) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t2_w06_tmdiff_small_weak` | TransMorphDiff-Small | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t2_w07_proposed_weak` | **SpeckleCycleDiff (Ours)** | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | **KEEP** |

*(Note: Every model in Table 1 and Table 2 that is selected for Clinical Downstream Validation in Table 5 MUST run `clinical_eval.py` on `test_cycles.jsonl` BEFORE its `.pth.tar` checkpoint is pruned!)*

### Table 3: Controlled Single-Factor Ablation Study (`SpeckleCycleDiff v3`, Pure Unsupervised `lambda_dice = 0.0`, `train_sim_roi = sector`, Canonical Split, Uniform `epochs = 20`, `ep0020`)

| Exp ID | Ablation Axis | Toggled Factor vs. Full `SpeckleCycleDiff v3` | Dice $\uparrow$ | ED→ES $\uparrow$ | HD95 (mm) $\downarrow$ | Fold%_H $\downarrow$ | ICE_H (px) $\downarrow$ | C4CH / C2CH $\uparrow$ | Prune? |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `t3_a01_no_corr` | Correspondence | `--no_use_corr_volume` (feature concat vs L2 local correlation) | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t3_a02_single_scale` | Multi-Scale | `--no_use_multiscale_pyramid` (single-scale vs 4-level pyramid) | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t3_a03_no_svf` | Topology | `--no_use_diffeomorphic_svf` (direct disp vs Lie-group SVF) | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t3_a04_no_gate_raw` | Speckle Gate | `--no_use_dual_band_gate --fixed_smooth_sigma 0.0` | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t3_a05_fixed_sigma25` | Speckle Gate | `--no_use_dual_band_gate --fixed_smooth_sigma 2.5` (uniform smooth) | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t3_a06_const_gate05` | Speckle Gate | `--use_dual_band_gate --constant_gate_alpha 0.5` (non-adaptive gate) | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t3_a07_no_despeckle_ssim` | Sim Objective | `--despeckle_sim_sigma 0.0 --sim_loss ssim` (raw SSIM shortcut) | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t3_a08_no_mind` | Sim Objective | `--sim_loss ssim_lncc` (remove MIND-SSC) | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t3_a09_no_trans` | Temporal Cycle | `--lambda_trans 0.0` (remove phase-transitive triplets) | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t3_a10_trans_nodetach` | Temporal Cycle | `--lambda_trans 0.5 --no_detach_short` (remove short-stride teacher SG) | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `t3_a11_no_balance` | Sampling | Disable pair-type & triplet-type balanced sampling | TBD | TBD | TBD | TBD | TBD | TBD | YES |
| `s1_proposed_v3_unsup` | **Full Proposed** | **Full `SpeckleCycleDiff v3` (7.034M)** | **0.8796** | **0.8496** | **4.56** | **0.011%** | **0.727** | **0.872 / 0.863** | **KEEP** |

### Table 4: Stratified 5-Fold Patient-Level Cross-Validation (All 98 Unseen Patients / 392 Unseen Pairs) & Paired Wilcoxon Tests
Run `fold_0..fold_4` (naming convention: `t4_f{k}_{method}_{track}`) for the core comparison suite:
- **Pure Unsupervised Track**: `identity`, `sitk_diff_demons`, `VoxelMorphDiff2D`, `LapIRN2D`, `TransMorphBSpl2D`, `TransMorphDiff-Small`, **`SpeckleCycleDiff (Ours)`**.
- **Weakly-Supervised Track**: `VoxelMorphDiff2D`, `LapIRN2D`, `TransMorphDiff-Small`, **`SpeckleCycleDiff (Ours)`**.
- Report **Mean ± SD across all 98 unseen patients** (and across 5 folds), **95% Bootstrap CI**, **Holm-Bonferroni corrected two-sided paired Wilcoxon $p$-values** (patient-level $N=98$ primary, pair-level $N=392$ secondary), and **Cliff's $\delta$ effect size** vs Ours.
- Prune checkpoints for folds 1–4 immediately after verified evaluation (and after running `clinical_eval.py` on fold $k$'s `test_cycles.jsonl`!). Keep ONLY Fold 0 checkpoint of `SpeckleCycleDiff`.

### Table 5: Clinical Downstream Validation (Full-Cycle Tracking, Closure Drift & LV Ejection Fraction)
Evaluated via `paper_benchmark/clinical_eval.py` on full cardiac cycles (`test_cycles.jsonl`, 16 canonical patients + 98 5-fold patients for top methods):
1. **Sequential Full-Cycle Propagation ($t=0 \to 1 \to \dots \to T-1$, propagating ONLY ED $t=0$ mask)**:
   - `es_prop_dice` ($\uparrow$) & `es_prop_hd95_mm` ($\downarrow$): propagated ED mask evaluated at ES ($t_{\text{ES}}$) vs GT ES mask.
   - `cycle_mean_dice` ($\uparrow$): mean Dice across all $T$ frames ($0 \dots T-1$).
   - `closure_dice` ($\uparrow$) & `closure_hd95_mm` ($\downarrow$): propagated mask at end-of-cycle $T-1$ vs GT mask at $T-1$.
   - `closure_drift_mm` ($\downarrow$) & `closure_drift_ratio` ($\downarrow$): physical Euclidean return drift $\|\Phi_{0\to T-1}(x) - x\|_{\text{mm}}$ averaged over myocardium+LV pixels, normalized by peak systolic myocardial displacement `es_peak_disp_mm` (prevents trivial zero-flow collapse from gaming drift!).
   - `seq_vs_direct_es_mm` ($\downarrow$): physical path-consistency discrepancy $\|\Phi_{\text{seq}}(0\to\text{ES}) - \Phi_{\text{direct}}(0\to\text{ES})\|_{\text{mm}}$ inside the cardiac ROI (directly measuring multi-step composition coherence against direct ED→ES registration!).
2. **Single-Plane 4CH LV Ejection Fraction (ASE/EACVI Area-Length)**:
   - Exact physical LV cavity area: $A = N_{\text{LV}} \cdot dH_{\text{mm}} \cdot dW_{\text{mm}}$ ($\text{mm}^2$).
   - Exact physical long-axis length $L$ ($\text{mm}$): maximum extent along principal eigenvector of physical LV coordinates $(r \cdot dH_{\text{mm}}, c \cdot dW_{\text{mm}})$ (robust to apex-base tilt).
   - Volume $V = \frac{8 A^2}{3 \pi L}$ ($\text{mm}^3$), $\mathrm{EF} = \frac{V_{\text{ED}} - V_{\text{ES}}}{V_{\text{ED}}} \times 100\%$, and Fractional Area Change $\mathrm{FAC} = \frac{A_{\text{ED}} - A_{\text{ES}}}{A_{\text{ED}}} \times 100\%$.
   - Metrics vs **GT-Mask Area-Length EF** (pure registration fidelity) AND vs **Clinical Reference `EF` (`info.cfg`)**: MAE (%), RMSE (%), Pearson $r$ ($p$-value), ICC(2,1), Bland-Altman Bias and 95% LoA ($\text{bias} \pm 1.96\,\text{SD}$).
3. **Endocardial Radial / Perimeter Strain**:
   - Endocardial contour perimeter shortening strain $\varepsilon_{\text{peri}} = \frac{P_{\text{ES}} - P_{\text{ED}}}{P_{\text{ED}}} \times 100\%$ MAE (%) and FAC MAE (%).

### Table 6: Robustness, Speckle Stress Test & Cross-Domain Generalization
1. **Table 6A — ImageQuality Stratification** (Good / Medium / Poor across all 98 unseen 5-fold patients & canonical test): Dice, HD95 (mm), Fold%_H, and degradation gap $\Delta_{\text{Good}\to\text{Poor}}$.
2. **Table 6B — Synthetic Ultrasound Speckle & Acoustic Shadow Stress Test** (deterministic `seed=2026`, zero retraining, evaluated on canonical test pairs):
   - Multiplicative Gamma/Rayleigh speckle corruption: $I_{\text{corrupt}} = \text{clip}(I \cdot G, 0, 1)$, $G \sim \text{Gamma}(k=1/\sigma_s^2, \theta=\sigma_s^2)$ (mean 1, std $\sigma_s$) at $\sigma_s \in \{0.00, 0.15, 0.30, 0.45\}$, applied independently to moving & fixed frames inside the ultrasound sector!
   - Localized Acoustic Dropout Shadow + Gain Shift: 35% multiplicative sector wedge attenuation + random $\gamma \in [0.8, 1.25]$ brightness shift.
   - Compare degradation slope of `TransMorph-Small`, `TransMorphDiff-Small`, `LapIRN2D`, `VoxelMorphDiff2D`, and **`SpeckleCycleDiff (Ours)`** (demonstrating MIND-SSC + Dual-Band Speckle Gate resilience!).
3. **Table 6C — Zero-Shot External Generalization (CAMUS `zeahub/camus`, Optional if enabled)**:
   - Apical 2CH unseen view (50 test patients, 100 ED↔ES pairs) + de-duplicated Apical 4CH test set.

---

## 7. Publication Figure Plan (`plot_paper_figures.py`, 300 DPI Vector/PNG)

1. **Fig. 1 (Speckle Shortcut vs. Topology-Accuracy Pareto Frontier)**: Multi-panel scatter of Dice vs. $\log_{10}(\text{Fold\%}_{\text{Heart}} + 10^{-4})$ and SSIM vs. Dice (exposing the Speckle Shortcut where high SSIM anti-correlates with anatomical accuracy & topology!).
2. **Fig. 2 (Main Benchmark Comparison & Pair-Type Breakdown)**: Grouped bar + paired patient dot-strip plots across `ed_to_es`, `es_to_ed`, `ed_to_mid`, `mid_to_es` for Track A (Unsup) & Track B (Weak) with Holm-Bonferroni significance brackets (`*`, `**`, `***`).
3. **Fig. 3 (Qualitative Visual Comparison & Learned Speckle Gate Map $\alpha(x)$)**: Side-by-side Moving/Fixed/Warped + Endocardial/Epicardial Contours + Warped Grid + Jacobian Log-Det Map + `SpeckleCycleDiff` spatial gate $\alpha(x)$ showing low gate in noisy blood-pool/shadow and high gate along coherent myocardial borders.
4. **Fig. 4 (Clinical Downstream Validation)**: (a) Full-cycle frame-by-frame Dice trajectory ($0\% \to 100\%$ cardiac cycle) comparing cumulative drift across models; (b) EF correlation scatter ($r$, MAE) & (c) Bland-Altman plot (Bias ± 1.96 SD LoA).
5. **Fig. 5 (Robustness & Controlled Ablation)**: (a) ImageQuality Good/Medium/Poor grouped error bars; (b) Multiplicative Rayleigh/Gamma Speckle Stress Test degradation curves ($\sigma_s = 0 \to 0.45$); (c) Controlled ablation waterfall showing step-by-step Dice & Fold% gains.
6. **Fig. 6 (5-Fold CV Box/Violin + Patient-Level Paired Improvement Plot)**: Distribution across all $N=98$ unseen patients showing per-patient $\Delta\text{Dice}$ (`Ours - Strongest Baseline`).
