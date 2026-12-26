# Colab `agy` Agent Handoff — Full Offload (Stage A-rem + Stage B + Stage C)

> **Audience**: Fresh `agy` CLI agent (or human operator) running inside a **Google Colab GPU runtime** (A100 / H100 / L4 strongly recommended; T4 supported with automatic fallback).
> **Directive**: Local RTX 3080 has been freed. **Colab A100 now owns ALL remaining GPU experiments (51 total runs)**:
> - **Priority 1 — Stage A-rem (4 runs)**: Remaining Table 2 Weakly-Supervised models (`t2_w04..w07`)
> - **Priority 2 — Stage B (12 runs)**: Same-hardware A100 full reference (`t3_a00_full_ref`) + all 11 Table 3 Single-Factor Ablations (`t3_a01..a11`)
> - **Priority 3 — Stage C (35 runs)**: Complete Table 4 Stratified 5-Fold Cross-Validation across all 98 TED patients (`t4_f0..f4`)
>
> **No zip re-upload needed!** `tm4heart_colab_bundle.zip` (~499 MB) already contains ALL 98 TED patients (`pair_pool/`, `sequences/`, `all_cycles.jsonl`, `canonical/train_triplets.jsonl`, `canonical/test_cycles.jsonl`, `fold_0..4/`) AND `CAMUS_test/` (`4CH` + `2CH`). See [`MASTER_PROTOCOL.md`](./MASTER_PROTOCOL.md) for the full scientific contract.

---

## 1. Completed Locally vs. Colab Offload Scope (DO NOT RE-RUN Local Completions!)

### Already 100% DONE Locally (SKIP THESE ON COLAB!)
All results below are already verified and archived locally in `master_results.csv` — **do NOT waste Colab compute re-running them**:
- **Stage 0 (6 runs)**: `s0_u00_identity`, `s0_u01_tm_ssim_grad`, `s0_u02_tm_balanced`, `s0_u03_tm_smooth25_bal`, `s0_u04_tm_smooth25_bal_losses`, `s0_u05_tmdiff_bal_losses`
- **Table 1 Pure Unsupervised (all complete)**: `t1_u00_identity`, `t1_u01_sitk_diff_demons`, `t1_u02_sitk_sym_demons`, `t1_u03_sitk_bspline`, `t1_u04_optflow_dis`, `t1_u05_optflow_farneback`, `t1_u06_voxelmorph`, `t1_u07_voxelmorph_diff`, `t1_u08_lapirn`, `t1_u09_transmorph_bspl`, `t1_u10_tm_smooth_unsup`, `t1_u10_transmorph_raw`, `t1_u11_tmdiff_small_unsup`, `t1_u11_transmorph_diff`, `t1_u12_proposed_unsup`, `s1_proposed_v3_unsup`
- **Table 2 Weakly-Supervised (first 3 complete)**: `t2_w01_voxelmorph`, `t2_w02_voxelmorph_diff`, `t2_w03_lapirn`

### Assigned to Colab A100 (51 Remaining Runs)

| Priority | Stage | Count | `exp_id` Set | Split & Eval Scope | Checkpoint Retention |
|---|---|---:|---|---|---|
| **Priority 1** | **Stage A-rem** (Table 2 remainder) | **4** | `t2_w04_transmorph_bspl`, `t2_w05_transmorph_small`, `t2_w06_transmorph_diff`, `t2_w07_proposed_v3_weak` | Canonical 68/14/16 (`best_dice.pth.tar`); **TED + Clinical + Stress + CAMUS 4CH & 2CH** | Prune `w04..w06`; **KEEP `t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar` (~28 MB) on Drive!** |
| **Priority 2** | **Stage B** (Table 3 Same-HW Ref + Ablations) | **12** | `t3_a00_full_ref` (same-hardware A100 ref) + `t3_a01_no_corr` .. `t3_a11_no_balance` | Canonical 68/14/16 (`ep0020.pth.tar`); **TED + Clinical + Stress + CAMUS 4CH & 2CH** | **Prune EVERY `.pth.tar`** immediately after all 4 evals |
| **Priority 3** | **Stage C** (Table 4 5-Fold CV) | **35** | `t4_f{0..4}_{identity, optflow_dis, sitk_diff_demons, vmdiff_unsup, tmdiff_unsup, lapirn_unsup, proposed_v3_unsup}` | Stratified 5-Fold (`fold_0..4`, all 98 patients, `ep0020.pth.tar`); **TED + Clinical** | **Prune EVERY `.pth.tar`** immediately after TED + Clinical |

*(Execution order flexibility: Run **Priority 1 → Priority 2 → Priority 3**; OR if you already started Stage C, finish the active run and sweep through all 51 — EVERY runner skips any `exp_id` that already has verified `summary.json` + `DONE.ok` on Google Drive!)*

---

## 2. Exact Colab Setup Steps (Linux)

### Step 2.1 — Check GPU & Mount Google Drive
```bash
nvidia-smi
python3 -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```
Ensure Google Drive is mounted at `/content/drive/MyDrive` (via Colab UI or `from google.colab import drive; drive.mount('/content/drive')`), and set:
```bash
export RESULTS_DRIVE="/content/drive/MyDrive/tm4heart_results"
mkdir -p "$RESULTS_DRIVE"
```

### Step 2.2 — Locate & Unpack `tm4heart_colab_bundle.zip`
Locate the user-uploaded `tm4heart_colab_bundle.zip` (~499 MB) in priority order:
1. `/content/tm4heart_colab_bundle.zip`
2. `/content/drive/MyDrive/tm4heart_colab_bundle.zip`
3. `/content/drive/MyDrive/colab_package/tm4heart_colab_bundle.zip`

- **Option A (Fastest — unpack whole bundle into `/content/tm4heart/`)**:
  ```bash
  mkdir -p /content/tm4heart
  unzip -q -o /content/drive/MyDrive/tm4heart_colab_bundle.zip -d /content/tm4heart
  ```
- **Option B (Use freshly cloned GitHub repo `/content/TransMorph4Heart` + data from bundle)**:
  ```bash
  mkdir -p /content/tm4heart
  unzip -q -o /content/drive/MyDrive/tm4heart_colab_bundle.zip "data/*" -d /content/tm4heart
  ln -sfn /content/TransMorph4Heart/RaFD /content/tm4heart/RaFD
  ```
Canonical Linux paths for both options:
- `REPO_ROOT = /content/tm4heart/RaFD/TransMorph2D`
- `FIVEFOLD_DATA_DIR = /content/tm4heart/data/TED/TED_2D_5fold`
- `CAMUS_DATA_DIR = /content/tm4heart/data/CAMUS_test`

### Step 2.3 — Rewrite Windows `.jsonl` Paths In-Place, Materialize `canonical/*_pairs.jsonl`, & Guard `clinical_eval.py`
Run this single idempotent setup script to:
1. Rewrite all 39 bundled `.jsonl` manifests (`34` in `TED_2D_5fold` + `5` in `CAMUS_test`) from `F:\Project\TransMorph\data\...` → `/content/tm4heart/data/...` with 100% file-existence check.
2. **Materialize `/content/tm4heart/data/TED/TED_2D_5fold/canonical/{train,val,test}_pairs.jsonl`** (required for Priority 1 Stage A-rem & Priority 2 Stage B!) directly from `all_cycles.jsonl` (`canonical_split` ∈ `{Train, Val, Test}`) + `fold_0..4/*_pairs.jsonl` pointing to the already-unpacked `pair_pool/*.npz` files — verified **100% pair-for-pair identical** to local `TED_2D_phases/` (`Train=68p / 2,769 pairs`, `Val=14p / 56 pairs`, `Test=16p / 64 pairs`, exact masks & spacings!).
3. Guard `paper_benchmark/clinical_eval.py`'s Windows `F:\tmp` disk-guard loop behind `if os.name == "nt":` inside your local `/content` runtime copy (do NOT commit local runtime patches to `main`).

```bash
python3 - <<'PY'
import json, os, re
from pathlib import Path

work_root = Path("/content/tm4heart")
fivefold = work_root / "data" / "TED" / "TED_2D_5fold"
camus = work_root / "data" / "CAMUS_test"
pat = re.compile(r"^[A-Za-z]:[\\/]+Project[\\/]+TransMorph[\\/]+data[\\/]+", re.IGNORECASE)
path_keys = ("npz_path", "seq_npz_path", "patient_npz_path", "pair_ab_path", "pair_bc_path", "pair_ac_path")

# 1. Rewrite all existing .jsonl manifests in-place
jsonls = sorted(fivefold.rglob("*.jsonl")) + sorted(camus.rglob("*.jsonl"))
total_rows, missing = 0, []
for jf in jsonls:
    out_lines = []
    for line in jf.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        for k in path_keys:
            if k in obj and isinstance(obj[k], str):
                v = obj[k]
                if pat.match(v):
                    v = f"{work_root.as_posix()}/data/" + pat.sub("", v).replace("\\", "/").lstrip("/")
                else:
                    v = v.replace("\\", "/")
                obj[k] = v
                if not Path(v).exists():
                    missing.append(f"{jf.name}:{k}={v}")
        out_lines.append(json.dumps(obj, ensure_ascii=False))
        total_rows += 1
    tmp = jf.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    os.replace(tmp, jf)
assert not missing, f"Missing {len(missing)} files! First 5: {missing[:5]}"
print(f"[1/3 PASS] Rewrote & verified {len(jsonls)} jsonls ({total_rows} rows, 0 missing).")

# 2. Materialize exact canonical/{train,val,test}_pairs.jsonl (68/14/16 split = 2769/56/64 pairs)
all_cyc = [json.loads(l) for l in (fivefold / "all_cycles.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
split_pids = {
    sp: sorted(c["patient_id"] for c in all_cyc if c.get("canonical_split") == sp)
    for sp in ("Train", "Val", "Test")
}
pool_by_pid = {}
for k in range(5):
    for fn in ("train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl"):
        for l in (fivefold / f"fold_{k}" / fn).read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            o = json.loads(l)
            pool_by_pid.setdefault(o["patient_id"], {})[o["pair_name"]] = o

canon_pts = {"ed_to_es", "es_to_ed", "ed_to_mid", "mid_to_es"}
expected_counts = {"Train": (68, 2769), "Val": (14, 56), "Test": (16, 64)}
for sp, out_name in [("Train", "train_pairs.jsonl"), ("Val", "val_pairs.jsonl"), ("Test", "test_pairs.jsonl")]:
    rows = []
    for pid in split_pids[sp]:
        for pn in sorted(pool_by_pid[pid].keys()):
            o = pool_by_pid[pid][pn]
            if sp == "Train" or o["pair_type"] in canon_pts:
                assert Path(o["npz_path"]).exists(), f"Missing pool file: {o['npz_path']}"
                rows.append(o)
    exp_p, exp_n = expected_counts[sp]
    assert len(split_pids[sp]) == exp_p and len(rows) == exp_n, f"{sp} mismatch: {len(split_pids[sp])}p/{len(rows)} vs {exp_p}p/{exp_n}"
    out_p = fivefold / "canonical" / out_name
    out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
print("[2/3 PASS] Materialized canonical/{train,val,test}_pairs.jsonl (2769 / 56 / 64 exact match).")

# 3. Guard clinical_eval.py Windows F:\ env loop behind if os.name == "nt":
cpath = work_root / "RaFD" / "TransMorph2D" / "paper_benchmark" / "clinical_eval.py"
txt = cpath.read_text(encoding="utf-8").replace("\r\n", "\n")
if 'if os.name == "nt":' not in txt:
    old = (
        'for _k, _v in [\n'
        '    ("TEMP", r"F:\\tmp"),\n'
        '    ("TMP", r"F:\\tmp"),\n'
        '    ("PIP_CACHE_DIR", r"F:\\pip_cache"),\n'
        '    ("TORCH_HOME", r"F:\\torch_cache"),\n'
        '    ("MPLCONFIGDIR", r"F:\\tmp\\mpl"),\n'
        ']:\n'
        '    os.environ[_k] = _v\n'
        '    Path(_v).mkdir(parents=True, exist_ok=True)'
    )
    new = 'if os.name == "nt":\n' + "\n".join("    " + ln for ln in old.splitlines())
    assert old in txt, "Unexpected clinical_eval.py header"
    cpath.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print("[3/3 PASS] Guarded clinical_eval.py Windows F:\\ block for Linux.")
else:
    print("[3/3 PASS] clinical_eval.py already guarded.")
PY
```

### Step 2.4 — Install Lightweight Dependencies & Smoke Verification
```bash
python3 -m pip install -q SimpleITK timm ml_collections natsort pytorch-msssim opencv-python-headless
cd /content/tm4heart/RaFD/TransMorph2D
export PYTHONPATH=/content/tm4heart/RaFD/TransMorph2D
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

python3 -c "
import SimpleITK, cv2, timm, ml_collections, natsort, pytorch_msssim, torch
assert hasattr(cv2, 'DISOpticalFlow_create')
from tm2d.proposed.speckle_diff import build_proposed_adapter
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
adp = build_proposed_adapter(img_size=(256, 256), device=dev)
m, f = torch.rand(1, 1, 256, 256, device=dev), torch.rand(1, 1, 256, 256, device=dev)
with torch.no_grad(), torch.amp.autocast('cuda', enabled=(dev.type=='cuda' and torch.cuda.is_bf16_supported()), dtype=torch.bfloat16):
    out = adp.forward(m, f)
assert out['disp_px'].shape == (1, 2, 256, 256) and out['disp_px'].dtype == torch.float32 and torch.isfinite(out['disp_px']).all()
print('SMOKE PASS | device:', dev, '| SpeckleCycleDiff v3 params:', sum(p.numel() for p in adp.model.parameters())/1e6, 'M')
"

python3 paper_benchmark/clinical_eval.py --mode self_test
python3 -m pytest -q \
  paper_benchmark/test_baselines.py::test_analytic_shift_convention_dice_gt_099 \
  paper_benchmark/test_baselines.py::test_vec_int_diffeomorphic_invertibility_and_zero_folding \
  paper_benchmark/test_proposed.py::test_svf_vecint_exact_invertibility_and_diffeomorphism \
  paper_benchmark/test_proposed.py::test_unsupervised_zero_gt_mask_leakage \
  paper_benchmark/test_proposed.py::test_end_to_end_bf16_fp32_smoke_pair_and_triplet_and_eval \
  paper_benchmark/test_proposed.py::test_production_256x256_param_parity_and_cli_flags
```

---

## 3. Exact Locked Scientific Protocol (CCF-A / IEEE TMI Fairness)

> **NON-NEGOTIABLE INVARIANTS** (identical to local `paper_benchmark/run_suite.py`):
> 1. **NEVER change `batch_size=16`** (even on A100/H100!) so optimizer steps, cosine LR schedule, and stochasticity match the local RTX 3080 runs 100%.
> 2. **Uniform optimization budget across ALL deep models**: `epochs=20`, `batch_size=16`, `lr=2e-4`, `lr_schedule="cosine"`, `weight_decay=1e-5`, `grad_clip=1.0`, `seed=42`, `aug=True`, `balance_pair_types=True` (except `t3_a11_no_balance`), `val_interval=2`, `workers=0`, `cache_ram=True`, `amp=True` (BF16 backbone + mandatory FP32 STN/SVF/losses), `train_sim_roi="sector"`.
> 3. **Checkpoint Selection**:
>    - **Pure Unsupervised (Stage B & Stage C, `lambda_dice=0.0`)**: ALWAYS `ep0020.pth.tar` (`ckpt_selection="last_epoch"`, 100% annotation-free, ZERO GT mask leakage!).
>    - **Weakly-Supervised (Stage A-rem, `lambda_dice=0.5`)**: ALWAYS `best_dice.pth.tar` (`ckpt_selection="best_dice"`).
> 4. **Evaluate-Then-Prune**: Run ALL scheduled evaluations (**TED + Clinical** for Stage C; **TED + Clinical + Stress + CAMUS 4CH + CAMUS 2CH** for Stage A-rem & Stage B) **BEFORE** deleting `.pth.tar` checkpoints! Keep ONLY `t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar` (~28 MB); delete EVERY other `.pth*` immediately!

---

### Priority 1: Stage A-rem — 4 Remaining Table 2 Weakly-Supervised Runs
- **Manifests**:
  - `train_dir = /content/tm4heart/data/TED/TED_2D_5fold/canonical/train_pairs.jsonl` (2,769 pairs, 68 patients)
  - `val_dir   = /content/tm4heart/data/TED/TED_2D_5fold/canonical/val_pairs.jsonl` (56 pairs, 14 patients)
  - `test_dir  = /content/tm4heart/data/TED/TED_2D_5fold/canonical/test_pairs.jsonl` (64 pairs, 16 patients)
  - `cycles    = /content/tm4heart/data/TED/TED_2D_5fold/canonical/test_cycles.jsonl` (16 patients)
  - `triplets  = /content/tm4heart/data/TED/TED_2D_5fold/canonical/train_triplets.jsonl` (for `t2_w07`)
  - `camus_4ch = /content/tm4heart/data/CAMUS_test/camus_4ch_disjoint_ed_es.jsonl` -> `out_dir = <exp_dir>/camus_4ch`
  - `camus_2ch = /content/tm4heart/data/CAMUS_test/camus_2ch_ed_es.jsonl` -> `out_dir = <exp_dir>/camus_2ch`
- **Uniform Settings**: `lambda_dice=0.5`, `train_sim_roi="sector"`, `epochs=20`, `batch_size=16`, `lr=2e-4`, `seed=42`, `aug=True`, `balance_pair_types=True`, `max_fig=8`, `ckpt_name="best_dice.pth.tar"`, **ALL 4 auxiliary evals** (`--mode clinical`, `--mode stress`, `--mode camus_4c` 4CH, `--mode camus_4c` 2CH).

| # | `exp_id` | Runner / Model | Exact Specific Settings | Keep Ckpt? |
|---|---|---|---|---|
| 1 | `t2_w04_transmorph_bspl` | `deep_baseline` / `TransMorphBSpl2D` (`basic`) | `sim_loss=ssim_lncc`, `reg_type=bending`, `lambda_reg=1.0`, `lambda_ic=0.1`, `lambda_jac=10.0` | Prune |
| 2 | `t2_w05_transmorph_small` | `tm2d_cli` / `basic` `TransMorph-Small` | **`--flow_smooth_sigma 2.5`**, `sim_loss=ssim_lncc`, `reg_type=bending`, `lambda_reg=1.0`, `lambda_ic=0.1`, `lambda_jac=10.0` | Prune |
| 3 | `t2_w06_transmorph_diff` | `tm2d_cli` / `diff` `TransMorphDiff-Small` | `--flow_smooth_sigma 0.0`, `sim_loss=ssim_lncc`, `reg_type=grad`, `lambda_reg=0.01`, `lambda_ic=0.1`, `lambda_jac=10.0` | Prune |
| 4 | `t2_w07_proposed_v3_weak` | `proposed` (`tm2d.proposed.trainer`) / `SpeckleCycleDiff` | `--use_corr_volume --use_multiscale_pyramid --use_dual_band_gate --use_diffeomorphic_svf --sim_loss ssim_lncc_mind --despeckle_sim_sigma 1.0 --lambda_trans 0.5 --w_trans_flow 0.30 --triplet_freq 1 --triplet_batch_size 8 --detach_short --save_gate_fig` | **ARCHIVE `checkpoints/best_dice.pth.tar` (~28 MB) to Drive!** |

---

### Priority 2: Stage B — Same-Hardware A100 Reference + All 11 Table 3 Single-Factor Ablations (`SpeckleCycleDiff v3`, 12 Runs)
- **Why `t3_a00_full_ref` (Scientific Rigor — Eliminates Cross-Hardware Confound)**: Local `s1_proposed_v3_unsup` ran on RTX 3080; running one identical full-model reference **`t3_a00_full_ref`** on Colab A100 guarantees every Table 3 ablation $\Delta$ is measured strictly on identical A100 hardware AND directly yields a cross-hardware (RTX 3080 vs. A100) reproducibility check for the paper!
- **Manifests**: Same canonical manifests as Priority 1 (`canonical/{train,val,test}_pairs.jsonl`, `canonical/test_cycles.jsonl`, `canonical/train_triplets.jsonl`, plus `CAMUS_test` 4CH & 2CH).
- **Uniform Settings**: `runner="proposed"` (`python3 -m tm2d.proposed.trainer`), `lambda_dice=0.0`, `train_sim_roi="sector"`, `epochs=20`, `batch_size=16`, `lr=2e-4`, `seed=42`, `aug=True`, `ckpt_name="ep0020.pth.tar"`, `--max_fig 4 --no_save_gate_fig`, **ALL 4 auxiliary evals** (`clinical`, `stress`, `camus_4ch`, `camus_2ch`) BEFORE deleting EVERY `.pth.tar`!
- **Base Flags** (applied unless overridden in the Delta column):
  `--use_corr_volume --use_multiscale_pyramid --use_dual_band_gate --use_diffeomorphic_svf --sim_loss ssim_lncc_mind --despeckle_sim_sigma 1.0 --lambda_trans 0.5 --w_trans_flow 0.30 --triplet_freq 1 --triplet_batch_size 8 --detach_short --balance_pair_types --triplet_manifest .../canonical/train_triplets.jsonl`

| # | `exp_id` | Ablation Axis | Exact Delta vs. Full `SpeckleCycleDiff v3` (`run_suite.py`) |
|---|---|---|---|
| **0** | **`t3_a00_full_ref`** | **Same-HW Reference** | **NONE — 100% identical to full `s1_proposed_v3_unsup` (`run_suite.py` L345–364), prune `.pth.tar`** |
| 1 | `t3_a01_no_corr` | Correspondence | `--no_use_corr_volume` |
| 2 | `t3_a02_single_scale` | Multi-Scale | `--no_use_multiscale_pyramid` |
| 3 | `t3_a03_no_svf` | Topology | `--no_use_diffeomorphic_svf` |
| 4 | `t3_a04_no_gate_raw` | Speckle Gate | `--no_use_dual_band_gate --fixed_smooth_sigma 0.0` |
| 5 | `t3_a05_fixed_sigma25` | Speckle Gate | `--no_use_dual_band_gate --fixed_smooth_sigma 2.5` |
| 6 | `t3_a06_const_gate05` | Speckle Gate | `--use_dual_band_gate --constant_gate_alpha 0.5` |
| 7 | `t3_a07_no_despeckle_ssim` | Sim Objective | `--despeckle_sim_sigma 0.0 --sim_loss ssim` |
| 8 | `t3_a08_no_mind` | Sim Objective | `--sim_loss ssim_lncc` |
| 9 | `t3_a09_no_trans` | Temporal Cycle | `--lambda_trans 0.0` (omit `--triplet_manifest`) |
| 10 | `t3_a10_trans_nodetach` | Temporal Cycle | `--lambda_trans 0.5 --no_detach_short` |
| 11 | `t3_a11_no_balance` | Sampling | Omit `--balance_pair_types` AND pass `--no_balance_triplet_types` |

---

### Priority 3: Stage C — 35 Table 4 Stratified 5-Fold CV Runs (`fold_0..fold_4`, All 98 Patients)
- **Manifests**: `/content/tm4heart/data/TED/TED_2D_5fold/fold_{k}/{train_pairs,val_pairs,test_pairs,test_cycles,train_triplets}.jsonl` (`k = 0..4`).
- **Uniform Settings**: `epochs=20`, `batch_size=16`, `lr=2e-4`, `seed=42`, `lambda_dice=0.0`, `train_sim_roi="sector"`, `ckpt_name="ep0020.pth.tar"` (deep models), `max_fig=2`, **TED + Clinical Cycles** BEFORE immediately deleting EVERY `.pth.tar`!

| # | `exp_id` (`k=0..4`) | Method | Runner & Exact Flags | Runs |
|---|---|---|---|---:|
| 1 | `t4_f{k}_identity` | Identity | `infer_TransMorph.py --identity` | 5 |
| 2 | `t4_f{k}_optflow_dis` | DIS Optical Flow | `classical_baseline` (`optflow_dis`) | 5 |
| 3 | `t4_f{k}_sitk_diff_demons` | SITK DiffDemons | `classical_baseline` (`sitk_diff_demons`) | 5 |
| 4 | `t4_f{k}_vmdiff_unsup` | VoxelMorph-Diff-2D | `deep_baseline` (`VoxelMorphDiff2D`, `ssim_lncc`, `grad`, `lambda_reg=0.01`, `ic=0.1`, `jac=10.0`) | 5 |
| 5 | `t4_f{k}_tmdiff_unsup` | TransMorphDiff-Small | `tm2d_cli` (`diff/TransMorphDiff-Small`, `sigma=0.0`, `ssim_lncc`, `grad`, `lambda_reg=0.01`, `ic=0.1`, `jac=10.0`) | 5 |
| 6 | `t4_f{k}_lapirn_unsup` | LapIRN-2D | `deep_baseline` (`LapIRN2D`, `ssim_lncc`, `bending`, `lambda_reg=1.0`, `ic=0.1`, `jac=10.0`) | 5 |
| 7 | `t4_f{k}_proposed_v3_unsup` | **SpeckleCycleDiff v3 (Ours)** | `proposed` (full v3 flags, `triplet_freq=1`, `triplet_batch_size=8`, `ep0020.pth.tar`) | 5 |

*(Tip for `agy`: You can drive Stage A-rem + Stage B + Stage C with a thin Linux wrapper around `paper_benchmark/run_suite.py` by monkey-patching its top-level Windows constants `REPO_ROOT`, `PYTHON_EXE`, `CANONICAL_DATA_DIR`, `FIVEFOLD_DATA_DIR`, `CAMUS_DATA_DIR`, `REGISTRY_ROOT`, `TMP_CKPT_ROOT`, `assert_disk_safe`, `build_safe_env` — OR use [`paper_benchmark/colab_stageC_5fold.ipynb`](./colab_stageC_5fold.ipynb) Cell 4 directly for all 35 Stage C runs! Note that `run_suite.py` ALREADY has exact `ExperimentSpec` definitions for 50 of these 51 runs: `build_stageA_specs()` [last 4], `build_stageB_ablation_specs()` [all 11], `build_stageC_5fold_specs()` [first 35], plus `t3_a00_full_ref` which clones `s1_proposed_v3_unsup` with `exp_id="t3_a00_full_ref"`, `stage="stageB"`, `max_fig=4`, `keep_checkpoint=False`!)*

---

## 4. A100 40GB Multi-Process GPU Packing & Compute-Unit Saving Protocol

> **Why**: Keep **exact `batch_size=16`** inside every process for 100% CCF-A fairness vs. local RTX 3080, while saturating A100 40GB VRAM & SMs via **independent multi-process `exp_id` packing** — slashing Colab Compute Units by **~50–65%** with zero algorithmic compromise!

### 4.1 Tiered Concurrency Matrix (A100 40GB)

| Workload Tier | Eligible `exp_id`s | Est. VRAM / Proc | Max Concurrent Procs (A100 40GB) | Fallback / Guard |
|---|---|---:|---:|---|
| **Light GPU Models** | `t2_w04..w06`, `t3_a09_no_trans`, `t4_f*_{vmdiff,tmdiff,lapirn}_unsup` | ~2.5–4.5 GB | **3–4 concurrent** (`~14–18 / 40 GB`) | L4 24GB: `2–3`; T4 16GB: `1–2` |
| **Heavy `SpeckleCycleDiff v3`** | `t2_w07`, `t3_a00_full_ref`, `t3_a01..a08`, `t3_a10..a11`, `t4_f*_proposed_v3_unsup` | ~9.5 GB | **3 concurrent** (`~28.5 / 40 GB`) | **Auto-drop to `2` if peak VRAM > 35 GB or OOM** (L4: `2`; T4: `1`) |
| **Classical CPU Runs** | `t4_f*_{identity, optflow_dis, sitk_diff_demons}` (15 runs) | ~0 GB (CPU) | **4–6 CPU workers IN PARALLEL with GPU training** | Set `CUDA_VISIBLE_DEVICES=""` for classical workers → **0 extra GPU minutes!** |

### 4.2 Per-Process Isolation & Synchronization Rules (MANDATORY)
1. **RAM & Fork Hygiene**: ALWAYS pass **`--cache_ram --workers 0`** in every GPU worker process. This avoids DataLoader worker-fork RAM duplication across concurrent processes; 3× compact uint8 RAM caches consume only ~1.5 GB of Colab A100's ~83 GB host RAM.
2. **Disjoint Working Directories**: Every concurrent worker process writes exclusively to its own `/content/tm4heart/_tmp_ckpt/<exp_id>/` and `/content/tm4heart/results_local/<exp_id>/` (zero shared temp files!).
3. **Serialized Drive Sync & CSV/Zip Updates**: Copying finished `<exp_id>/` folders to `/content/drive/MyDrive/tm4heart_results/`, upserting `master_results_colab.csv`, and rebuilding `colab_all_remaining_results.zip` MUST be serialized in a **single parent coordinator process** (or guarded by `fcntl.flock` on `/content/tm4heart/.drive_sync.lock`) so concurrent completions NEVER race or corrupt CSV/zip files!
4. **Clean Table 2 Latency Profiling**: `t2_w04..w07` report single-pair inference latency (`latency_ms_mean`) in Table 2; if training `t2_w04..w06` in parallel, run the quick 2-second latency micro-benchmark cleanly or note single-GPU vs. packed timing.
5. **Immediate Idle-Shutdown Reminder**: As soon as the Section 6 checklist confirms **51/51 runs verified + Table 4 stats generated + `colab_all_remaining_results.zip` synced to Drive**, **immediately stop/disconnect the Colab runtime (or notify the user to disconnect right away)** so **ZERO A100 compute units** burn idle!

---

## 5. Fault-Tolerant Persistence & Drive Archive Contract

1. **Persistent Drive Root**: `RESULTS_DRIVE = /content/drive/MyDrive/tm4heart_results`
2. **Skip-If-Complete Rule**: Skip any `exp_id` where `$RESULTS_DRIVE/<exp_id>/summary.json` (valid JSON with `overall`) AND `$RESULTS_DRIVE/<exp_id>/DONE.ok` (plus required aux JSONs: `clinical_metrics.json`; and for Stage A-rem/B also `stress_test.json`, `camus_4ch/camus_4c_summary.json`, `camus_2ch/camus_4c_summary.json`) already exist!
3. **Crash-Safe Sync After EVERY Single Run**:
   - Train into fast local SSD (`/content/tm4heart/_tmp_ckpt/<exp_id>/`) — NEVER write temp checkpoints onto Drive.
   - Run ALL scheduled evaluations, verify integrity, archive `t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar` (ONLY this one checkpoint!), and delete EVERY other `.pth*`.
   - Copy `<exp_id>/` to `$RESULTS_DRIVE/<exp_id>/`, writing `summary.json` and `DONE.ok` **STRICTLY LAST** (crash-safe on Drive FUSE).
   - Upsert `$RESULTS_DRIVE/master_results_colab.csv` (matching exact `MASTER_CSV_FIELDS` schema in `run_suite.py`).
   - Rebuild **`$RESULTS_DRIVE/colab_all_remaining_results.zip`** locally on `/content` and atomically replace onto Drive after **EVERY single run** (containing all completed `<exp_id>/` folders + `master_results_colab.csv` + `table4_5fold_stats/` + the single archived `t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar`, and **ZERO other `.pth*` files**!).
   - *(Backward-compatible alias: if you ran `colab_stageC_5fold.ipynb` directly, it writes `colab_stageC_results.zip` in the same `$RESULTS_DRIVE/` folder; at the end pack ALL 51 runs into `colab_all_remaining_results.zip`!)*
4. **Optional Lightweight Git Backup** (only if git push credentials are configured in Colab): Push JSON/CSV summaries ONLY (NO `.pth*`, NO `.png`, NO `.npz`, NO `.zip`) to branch `results/colab-offload`.

---

## 6. Final Verification Checklist (Before Declaring Offload Complete)

1. **Exact 51/51 Run Coverage**:
   - **Stage A-rem (4/4)**: `t2_w04_transmorph_bspl`, `t2_w05_transmorph_small`, `t2_w06_transmorph_diff`, `t2_w07_proposed_v3_weak` — each with `summary.json`, `case_metrics.csv` (64 rows), `clinical_metrics.json` (16 patients), `stress_test.json`, `camus_4ch/camus_4c_summary.json` (200 pairs), `camus_2ch/camus_4c_summary.json` (200 pairs), `figures/` (`>= 8` PNGs), `train_logs/`, `DONE.ok`, PLUS `t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar` (~28 MB) verified loadable!
   - **Stage B (12/12)**: `t3_a00_full_ref` (same-HW A100 ref) + `t3_a01_no_corr` .. `t3_a11_no_balance` — each with `summary.json`, `case_metrics.csv` (64 rows), `clinical_metrics.json`, `stress_test.json`, `camus_4ch/`, `camus_2ch/`, `figures/` (`>= 4` PNGs), `train_logs/`, `DONE.ok`.
   - **Stage C (35/35)**: `t4_f{0..4}_{identity, optflow_dis, sitk_diff_demons, vmdiff_unsup, tmdiff_unsup, lapirn_unsup, proposed_v3_unsup}` — each with `summary.json`, `case_metrics.csv` (392 total pairs across 5 folds = 98 unique patients), `clinical_metrics.json` (98 total patients), `figures/` (`>= 2` PNGs), `DONE.ok`.
2. **Zero NaNs & Zero Stray Checkpoints**:
   - Confirm 0 NaN/Inf values in all primary metrics across all 51 runs.
   - Confirm the **ONLY** `.pth*` file anywhere in `$RESULTS_DRIVE/` or `colab_all_remaining_results.zip` is `t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar`, and `/content/tm4heart/_tmp_ckpt/` has 0 `.pth*` files.
3. **Run 98-Patient Table 4 Statistical Aggregation & Final Zip**:
   ```bash
   cd /content/tm4heart/RaFD/TransMorph2D
   export PYTHONPATH=/content/tm4heart/RaFD/TransMorph2D
   export MPLBACKEND=Agg
   R="/content/drive/MyDrive/tm4heart_results"

   python3 paper_benchmark/clinical_eval.py --mode stats --is_5fold \
     --ref_model "SpeckleCycleDiff v3 (Ours)" \
     --out_dir "$R/table4_5fold_stats" \
     --model_spec \
       "Identity=$R/t4_f0_identity,$R/t4_f1_identity,$R/t4_f2_identity,$R/t4_f3_identity,$R/t4_f4_identity" \
       "DIS Optical Flow=$R/t4_f0_optflow_dis,$R/t4_f1_optflow_dis,$R/t4_f2_optflow_dis,$R/t4_f3_optflow_dis,$R/t4_f4_optflow_dis" \
       "SITK DiffDemons=$R/t4_f0_sitk_diff_demons,$R/t4_f1_sitk_diff_demons,$R/t4_f2_sitk_diff_demons,$R/t4_f3_sitk_diff_demons,$R/t4_f4_sitk_diff_demons" \
       "VoxelMorph-Diff-2D=$R/t4_f0_vmdiff_unsup,$R/t4_f1_vmdiff_unsup,$R/t4_f2_vmdiff_unsup,$R/t4_f3_vmdiff_unsup,$R/t4_f4_vmdiff_unsup" \
       "TransMorphDiff-Small=$R/t4_f0_tmdiff_unsup,$R/t4_f1_tmdiff_unsup,$R/t4_f2_tmdiff_unsup,$R/t4_f3_tmdiff_unsup,$R/t4_f4_tmdiff_unsup" \
       "LapIRN-2D=$R/t4_f0_lapirn_unsup,$R/t4_f1_lapirn_unsup,$R/t4_f2_lapirn_unsup,$R/t4_f3_lapirn_unsup,$R/t4_f4_lapirn_unsup" \
       "SpeckleCycleDiff v3 (Ours)=$R/t4_f0_proposed_v3_unsup,$R/t4_f1_proposed_v3_unsup,$R/t4_f2_proposed_v3_unsup,$R/t4_f3_proposed_v3_unsup,$R/t4_f4_proposed_v3_unsup"
   ```
   Print `$R/table4_5fold_stats/table_comparison.md` and confirm `$R/colab_all_remaining_results.zip` includes all 51 runs + `master_results_colab.csv` + `table4_5fold_stats/` + `t2_w07_proposed_v3_weak/checkpoints/best_dice.pth.tar`!
