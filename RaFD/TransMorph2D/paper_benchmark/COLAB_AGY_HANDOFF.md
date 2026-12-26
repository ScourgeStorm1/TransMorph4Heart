# Colab `agy` Agent Handoff — Stage C (Table 4 Stratified 5-Fold CV)

> **Audience**: Fresh `agy` CLI agent (or human operator) running inside a **Google Colab GPU runtime** (A100 / H100 / L4 strongly recommended; T4 supported with automatic fallback).
> **Study**: *Physics-Informed Speckle-Gated Diffeomorphic Registration with Unsupervised Phase-Transitive Cycle Consistency for 2D Echocardiography (`SpeckleCycleDiff`)* — see [`MASTER_PROTOCOL.md`](./MASTER_PROTOCOL.md) for full scientific contract.

---

## 1. Exact Multi-Machine Role Split (Zero Overlap)

| Machine / Owner | Assigned Scope | Target Tables |
|---|---|---|
| **Local RTX 3080 (`@exp-runner`)** | Stage A (Canonical Main Benchmark: Table 1 Pure Unsup + Table 2 Weakly-Sup) & Stage B (Table 3 11-Factor Ablations) | Tables 1, 2, 3, 5 (canonical), 6 |
| **Google Colab GPU (`agy` — YOU)** | **Stage C: Stratified 5-Fold Patient-Level CV across all 98 TED patients (`fold_0..fold_4`)** — exact **35 runs** below | **Table 4 (98-patient CV + Wilcoxon) & Table 5/6A (98-patient clinical & quality)** |

**Do NOT re-run Stage A or Stage B canonical experiments on Colab.** Focus 100% on completing, verifying, and persisting all **35 Stage C runs** cleanly.

---

## 2. Exact Colab Setup Steps (Linux)

### Step 2.1 — Check GPU & Mount Google Drive
Verify hardware & BF16 support:
```bash
nvidia-smi
python3 -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```
Ensure Google Drive is mounted at `/content/drive/MyDrive` (via Colab UI or `colab_stageC_5fold.ipynb` Cell 1: `from google.colab import drive; drive.mount('/content/drive')`), and set:
```bash
export RESULTS_DRIVE="/content/drive/MyDrive/tm4heart_results"
mkdir -p "$RESULTS_DRIVE"
```

### Step 2.2 — Locate & Unpack `tm4heart_colab_bundle.zip`
The user uploaded `tm4heart_colab_bundle.zip` (~499 MB, containing `data/TED/TED_2D_5fold/` + `data/CAMUS_test/` + matching source snapshot) to one of:
1. `/content/tm4heart_colab_bundle.zip` (fastest local SSD if uploaded directly)
2. `/content/drive/MyDrive/tm4heart_colab_bundle.zip`
3. `/content/drive/MyDrive/colab_package/tm4heart_colab_bundle.zip`

**Workspace Layout (`/content/tm4heart`)**:
- **Option A (Fastest — matches `colab_stageC_5fold.ipynb` verbatim)**: Unpack the entire bundle into `/content/tm4heart/`:
  ```bash
  mkdir -p /content/tm4heart
  unzip -q -o /content/drive/MyDrive/tm4heart_colab_bundle.zip -d /content/tm4heart
  ```
- **Option B (Use freshly cloned GitHub code + data from bundle)**: If you cloned this repo to `/content/TransMorph4Heart`, unpack ONLY `data/*` into `/content/tm4heart/` and symlink `RaFD`:
  ```bash
  mkdir -p /content/tm4heart
  unzip -q -o /content/drive/MyDrive/tm4heart_colab_bundle.zip "data/*" -d /content/tm4heart
  ln -sfn /content/TransMorph4Heart/RaFD /content/tm4heart/RaFD
  ```
Both options yield the exact canonical Linux roots:
- `REPO_ROOT = /content/tm4heart/RaFD/TransMorph2D`
- `FIVEFOLD_DATA_DIR = /content/tm4heart/data/TED/TED_2D_5fold`
- `CAMUS_DATA_DIR = /content/tm4heart/data/CAMUS_test`

### Step 2.3 — Rewrite Windows `.jsonl` Paths In-Place & Guard `clinical_eval.py` on Linux
All 39 `.jsonl` manifests (`34` in `TED_2D_5fold` + `5` in `CAMUS_test`) originally contain Windows paths `F:\Project\TransMorph\data\...`. Rewrite them cleanly in-place to `/content/tm4heart/data/...` and verify **100% file existence** (0 missing files):

```bash
python3 - <<'PY'
import json, os, re
from pathlib import Path

work_root = Path("/content/tm4heart")
pat = re.compile(r"^[A-Za-z]:[\\/]+Project[\\/]+TransMorph[\\/]+data[\\/]+", re.IGNORECASE)
path_keys = ("npz_path", "seq_npz_path", "patient_npz_path", "pair_ab_path", "pair_bc_path", "pair_ac_path")

jsonls = sorted((work_root / "data" / "TED" / "TED_2D_5fold").rglob("*.jsonl")) + \
         sorted((work_root / "data" / "CAMUS_test").rglob("*.jsonl"))
assert len(jsonls) == 39, f"Expected 39 jsonl files, found {len(jsonls)}"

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
print(f"PASS: Rewrote & verified {len(jsonls)} jsonls ({total_rows} rows, 0 missing).")
PY
```

**Important Linux Guard for `paper_benchmark/clinical_eval.py`**:
Lines 37–45 of `paper_benchmark/clinical_eval.py` set Windows disk-guard env vars (`F:\tmp`, `F:\pip_cache`, etc.). On Linux Colab, guard that block in your local `/content` working copy behind `if os.name == "nt":` (Cell 2 of `colab_stageC_5fold.ipynb` applies this idempotently!) so Linux does not create a literal `F:\tmp` directory or mispoint `TEMP`/`MPLCONFIGDIR`:
```bash
python3 - <<'PY'
from pathlib import Path
cpath = Path("/content/tm4heart/RaFD/TransMorph2D/paper_benchmark/clinical_eval.py")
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
    new = "if os.name == \"nt\":\n" + "\n".join("    " + ln for ln in old.splitlines())
    assert old in txt, "Unexpected clinical_eval.py header"
    cpath.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print("Patched clinical_eval.py with Linux os.name=='nt' guard.")
else:
    print("clinical_eval.py already guarded.")
PY
```
*(Note: Do NOT commit local path patches to `main`; keep them strictly inside the Colab runtime.)*

### Step 2.4 — Install Lightweight Dependencies & Smoke Check
```bash
python3 -m pip install -q SimpleITK timm ml_collections natsort pytorch-msssim opencv-python-headless
```
Verify imports, CUDA BF16, `clinical_eval.py --mode self_test`, and fast `pytest` smoke checks:
```bash
cd /content/tm4heart/RaFD/TransMorph2D
export PYTHONPATH=/content/tm4heart/RaFD/TransMorph2D
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

python3 -c "
import SimpleITK, cv2, timm, ml_collections, natsort, pytorch_msssim, torch
assert hasattr(cv2, 'DISOpticalFlow_create')
from tm2d.baselines.factory import build_baseline_system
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

## 3. Exact Locked Stage C Protocol (CCF-A / IEEE TMI Fairness)

> **NON-NEGOTIABLE SCIENTIFIC INVARIANTS** (identical to local `paper_benchmark/run_suite.py`):
> 1. **DO NOT change `batch_size=16`**, even on A100/H100! Changing batch size alters gradient steps/epoch, cosine LR trajectory, and optimization dynamics relative to the local RTX 3080 runs.
> 2. **Uniform Track A Pure Unsupervised budget** across all 20 deep runs:
>    - `epochs = 20`, `batch_size = 16`, `lr = 2e-4`, `lr_schedule = "cosine"`, `weight_decay = 1e-5`, `grad_clip = 1.0`, `seed = 42`, `aug = True`, `balance_pair_types = True`, `val_interval = 2`, `workers = 0`, `cache_ram = True`, `amp = True` (BF16 backbone + mandatory FP32 STN/SVF/losses).
>    - **Zero GT Mask Leakage**: `lambda_dice = 0.0`, `train_sim_roi = "sector"` (NEVER `heart*`!).
>    - **Annotation-Free Checkpoint Selection**: ALWAYS evaluate **`ep0020.pth.tar`** (`ckpt_selection = "last_epoch"`), NEVER `best_dice.pth.tar` or `best_ssim.pth.tar`.
> 3. **Evaluate-Then-Prune**: For every run, execute **BOTH** TED test evaluation (`fold_{k}/test_pairs.jsonl`, `--max_fig 2`) **AND** Clinical Full-Cycle Tracking & EF (`clinical_eval.py --mode clinical --cycles_manifest .../fold_{k}/test_cycles.jsonl`) **BEFORE** deleting `.pth.tar` checkpoints! Immediately delete every `.pth*` file after clinical eval passes.

### Complete 35-Run Stage C Matrix (`fold_0 .. fold_4`, 98 unique patients / 392 pairs)

| # | `exp_id` Pattern (`k=0..4`) | Method | Runner | Exact Hyperparameters / Flags | Runs |
|---|---|---|---|---|---:|
| 1 | `t4_f{k}_identity` | Identity (Unregistered) | `infer_TransMorph.py --identity` | `epochs=0`, `max_fig=2`, TED + Clinical | 5 |
| 2 | `t4_f{k}_optflow_dis` | DIS Optical Flow | `tm2d.baselines.factory` (`optflow_dis`) | `epochs=0`, `max_fig=2`, TED + Clinical | 5 |
| 3 | `t4_f{k}_sitk_diff_demons` | SITK DiffDemons | `tm2d.baselines.factory` (`sitk_diff_demons`) | `epochs=0`, `max_fig=2`, TED + Clinical | 5 |
| 4 | `t4_f{k}_vmdiff_unsup` | VoxelMorph-Diff-2D | `tm2d.baselines.factory` (`VoxelMorphDiff2D`) | `sim_loss=ssim_lncc`, `reg_type=grad`, `lambda_reg=0.01`, `lambda_ic=0.1`, `lambda_jac=10.0`, `ep0020` | 5 |
| 5 | `t4_f{k}_tmdiff_unsup` | TransMorphDiff-Small | `train_TransMorph.py` + `infer_TransMorph.py` (`diff/TransMorphDiff-Small`) | `flow_smooth_sigma=0.0`, `sim_loss=ssim_lncc`, `reg_type=grad`, `lambda_reg=0.01`, `lambda_ic=0.1`, `lambda_jac=10.0`, `ep0020` | 5 |
| 6 | `t4_f{k}_lapirn_unsup` | LapIRN-2D | `tm2d.baselines.factory` (`LapIRN2D`) | `sim_loss=ssim_lncc`, `reg_type=bending`, `lambda_reg=1.0`, `lambda_ic=0.1`, `lambda_jac=10.0`, `ep0020` | 5 |
| 7 | `t4_f{k}_proposed_v3_unsup` | **SpeckleCycleDiff v3 (Ours)** | `python -m tm2d.proposed.trainer` | `--use_corr_volume --use_multiscale_pyramid --use_dual_band_gate --use_diffeomorphic_svf --sim_loss ssim_lncc_mind --despeckle_sim_sigma 1.0 --lambda_trans 0.5 --w_trans_flow 0.30 --triplet_freq 1 --triplet_batch_size 8 --detach_short --triplet_manifest .../fold_{k}/train_triplets.jsonl`, `ep0020` | 5 |

**Total**: **35 runs** (15 fast classical/ref + 20 deep Pure Unsupervised).

### Recommended Execution Path (Zero Boilerplate — Already Built!)
[`paper_benchmark/colab_stageC_5fold.ipynb`](./colab_stageC_5fold.ipynb) **already implements all 35 runs verbatim** (matching `run_suite.py` schema, integrity validation, clinical eval, immediate checkpoint deletion, crash-safe Drive sync, and incremental zip refresh):
- **In Colab Web UI**: Run Cells 1 → 4 top-to-bottom (and Cell 5 at the end for 98-patient Table 4 stats).
- **From `agy` CLI / Colab Terminal (Headless Execution)**: Extract Cell 4 directly into `/content/run_stageC_colab.py` and run it directly:
  ```bash
  python3 - <<'PY'
  import json
  from pathlib import Path
  nb = json.loads(Path("/content/tm4heart/RaFD/TransMorph2D/paper_benchmark/colab_stageC_5fold.ipynb").read_text(encoding="utf-8"))
  code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
  src = "".join(code_cells[3]["source"]) if isinstance(code_cells[3]["source"], list) else code_cells[3]["source"]
  Path("/content/run_stageC_colab.py").write_text(src, encoding="utf-8")
  print("Extracted Cell 4 -> /content/run_stageC_colab.py")
  PY
  PYTHONPATH=/content/tm4heart/RaFD/TransMorph2D MPLBACKEND=Agg PYTHONUNBUFFERED=1 python3 /content/run_stageC_colab.py
  ```
  *(Note: `run_stageC_colab.py` reads `RESULTS_DRIVE = Path("/content/drive/MyDrive/tm4heart_results")`. If Drive is not mounted in a pure terminal session, point `RESULTS_DRIVE` to a persistent path or mount Drive first!)*

---

## 4. Fault-Tolerant Persistence & Optional Lightweight Git Backup

1. **Skip-If-Complete**: Before each run, check `$RESULTS_DRIVE/<exp_id>/summary.json` (valid JSON with `overall`) + `clinical_metrics.json` (and `DONE.ok`). Skip automatically if already verified.
2. **Crash-Safe Drive Sync After EVERY Run**:
   - Train into local fast SSD (`/content/tm4heart/_tmp_ckpt/<exp_id>/`) — NEVER write checkpoints onto Drive.
   - After TED + Clinical eval + verification + checkpoint deletion, sync `<exp_id>/` to `$RESULTS_DRIVE/<exp_id>/`, copying `summary.json` and `DONE.ok` **STRICTLY LAST** (so a mid-copy disconnect on Drive FUSE never leaves a fake-complete marker).
   - Upsert `$RESULTS_DRIVE/master_results_colab.csv` (matching exact `MASTER_CSV_FIELDS` schema in `run_suite.py`).
   - Rebuild `$RESULTS_DRIVE/colab_stageC_results.zip` locally on `/content` and atomically replace onto Drive after **every single run** (double-check: ZERO `.pth*` files inside!).
3. **Optional Lightweight Git Results Push (Only if Git Push Auth Is Configured in Colab)**:
   - Do **NOT** push `.pth*`, `.png`, `.npz`, or `.zip` to GitHub!
   - If desired, create branch `results/colab-stageC` and push ONLY lightweight JSON/CSV artifacts (`summary.json`, `case_metrics.csv`, `summary_metrics.csv`, `summary_by_pair_type.csv`, `summary_by_quality.csv`, `clinical_metrics.json`, `clinical_cases.csv`, `run_meta.json`, `master_results_colab.csv`, `table4_5fold_stats/*`) under `paper_benchmark/results_registry_colab_stageC/` (never overwriting local `master_results.csv`).

---

## 5. Final Verification Checklist (Before Reporting Stage C Done)

Run this checklist once all 35 runs finish:

1. **Completeness**: All **35/35** `exp_id` directories exist under `$RESULTS_DRIVE/` and inside `$RESULTS_DRIVE/colab_stageC_results.zip`.
2. **Per-Run Required Artifacts**: Every `exp_id` contains `summary.json`, `case_metrics.csv`, `summary_metrics.csv`, `summary_by_pair_type.csv`, `summary_by_quality.csv`, `clinical_metrics.json`, `clinical_cases.csv`, `run_meta.json`, `DONE.ok`, `figures/` (`>= 2` PNGs), and `train_logs/` (for all 20 deep runs).
3. **Zero NaNs & Exact 98-Patient Coverage**: Across folds `0..4` per method:
   - Total unique test patients = **98** (`392` test pairs in `case_metrics.csv`, `98` patients in `clinical_cases.csv`).
   - Zero NaN/Inf values in all primary metrics (`dice_after`, `hd95_mm_after`, `assd_mm_after`, `ssim_after`, `lncc_after`, `fold_ratio_heart`, `ice_heart_px`, `es_prop_dice`, `cycle_mean_dice`, `closure_drift_mm`, `ef_mae_mask`).
4. **Zero Stray Checkpoints**: Confirm `find /content/drive/MyDrive/tm4heart_results /content/tm4heart/_tmp_ckpt -name "*.pth*"` returns **0 files**, and `colab_stageC_results.zip` contains **0 `.pth*`** entries.
5. **Run 98-Patient Table 4 Statistical Aggregation & Refresh Zip**:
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
   Print `$R/table4_5fold_stats/table_comparison.md` and run Cell 5 (or `refresh_results_zip_on_drive()`) so `table4_5fold_stats/` is also bundled inside `$R/colab_stageC_results.zip` for one-click download back to local!
