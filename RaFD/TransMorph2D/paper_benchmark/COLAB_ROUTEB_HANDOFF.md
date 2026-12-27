# Colab G4 / H100 / A100 Handoff — Route B Block 2 + Block 3 (13 Runs)

> **Audience**: Fresh `agy` CLI agent or human operator on **Google Colab G4 (96 GB Blackwell `sm_120`) / H100 / A100 / L4**.
> **Role Split**: Local RTX 3080 finishes Route B **Block 1** (`rb_b00`..`rb_b08`, 80+ existing runs preserved). **Colab owns Route B Block 2 + Block 3 (`rb_v01`..`rb_v13`, exact 13 runs)**!
> **Upload Cost**: Reuse existing `MyDrive/tm4heart_colab_bundle.zip` (~499 MB, TED + CAMUS) and upload **ONLY 27.4 MB** (`CardiacUDC_ext.zip`)!

---

## 1. Blackwell `sm_120` Hardware Guard (RUN FIRST — DO NOT SKIP!)

Colab's **G4 (96 GB Blackwell `sm_120`)** runtime ships a pre-compiled `sm_120`-compatible PyTorch build. **NEVER run `pip install torch` / `torchvision` or downgrade PyTorch** — overwriting the system PyTorch breaks Blackwell CUDA kernels!

Verify GPU + CUDA kernel execution first:
```bash
nvidia-smi
python3 -c "
import torch
x = torch.zeros(1, device='cuda')
props = torch.cuda.get_device_properties(0)
print('torch:', torch.__version__, '| gpu:', props.name, '| vram_gb:', round(props.total_memory/1024**3, 1), '| cc:', f'{props.major}.{props.minor}', '| bf16:', torch.cuda.is_bf16_supported(), '| cuda_ok:', x.item() == 0.0)
"
```
Confirm `cuda_ok: True` and `bf16: True` before proceeding.

---

## 2. Mount Drive, Prepare Data (27.4 MB New Upload) & Clone Branch

### 2.1 Required Files on Google Drive (or `/content/`)
1. **Existing bundle (already on Drive)**: `MyDrive/tm4heart_colab_bundle.zip` (~499 MB, contains `TED_2D_5fold/` + `CAMUS_test/`).
   *(Fallback: if your Drive does not have it yet, upload `F:\Project\TransMorph\colab_package\tm4heart_colab_bundle.zip` to `MyDrive/`.)*
2. **New external dataset (27.40 MB ONLY)**: Upload `F:\Project\TransMorph\CardiacUDC_ext.zip` to `MyDrive/CardiacUDC_ext.zip` (or `/content/CardiacUDC_ext.zip`).

Mount Google Drive in Colab UI (or `from google.colab import drive; drive.mount('/content/drive')`), then run:

```bash
# 1. Clone or update code on branch feat/speckle-cycle-diff-benchmark
if [ ! -d /content/TransMorph4Heart ]; then
  git clone -b feat/speckle-cycle-diff-benchmark https://github.com/ScourgeStorm1/TransMorph4Heart.git /content/TransMorph4Heart
else
  cd /content/TransMorph4Heart && git fetch origin && git checkout feat/speckle-cycle-diff-benchmark && git pull --ff-only
fi

# 2. Unpack TED + CAMUS data + CardiacUDC_ext into /content/tm4heart/data/
mkdir -p /content/tm4heart/data /content/drive/MyDrive/tm4heart_routeB_results
if [ ! -d /content/tm4heart/data/TED/TED_2D_5fold ]; then
  BUNDLE=$( [ -f /content/tm4heart_colab_bundle.zip ] && echo /content/tm4heart_colab_bundle.zip || echo /content/drive/MyDrive/tm4heart_colab_bundle.zip )
  unzip -q -o "$BUNDLE" "data/*" -d /content/tm4heart
fi
if [ ! -d /content/tm4heart/data/CardiacUDC_ext ]; then
  CUDC=$( [ -f /content/CardiacUDC_ext.zip ] && echo /content/CardiacUDC_ext.zip || echo /content/drive/MyDrive/CardiacUDC_ext.zip )
  unzip -q -o "$CUDC" -d /content/tm4heart/data
fi

# 3. Install ONLY lightweight non-torch dependencies (NEVER touch torch!)
python3 -m pip install -q SimpleITK timm ml_collections natsort pytorch-msssim opencv-python-headless
```

---

## 3. Rewrite Linux Manifests, Dry-Run & Smoke Test

```bash
cd /content/TransMorph4Heart/RaFD/TransMorph2D
export PYTHONPATH=/content/TransMorph4Heart/RaFD/TransMorph2D
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

# 1. Rewrite Windows F:\ paths in TED_2D_5fold + CAMUS_test + CardiacUDC_ext JSONLs & materialize canonical/{train,val,test}_pairs.jsonl
python3 paper_benchmark/colab_handoff_routeB/run_colab_routeB.py \
  --work_root /content/tm4heart \
  --drive_dir /content/drive/MyDrive/tm4heart_routeB_results \
  --setup_manifests --setup_only

# 2. Verify exact 13-run plan (Block 2 -> Block 3) without running
python3 paper_benchmark/colab_handoff_routeB/run_colab_routeB.py \
  --work_root /content/tm4heart \
  --drive_dir /content/drive/MyDrive/tm4heart_routeB_results \
  --dry_run

# 3. Quick clinical_eval & BF16 model smoke check
python3 paper_benchmark/clinical_eval.py --mode self_test
python3 -c "
import torch, SimpleITK, cv2, timm
assert hasattr(cv2, 'DISOpticalFlow_create')
from tm2d.proposed.speckle_diff import build_proposed_adapter
dev = torch.device('cuda')
adp = build_proposed_adapter(img_size=(256, 256), device=dev, use_dual_band_gate=False, fixed_smooth_sigma=2.5, post_smooth_disp=True)
m, f = torch.rand(1, 1, 256, 256, device=dev), torch.rand(1, 1, 256, 256, device=dev)
with torch.no_grad(), torch.amp.autocast('cuda', enabled=torch.cuda.is_bf16_supported(), dtype=torch.bfloat16):
    out = adp.forward(m, f)
assert out.disp_px.shape == (1, 2, 256, 256) and out.disp_px.dtype == torch.float32 and torch.isfinite(out.disp_px).all()
print('SMOKE PASS | PhaseCycleDiff v3.1 params:', round(sum(p.numel() for p in adp.model.parameters())/1e6, 3), 'M')
"
```

---

## 4. Launch All 13 Runs (`--max_parallel auto`)

**Locked Scientific Protocol (DO NOT ALTER!)**:
- `epochs=20`, **`batch_size=16`**, `triplet_batch_size=8`, `lr=2e-4` (cosine), `lambda_dice=0.0`, `train_sim_roi="sector"`, `ckpt_select="ep0020.pth.tar"`, `--cache_ram --workers 0`, BF16 backbone + FP32 STN/SVF/losses.
- **GPU-Aware Concurrency (`--max_parallel auto`)**:
  - **G4 (96 GB Blackwell)**: `5` concurrent processes (~47 GB / 96 GB; finishes all 13 runs in **~1.2–1.6h**!)
  - **H100 / A100-80GB**: `4` concurrent processes
  - **A100-40GB**: `3` concurrent processes
  - **L4 (24 GB)**: `2` | **T4 (16 GB)**: `1`
  - Auto-retries once serially (`max_parallel=1`) if any worker ever hits CUDA OOM!
- **All 7 Evals Run BEFORE Pruning** per `exp_id`:
  1. TED Test (`summary.json`, `case_metrics.csv` [64 rows], `summary_by_pair_type.csv`, `summary_by_quality.csv`, `>=4` PNGs)
  2. Clinical Cycles (`clinical_metrics.json`, `clinical_cases.csv` [16 pts])
  3. Speckle Stress (`stress_test.json`)
  4. CAMUS 4CH (`camus_4ch/camus_4c_summary.json`, `camus_4c_cases.csv` [200 pairs])
  5. CAMUS 2CH (`camus_2ch/camus_4c_summary.json`, `camus_4c_cases.csv` [200 pairs])
  6. CardiacUDC China Multi-Center (`cardiacudc_eval/cardiacudc_metrics.json`, `cardiacudc_cases.csv` [568 pairs / 284 videos])
  7. 4-Dir Topology & Analytic Inverse (`topo_audit/topo_audit.json`, `topo_audit_cases.csv` [64 pairs])

### Complete 13-Run Matrix (Block 2 First → Block 3 Second)

| # | `exp_id` | Block | Key Override vs. v3.1 Base (`sigma=2.5, post_smooth=True, SVF=True, MIND+SSIM+LNCC, trans=0.5, SG=True`) | Seed | Keep `ep0020.pth.tar`? |
|---:|---|---:|---|---:|:---:|
| 1 | `rb_v01_v31_seed42_ckpt` | 2 | Full promoted v3.1 | 42 | **KEEP** |
| 2 | `rb_v02_v31_vel_only_sigma25` | 2 | `post_smooth_disp=False` (vel-only analytic inv) | 42 | **KEEP** |
| 3 | `rb_v03_v31_raw_ssim` | 2 | `sim_loss=ssim, despeckle_sim_sigma=0.0` | 42 | Prune |
| 4 | `rb_v04_v31_nocorr` | 2 | `use_corr_volume=False` | 42 | **KEEP** |
| 5 | `rb_v05_v31_notrans` | 3 | `lambda_trans=0.0, --no_auto_mine_triplets` | 42 | Prune |
| 6 | `rb_v06_v31_extra_pairs_matched` | 3 | `triplet_mode=extra_pairs_only` | 42 | Prune |
| 7 | `rb_v07_v31_ema_teacher` | 3 | `ema_teacher_decay=0.99` (Xiao 2026 EMA) | 42 | Prune |
| 8 | `rb_v08_v31_nodetach` | 3 | `detach_short=False` | 42 | Prune |
| 9 | `rb_v09_v31_nosvf` | 3 | `use_diffeomorphic_svf=False` | 42 | Prune |
| 10 | `rb_v10_v31_sigma10` | 3 | `fixed_smooth_sigma=1.0` | 42 | Prune |
| 11 | `rb_v11_v31_sigma35` | 3 | `fixed_smooth_sigma=3.5` | 42 | Prune |
| 12 | `rb_v12_v31_seed123` | 3 | Full v3.1 (multi-seed) | 123 | Prune |
| 13 | `rb_v13_v31_seed2025` | 3 | Full v3.1 (multi-seed) | 2025 | Prune |

### Run Command (Crash-Safe & Auto-Resumable)
```bash
cd /content/TransMorph4Heart/RaFD/TransMorph2D
export PYTHONPATH=/content/TransMorph4Heart/RaFD/TransMorph2D
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

python3 -u paper_benchmark/colab_handoff_routeB/run_colab_routeB.py \
  --work_root /content/tm4heart \
  --drive_dir /content/drive/MyDrive/tm4heart_routeB_results \
  --max_parallel auto
```
- If Colab disconnects mid-run, reconnect, re-run Section 2 & 3, and re-run the exact same command above — every completed `exp_id` on Drive (`DONE.ok` + all 7 JSONs) is automatically skipped!
- Each completed run is mirrored immediately to `/content/drive/MyDrive/tm4heart_routeB_results/<exp_id>/` (with `summary.json` & `DONE.ok` written strictly last) and upserted into `master_results_routeB_colab.csv`.
- Note on latency: runs executed with `max_parallel > 1` record `"latency_profiled_isolated": false`; the 3 archived checkpoints (`rb_v01`, `rb_v02`, `rb_v04`) allow clean isolated RTX 3080 latency profiling back locally after merge!

---

## 5. Final Verification, Disconnect Runtime & Local Merge-Back

1. When all **13/13** runs finish, `run_colab_routeB.py` automatically packs and CRC-verifies:
   `/content/drive/MyDrive/tm4heart_routeB_results/colab_routeB_13runs_results.zip`
   (containing all 13 verified directories + exact **3** archived `ep0020.pth.tar` checkpoints + `master_results_routeB_colab.csv`).
2. **DISCONNECT & DELETE THE COLAB RUNTIME IMMEDIATELY** once you see the `ALL 13/13 ROUTE B BLOCK 2+3 RUNS COMPLETE` banner so **ZERO Compute Units** burn idle!
3. Download `colab_routeB_13runs_results.zip` locally to `F:\Project\TransMorph\colab_package\colab_routeB_13runs_results.zip` and run the safe merge-back validator on Windows:
   ```powershell
   $env:TEMP="F:\tmp"; $env:TMP="F:\tmp"
   cd F:\Project\TransMorph\TransMorph4Heart\RaFD\TransMorph2D
   # Dry-run audit first (zero writes)
   F:\conda_envs\312base\python.exe paper_benchmark\colab_handoff_routeB\merge_routeB_colab_results.py `
     --source F:\Project\TransMorph\colab_package\colab_routeB_13runs_results.zip --dry_run
   # Live merge into paper_benchmark/results_registry/ + atomic master_results.csv upsert
   F:\conda_envs\312base\python.exe paper_benchmark\colab_handoff_routeB\merge_routeB_colab_results.py `
     --source F:\Project\TransMorph\colab_package\colab_routeB_13runs_results.zip
   ```
