"""
Isolated Single-GPU RTX 3080 Inference Latency & VRAM Benchmark (Stage B2.5, #117)
==================================================================================
Measures apples-to-apples isolated single-GPU RTX 3080 inference latency (ms/pair,
mean ± SD, median, p95, FPS), trainable parameter count (M), and peak PyTorch VRAM
(MiB) for all 11 archived Route B / flagship checkpoints using:
  - warmup = 30, timed = 200 single-pair (1x1x256x256) forward passes
  - strict `torch.cuda.synchronize()` bracketing each pass
  - BOTH BF16 AMP (`torch.amp.autocast("cuda", dtype=torch.bfloat16)` with FP32
    STN/SVF inside models, matching `trainer.py`/`factory.py`) AND pure FP32
  - exact model flags verified from `train_logs/config.json` & checkpoint `model_kwargs`
  - strict `strict=True` state_dict loading

Hard Guards:
  - Forces TEMP/TMP/TORCH_HOME/MPLCONFIGDIR/PIP_CACHE_DIR onto F:\\ (ZERO writes to C:\\).
  - ZERO mutations to `results_registry/` or `master_results.csv`.
  - Output: `paper_benchmark/paper_outputs_routeB/isolated_rtx3080_latency.json`.
"""

from __future__ import annotations

import datetime as dt
import gc
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Hard Disk Guard BEFORE importing torch
for _env_k, _env_v in [
    ("PIP_CACHE_DIR", r"F:\pip_cache"),
    ("TEMP", r"F:\tmp"),
    ("TMP", r"F:\tmp"),
    ("TORCH_HOME", r"F:\torch_cache"),
    ("MPLCONFIGDIR", r"F:\tmp\matplotlib"),
    ("HF_HOME", r"F:\hf_cache"),
]:
    os.environ[_env_k] = _env_v
    os.makedirs(_env_v, exist_ok=True)

import numpy as np
import torch

REPO_ROOT = Path(r"F:\Project\TransMorph\TransMorph4Heart\RaFD\TransMorph2D").resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REGISTRY_ROOT = REPO_ROOT / "paper_benchmark" / "results_registry"
OUT_JSON = REPO_ROOT / "paper_benchmark" / "paper_outputs_routeB" / "isolated_rtx3080_latency.json"

WARMUP_ITERS = 30
TIMED_ITERS = 200
IMG_SIZE = (256, 256)

ARCHIVED_SPECS: List[Dict[str, str]] = [
    {"exp_id": "rb_v01_v31_seed42_ckpt", "display_name": "PhaseCycleDiff v3.1 (Ours)", "kind": "proposed", "ckpt": "checkpoints/ep0020.pth.tar"},
    {"exp_id": "rb_v02_v31_vel_only_sigma25", "display_name": "PhaseCycleDiff v3.1 Vel-Only", "kind": "proposed", "ckpt": "checkpoints/ep0020.pth.tar"},
    {"exp_id": "rb_v04_v31_nocorr", "display_name": "PhaseCycleDiff v3.1 No-Corr", "kind": "proposed", "ckpt": "checkpoints/ep0020.pth.tar"},
    {"exp_id": "s1_proposed_v3_unsup", "display_name": "PhaseCycleDiff v3 (Gate)", "kind": "proposed", "ckpt": "checkpoints/ep0020.pth.tar"},
    {"exp_id": "t2_w07_proposed_v31_weak", "display_name": "PhaseCycleDiff v3.1-W (Weak)", "kind": "proposed", "ckpt": "checkpoints/best_dice.pth.tar"},
    {"exp_id": "rb_b00_lapirn_ckpt", "display_name": "LapIRN-2D", "kind": "deep_baseline", "ckpt": "checkpoints/ep0020.pth.tar"},
    {"exp_id": "rb_b01_lapirn_trans_sg", "display_name": "LapIRN-2D + TransSG", "kind": "deep_baseline", "ckpt": "checkpoints/ep0020.pth.tar"},
    {"exp_id": "rb_b03_corrmlp_2d", "display_name": "CorrMLP-2D", "kind": "deep_baseline", "ckpt": "checkpoints/ep0020.pth.tar"},
    {"exp_id": "rb_b04_corrmlp_trans_sg", "display_name": "CorrMLP-2D + TransSG", "kind": "deep_baseline", "ckpt": "checkpoints/ep0020.pth.tar"},
    {"exp_id": "rb_b05_transmorph_strong", "display_name": "TransMorph-Small", "kind": "tm2d", "ckpt": "checkpoints/ep0020.pth.tar"},
    {"exp_id": "rb_b06_unet_seg_es", "display_name": "UNetSeg2D (Direct Seg)", "kind": "unet_seg", "ckpt": "checkpoints/best_dice.pth.tar"},
]

ADDITIONAL_TABLE1_ARCHS: List[Dict[str, Any]] = [
    {"arch_id": "VoxelMorph2D", "display_name": "VoxelMorph-2D", "kind": "deep_baseline", "model_key": "VoxelMorph2D"},
    {"arch_id": "VoxelMorphDiff2D", "display_name": "VoxelMorph-Diff-2D", "kind": "deep_baseline", "model_key": "VoxelMorphDiff2D"},
    {"arch_id": "TransMorphBSpl2D", "display_name": "TransMorph-BSpl-2D", "kind": "deep_baseline", "model_key": "TransMorphBSpl2D"},
    {"arch_id": "TransMorphDiff-Small", "display_name": "TransMorphDiff-Small", "kind": "tm2d", "backbone": "diff", "model_key": "TransMorphDiff-Small"},
]


def _bench_callable(
    fn: Callable[[], Any],
    device: torch.device,
    use_bf16: bool,
    warmup: int = WARMUP_ITERS,
    iters: int = TIMED_ITERS,
) -> Dict[str, float]:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    base_alloc_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            for _ in range(warmup):
                _ = fn()
        torch.cuda.synchronize(device)

        times_ms: List[float] = []
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            for _ in range(iters):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                _ = fn()
                torch.cuda.synchronize(device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    std_ms = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    med_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "latency_ms_mean": round(mean_ms, 3),
        "latency_ms_std": round(std_ms, 3),
        "latency_ms_median": round(med_ms, 3),
        "latency_ms_p95": round(p95_ms, 3),
        "fps": round(fps, 2),
        "peak_vram_mib": round(peak_alloc_mib, 2),
        "model_vram_mib": round(base_alloc_mib, 2),
        "activation_vram_mib": round(max(peak_alloc_mib - base_alloc_mib, 0.0), 2),
    }


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def profile_archived_model(spec: Dict[str, str], device: torch.device) -> Dict[str, Any]:
    exp_id = spec["exp_id"]
    kind = spec["kind"]
    exp_dir = REGISTRY_ROOT / exp_id
    ckpt_path = exp_dir / spec["ckpt"]
    cfg_path = exp_dir / "train_logs" / "config.json"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing archived checkpoint for {exp_id}: {ckpt_path}")

    cfg = _load_json(cfg_path)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    verified_flags: Dict[str, Any] = {}

    torch.cuda.empty_cache()
    gc.collect()

    x1 = torch.rand((1, 1, IMG_SIZE[0], IMG_SIZE[1]), device=device, dtype=torch.float32)
    x2 = torch.rand((1, 1, IMG_SIZE[0], IMG_SIZE[1]), device=device, dtype=torch.float32)

    if kind == "proposed":
        from tm2d.proposed.speckle_diff import build_proposed_adapter

        model_kwargs = dict(ckpt.get("model_kwargs", {}))
        # Cross-check exact flags against train_logs/config.json
        for k in (
            "use_corr_volume",
            "use_multiscale_pyramid",
            "use_dual_band_gate",
            "use_diffeomorphic_svf",
            "fixed_smooth_sigma",
            "post_smooth_disp",
        ):
            if k in cfg:
                cfg_v = cfg[k]
                if k in model_kwargs and model_kwargs[k] != cfg_v:
                    raise ValueError(f"{exp_id} flag mismatch on {k}: ckpt={model_kwargs[k]} vs config.json={cfg_v}")
                model_kwargs.setdefault(k, cfg_v)
                verified_flags[k] = model_kwargs[k]
            elif k in model_kwargs:
                verified_flags[k] = model_kwargs[k]

        adapter = build_proposed_adapter(img_size=IMG_SIZE, device=device, return_inverse=False, **model_kwargs)
        adapter.model.load_state_dict(ckpt["state_dict"], strict=True)
        adapter.model.eval()
        n_params = int(sum(p.numel() for p in adapter.model.parameters()))
        fn = lambda: adapter.forward(x1, x2)
        bf16_stats = _bench_callable(fn, device=device, use_bf16=True)
        fp32_stats = _bench_callable(fn, device=device, use_bf16=False)
        del adapter

    elif kind == "deep_baseline":
        from tm2d.baselines.factory import build_baseline_system

        model_key = str(cfg.get("model_key", ckpt.get("model_key", "")))
        model_kwargs = dict(cfg.get("model_kwargs", cfg.get("extra_args", {}).get("model_kwargs", {})))
        verified_flags = {"model_key": model_key, "model_kwargs": model_kwargs}
        adapter = build_baseline_system(model_key, img_size=IMG_SIZE, device=device, **model_kwargs)
        adapter.model.load_state_dict(ckpt["state_dict"], strict=True)
        adapter.model.eval()
        n_params = int(sum(p.numel() for p in adapter.model.parameters()))
        fn = lambda: adapter.forward(x1, x2)
        bf16_stats = _bench_callable(fn, device=device, use_bf16=True)
        fp32_stats = _bench_callable(fn, device=device, use_bf16=False)
        del adapter

    elif kind == "tm2d":
        from tm2d.registry import build_registration_system

        backbone = str(cfg.get("backbone", "basic"))
        model_key = str(cfg.get("model_key", "TransMorph-Small"))
        sigma = float(cfg.get("flow_smooth_sigma", 0.0))
        verified_flags = {"backbone": backbone, "model_key": model_key, "flow_smooth_sigma": sigma}
        adapter = build_registration_system(
            backbone=backbone, model_key=model_key, img_size=IMG_SIZE,
            device=device, flow_smooth_sigma=sigma,
        )
        adapter.model.load_state_dict(ckpt["state_dict"], strict=True)
        adapter.model.eval()
        n_params = int(sum(p.numel() for p in adapter.model.parameters()))
        fn = lambda: adapter.forward(x1, x2)
        bf16_stats = _bench_callable(fn, device=device, use_bf16=True)
        fp32_stats = _bench_callable(fn, device=device, use_bf16=False)
        del adapter

    elif kind == "unet_seg":
        from paper_benchmark.run_unet_seg_baseline import UNetSeg2D

        channels = tuple(ckpt.get("channels", (20, 40, 80, 128, 192)))
        num_classes = int(ckpt.get("num_classes", 3))
        verified_flags = {"channels": list(channels), "num_classes": num_classes}
        model = UNetSeg2D(in_channels=1, num_classes=num_classes, channels=channels).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        n_params = int(sum(p.numel() for p in model.parameters()))

        x_pair = torch.cat([x1, x2], dim=0)  # [2, 1, 256, 256]
        fn_1f = lambda: model(x1)
        fn_2f_seq = lambda: (model(x1), model(x2))
        fn_2f_batch = lambda: model(x_pair)

        bf16_1f = _bench_callable(fn_1f, device=device, use_bf16=True)
        fp32_1f = _bench_callable(fn_1f, device=device, use_bf16=False)
        bf16_2f_seq = _bench_callable(fn_2f_seq, device=device, use_bf16=True)
        fp32_2f_seq = _bench_callable(fn_2f_seq, device=device, use_bf16=False)
        bf16_2f_batch = _bench_callable(fn_2f_batch, device=device, use_bf16=True)
        fp32_2f_batch = _bench_callable(fn_2f_batch, device=device, use_bf16=False)
        del model, x_pair

        del ckpt, x1, x2
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "exp_id": exp_id,
            "display_name": spec["display_name"],
            "kind": kind,
            "checkpoint": str(ckpt_path),
            "verified_flags": verified_flags,
            "params": n_params,
            "params_m": round(n_params / 1e6, 4),
            # Primary pair-equivalent (2-frame sequential ED+ES) & explicit single-frame entries
            "unit": "2_frames_sequential_ed_es (see single_frame for per-frame)",
            "latency_ms_mean": bf16_2f_seq["latency_ms_mean"],
            "latency_ms_std": bf16_2f_seq["latency_ms_std"],
            "fps": bf16_2f_seq["fps"],
            "peak_vram_mib": bf16_2f_seq["peak_vram_mib"],
            "fp32_latency_ms_mean": fp32_2f_seq["latency_ms_mean"],
            "fp32_latency_ms_std": fp32_2f_seq["latency_ms_std"],
            "bf16_single_frame": bf16_1f,
            "fp32_single_frame": fp32_1f,
            "bf16_two_frame_seq": bf16_2f_seq,
            "fp32_two_frame_seq": fp32_2f_seq,
            "bf16_two_frame_batched": bf16_2f_batch,
            "fp32_two_frame_batched": fp32_2f_batch,
        }
    else:
        raise ValueError(f"Unknown kind: {kind}")

    del ckpt, x1, x2
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "exp_id": exp_id,
        "display_name": spec["display_name"],
        "kind": kind,
        "checkpoint": str(ckpt_path),
        "verified_flags": verified_flags,
        "params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "unit": "pair_1x1x256x256",
        "latency_ms_mean": bf16_stats["latency_ms_mean"],
        "latency_ms_std": bf16_stats["latency_ms_std"],
        "fps": bf16_stats["fps"],
        "peak_vram_mib": bf16_stats["peak_vram_mib"],
        "fp32_latency_ms_mean": fp32_stats["latency_ms_mean"],
        "fp32_latency_ms_std": fp32_stats["latency_ms_std"],
        "bf16": bf16_stats,
        "fp32": fp32_stats,
    }


def profile_additional_arch(spec: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    gc.collect()
    x1 = torch.rand((1, 1, IMG_SIZE[0], IMG_SIZE[1]), device=device, dtype=torch.float32)
    x2 = torch.rand((1, 1, IMG_SIZE[0], IMG_SIZE[1]), device=device, dtype=torch.float32)

    if spec["kind"] == "deep_baseline":
        from tm2d.baselines.factory import build_baseline_system
        adapter = build_baseline_system(spec["model_key"], img_size=IMG_SIZE, device=device)
    else:
        from tm2d.registry import build_registration_system
        adapter = build_registration_system(
            backbone=spec["backbone"], model_key=spec["model_key"],
            img_size=IMG_SIZE, device=device, flow_smooth_sigma=0.0,
        )
    adapter.model.eval()
    n_params = int(sum(p.numel() for p in adapter.model.parameters()))
    fn = lambda: adapter.forward(x1, x2)
    bf16_stats = _bench_callable(fn, device=device, use_bf16=True)
    fp32_stats = _bench_callable(fn, device=device, use_bf16=False)
    del adapter, x1, x2
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arch_id": spec["arch_id"],
        "display_name": spec["display_name"],
        "params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "latency_ms_mean": bf16_stats["latency_ms_mean"],
        "latency_ms_std": bf16_stats["latency_ms_std"],
        "fps": bf16_stats["fps"],
        "peak_vram_mib": bf16_stats["peak_vram_mib"],
        "fp32_latency_ms_mean": fp32_stats["latency_ms_mean"],
        "fp32_latency_ms_std": fp32_stats["latency_ms_std"],
        "bf16": bf16_stats,
        "fp32": fp32_stats,
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available for RTX 3080 latency profiling!")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False  # deterministic isolated measurement
    gpu_name = torch.cuda.get_device_name(device)
    c_free = round(shutil.disk_usage("C:\\").free / (1024 ** 3), 2)
    f_free = round(shutil.disk_usage("F:\\").free / (1024 ** 3), 2)
    print(f"=== Isolated Single-GPU Latency Benchmark | {gpu_name} | warmup={WARMUP_ITERS}, timed={TIMED_ITERS} ===")
    print(f"Disk before: F:\\ = {f_free:.2f} GB | C:\\ = {c_free:.2f} GB")

    models_out: Dict[str, Any] = {}
    ordered_rows: List[Dict[str, Any]] = []
    for sp in ARCHIVED_SPECS:
        t0 = time.time()
        res = profile_archived_model(sp, device=device)
        models_out[sp["exp_id"]] = res
        ordered_rows.append(res)
        if sp["kind"] == "unet_seg":
            b1 = res["bf16_single_frame"]
            b2 = res["bf16_two_frame_seq"]
            f1 = res["fp32_single_frame"]
            f2 = res["fp32_two_frame_seq"]
            print(
                f"  {sp['exp_id']:28s} | {res['params_m']:6.3f}M | "
                f"BF16 1f={b1['latency_ms_mean']:5.2f}±{b1['latency_ms_std']:4.2f}ms ({b1['fps']:6.1f} FPS), "
                f"2f_seq={b2['latency_ms_mean']:5.2f}±{b2['latency_ms_std']:4.2f}ms | "
                f"FP32 1f={f1['latency_ms_mean']:5.2f}ms, 2f={f2['latency_ms_mean']:5.2f}ms | "
                f"VRAM={b1['peak_vram_mib']:6.1f} MiB ({time.time()-t0:.1f}s)"
            )
        else:
            b = res["bf16"]
            f = res["fp32"]
            print(
                f"  {sp['exp_id']:28s} | {res['params_m']:6.3f}M | "
                f"BF16={b['latency_ms_mean']:6.2f}±{b['latency_ms_std']:5.2f}ms ({b['fps']:6.1f} FPS) | "
                f"FP32={f['latency_ms_mean']:6.2f}±{f['latency_ms_std']:5.2f}ms ({f['fps']:6.1f} FPS) | "
                f"VRAM={b['peak_vram_mib']:6.1f} MiB ({time.time()-t0:.1f}s)"
            )

    print("\n--- Additional Table 1 Deep Architectures (untrained weights, exact architecture timing) ---")
    extra_out: Dict[str, Any] = {}
    for sp in ADDITIONAL_TABLE1_ARCHS:
        res = profile_additional_arch(sp, device=device)
        extra_out[sp["arch_id"]] = res
        b = res["bf16"]
        f = res["fp32"]
        print(
            f"  {sp['arch_id']:28s} | {res['params_m']:6.3f}M | "
            f"BF16={b['latency_ms_mean']:6.2f}±{b['latency_ms_std']:5.2f}ms ({b['fps']:6.1f} FPS) | "
            f"FP32={f['latency_ms_mean']:6.2f}±{f['latency_ms_std']:5.2f}ms ({f['fps']:6.1f} FPS) | "
            f"VRAM={b['peak_vram_mib']:6.1f} MiB"
        )

    c_after = round(shutil.disk_usage("C:\\").free / (1024 ** 3), 2)
    f_after = round(shutil.disk_usage("F:\\").free / (1024 ** 3), 2)
    payload = {
        "benchmark_meta": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "platform": platform.platform(),
            "img_size": list(IMG_SIZE),
            "warmup_iters": WARMUP_ITERS,
            "timed_iters": TIMED_ITERS,
            "isolated_single_gpu": True,
            "primary_precision": "bf16_amp_backbone_fp32_stn_svf",
            "secondary_precision": "fp32",
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "disk_free_gb": {"C": c_after, "F": f_after},
        },
        "models": models_out,
        "ordered_models": ordered_rows,
        "additional_table1_architectures": extra_out,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved isolated RTX 3080 latency JSON -> {OUT_JSON}")
    print(f"Disk after: F:\\ = {f_after:.2f} GB | C:\\ = {c_after:.2f} GB")


if __name__ == "__main__":
    main()
