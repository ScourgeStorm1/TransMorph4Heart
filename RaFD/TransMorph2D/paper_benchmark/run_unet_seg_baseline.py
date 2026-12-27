"""Direct 2D Frame Segmentation Baseline (`UNetSeg2D`) for Route B Clinical & Zero-Shot Comparison.

Purpose (peer-review Route B clinical comparator):
  Compares direct independent per-frame 2D segmentation (no ED mask required at test time,
  trained supervised on the exact same 68 canonical TED Train patients) against unsupervised
  and weakly-supervised registration methods on:
    1. TED Canonical Test (N=16 patients): ED, ES, MID, & full-cycle LV/Myo Dice/HD95/ASSD,
       plus direct segmentation Single-Plane 4CH Area-Length EF vs GT-mask AND vs `info.cfg`,
       and FAC / Endocardial Perimeter Strain.
    2. External CAMUS 4CH (N=100) & unseen 2CH (N=100): LV/Myo Dice, HD95, ASSD, EF vs GT,
       and explicit logging of `LA = N/A (unannotated class)` demonstrating why registration
       remains indispensable for unseen anatomical structures.
    3. Multi-center External CardiacUDC (Site G & Site R, when available): LV Dice, LV FAC MAE,
       and explicit logging of `LA / RA / RV = N/A (unannotated classes)`.

Usage:
  # Full train + evaluate on TED, CAMUS 4CH/2CH, and CardiacUDC (if present):
  F:\\conda_envs\\312base\\python.exe paper_benchmark/run_unet_seg_baseline.py --mode train_eval

  # Re-evaluate existing checkpoint (e.g. after CardiacUDC_ext is generated):
  F:\\conda_envs\\312base\\python.exe paper_benchmark/run_unet_seg_baseline.py --mode eval
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Hard Disk Guard: force all temp/cache paths onto F:\ (zero writes to C:\)
for _k, _v in [
    ("TEMP", r"F:\tmp"),
    ("TMP", r"F:\tmp"),
    ("PIP_CACHE_DIR", r"F:\pip_cache"),
    ("TORCH_HOME", r"F:\torch_cache"),
    ("MPLCONFIGDIR", r"F:\tmp\mpl"),
]:
    os.environ[_k] = _v
    Path(_v).mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_2D = Path(__file__).resolve().parents[1]
if str(REPO_2D) not in sys.path:
    sys.path.insert(0, str(REPO_2D))

from tm2d.coords import seg_to_onehot
from tm2d.data import load_items, npzload
from tm2d.io_utils import (
    TeeLogger,
    adjust_learning_rate,
    ensure_dir,
    save_best_checkpoint,
    set_seed,
    write_json,
)
from tm2d.losses import soft_dice_loss
from tm2d.metrics import seg_metrics_multiclass
from paper_benchmark.clinical_eval import (
    compute_agreement_stats,
    compute_ef_and_strain,
    compute_lv_geometry_4ch,
)


# =============================================================================
# 1. Clean 2D ResUNet Segmentation Backbone (~2.0M params, InstanceNorm, 4 stages)
# =============================================================================
class _SegResBlock2d(nn.Module):
    """Residual 2D conv block with InstanceNorm2d + LeakyReLU(0.2)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_ch, affine=True)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.InstanceNorm2d(out_ch, affine=True),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class UNetSeg2D(nn.Module):
    """4-stage 2D ResUNet for direct frame-wise echocardiography segmentation.

    Default `channels=(20, 40, 80, 128, 192)` has ~2.0M trainable parameters
    (4 downsampling + 4 upsampling stages with InstanceNorm2d).
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        channels: Sequence[int] = (20, 40, 80, 128, 192),
    ):
        super().__init__()
        if len(channels) != 5:
            raise ValueError(f"Expected 5 channel widths (4 stages + bottleneck), got {channels}")
        c0, c1, c2, c3, c4 = [int(c) for c in channels]
        self.num_classes = int(num_classes)

        # Encoder (4 downsampling transitions: 256 -> 128 -> 64 -> 32 -> 16)
        self.enc0 = _SegResBlock2d(in_channels, c0)
        self.down1 = nn.Conv2d(c0, c0, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc1 = _SegResBlock2d(c0, c1)
        self.down2 = nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = _SegResBlock2d(c1, c2)
        self.down3 = nn.Conv2d(c2, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc3 = _SegResBlock2d(c2, c3)
        self.down4 = nn.Conv2d(c3, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.bottleneck = _SegResBlock2d(c3, c4)

        # Decoder (4 upsampling stages with skip connections)
        self.dec3 = _SegResBlock2d(c4 + c3, c3)
        self.dec2 = _SegResBlock2d(c3 + c2, c2)
        self.dec1 = _SegResBlock2d(c2 + c1, c1)
        self.dec0 = _SegResBlock2d(c1 + c0, c0)

        self.head = nn.Conv2d(c0, self.num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.enc0(x)
        s1 = self.enc1(self.down1(s0))
        s2 = self.enc2(self.down2(s1))
        s3 = self.enc3(self.down3(s2))
        b = self.bottleneck(self.down4(s3))

        d3 = self.dec3(torch.cat([F.interpolate(b, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        d0 = self.dec0(torch.cat([F.interpolate(d1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        return self.head(d0)


# =============================================================================
# 2. Spatially-Consistent Single-Frame Augmentation (Matched to EchoAugment2D)
# =============================================================================
class EchoSingleFrameAugment2D:
    """Single-frame counterpart of `tm2d.data.EchoAugment2D` with identical hyperparameters."""

    def __init__(
        self,
        hflip_prob: float = 0.5,
        affine_prob: float = 0.7,
        max_rot_deg: float = 12.0,
        scale_range: Tuple[float, float] = (0.90, 1.10),
        max_shift_frac: float = 0.06,
        intensity_prob: float = 0.5,
        gamma_range: Tuple[float, float] = (0.85, 1.15),
        contrast_range: Tuple[float, float] = (0.90, 1.10),
    ):
        self.hflip_prob = float(hflip_prob)
        self.affine_prob = float(affine_prob)
        self.max_rot_deg = float(max_rot_deg)
        self.scale_range = scale_range
        self.max_shift_frac = float(max_shift_frac)
        self.intensity_prob = float(intensity_prob)
        self.gamma_range = gamma_range
        self.contrast_range = contrast_range

    def __call__(self, img_f32: np.ndarray, seg_i16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(np.ascontiguousarray(img_f32, dtype=np.float32))[None, None]
        s = torch.from_numpy(np.ascontiguousarray(seg_i16, dtype=np.float32))[None, None]

        if random.random() < self.hflip_prob:
            x = torch.flip(x, dims=[-1])
            s = torch.flip(s, dims=[-1])

        if random.random() < self.affine_prob:
            angle = np.deg2rad(random.uniform(-self.max_rot_deg, self.max_rot_deg))
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            tx = random.uniform(-self.max_shift_frac, self.max_shift_frac) * 2.0
            ty = random.uniform(-self.max_shift_frac, self.max_shift_frac) * 2.0
            ca, sa = float(np.cos(angle)) / scale, float(np.sin(angle)) / scale
            theta = torch.tensor([[[ca, -sa, tx], [sa, ca, ty]]], dtype=torch.float32)
            grid = F.affine_grid(theta, x.size(), align_corners=True)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            s = F.grid_sample(s, grid, mode="nearest", padding_mode="zeros", align_corners=True)

        if random.random() < self.intensity_prob:
            gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
            contrast = random.uniform(self.contrast_range[0], self.contrast_range[1])
            mask = x > 1e-6
            if mask.any():
                vals = x[mask].clamp(1e-6, 1.0)
                x[mask] = (vals.pow(gamma) * contrast).clamp(0.0, 1.0)

        return x[0, 0].numpy().astype(np.float32), np.rint(s[0, 0].numpy()).astype(np.int64)


# =============================================================================
# 3. Deduplicated Frame Dataset Extractor (Strictly Matching Canonical Split)
# =============================================================================
def extract_unique_frames_from_pairs(pair_manifest: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Extract every unique `(patient_id, frame_idx)` from a `*_pairs.jsonl` manifest.

    Caches compact uint8 images and uint8 masks in RAM for zero-I/O training.
    """
    items = load_items(pair_manifest)
    seen: Dict[Tuple[str, int], Dict[str, Any]] = {}
    patient_ids = set()

    for it in items:
        moving, fixed, m_seg, f_seg, meta = npzload(it["npz_path"], fallback_meta=it)
        if m_seg is None or f_seg is None:
            continue
        pid = str(meta["patient_id"])
        patient_ids.add(pid)
        sp = meta["spacing"]
        has_sp = bool(meta["has_spacing"])
        qual = str(meta.get("image_quality", "unknown"))

        for img, seg, fidx, lbl in (
            (moving, m_seg, int(meta["src_idx"]), str(meta.get("src", "unknown"))),
            (fixed, f_seg, int(meta["tgt_idx"]), str(meta.get("tgt", "unknown"))),
        ):
            key = (pid, fidx)
            if key not in seen:
                seen[key] = {
                    "patient_id": pid,
                    "frame_idx": fidx,
                    "phase_label": lbl,
                    "image_quality": qual,
                    "spacing": sp,
                    "has_spacing": has_sp,
                    "img_u8": np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8),
                    "seg_u8": np.clip(seg, 0, 255).astype(np.uint8),
                }

    ordered = [seen[k] for k in sorted(seen.keys())]
    return ordered, sorted(patient_ids)


class UniqueEchoFrameDataset(Dataset):
    """In-memory uint8 dataset of unique 2D echo frames `(img [1,H,W], seg [H,W])`."""

    def __init__(self, records: Sequence[Dict[str, Any]], augment: Optional[EchoSingleFrameAugment2D] = None):
        self.records = list(records)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img = rec["img_u8"].astype(np.float32) * (1.0 / 255.0)
        seg = rec["seg_u8"].astype(np.int64)
        if self.augment is not None:
            img, seg = self.augment(img, seg)
        img_t = torch.from_numpy(np.ascontiguousarray(img[None, ...], dtype=np.float32))
        seg_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.int64))
        return img_t, seg_t


# =============================================================================
# 4. Training Loop (CE + Soft Dice, AdamW cosine, BF16 autocast + FP32 loss)
# =============================================================================
def _eval_seg_records(
    model: nn.Module,
    records: Sequence[Dict[str, Any]],
    device: torch.device,
    num_classes: int = 3,
    compute_surface: bool = False,
) -> Dict[str, float]:
    model.eval()
    dices, d_lv, d_myo, hd95s, assds = [], [], [], [], []
    with torch.no_grad():
        for rec in records:
            img = torch.from_numpy((rec["img_u8"].astype(np.float32) / 255.0)[None, None]).to(device)
            gt = torch.from_numpy(rec["seg_u8"].astype(np.int64)[None, None]).to(device)
            logits = model(img)
            pred = logits.argmax(dim=1, keepdim=True).long()
            sp = tuple(float(v) for v in rec["spacing"][:2]) if rec.get("has_spacing") else None
            sm = seg_metrics_multiclass(pred, gt, num_classes=num_classes, spacing_hw=sp, compute_surface=compute_surface)
            dices.append(sm["dice"])
            d_lv.append(sm["per_class_dice"].get(1, float("nan")))
            d_myo.append(sm["per_class_dice"].get(2, float("nan")))
            if compute_surface:
                hd95s.append(sm["hd95_mm"])
                assds.append(sm["assd_mm"])
    return {
        "dice": float(np.nanmean(dices)) if dices else float("nan"),
        "dice_lv": float(np.nanmean(d_lv)) if d_lv else float("nan"),
        "dice_myo": float(np.nanmean(d_myo)) if d_myo else float("nan"),
        "hd95_mm": float(np.nanmean(hd95s)) if hd95s else float("nan"),
        "assd_mm": float(np.nanmean(assds)) if assds else float("nan"),
        "n_frames": len(records),
    }


def train_unet_seg(
    train_manifest: str,
    val_manifest: str,
    test_manifest: Optional[str],
    out_dir: Path,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 2e-4,
    weight_decay: float = 1e-5,
    seed: int = 42,
    aug: bool = True,
    amp: bool = True,
    device: Optional[torch.device] = None,
    channels: Sequence[int] = (20, 40, 80, 128, 192),
) -> Tuple[Path, Dict[str, Any]]:
    """Train UNetSeg2D on unique canonical training frames and save `best_dice.pth.tar`."""
    ensure_dir(str(out_dir))
    ckpt_dir = out_dir / "checkpoints"
    ensure_dir(str(ckpt_dir))

    set_seed(seed, deterministic=False)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_load = time.time()
    train_recs, train_pids = extract_unique_frames_from_pairs(train_manifest)
    val_recs, val_pids = extract_unique_frames_from_pairs(val_manifest)
    assert set(train_pids).isdisjoint(set(val_pids)), "Train/Val patient leakage detected!"
    if test_manifest and Path(test_manifest).exists():
        _, test_pids = extract_unique_frames_from_pairs(test_manifest)
        assert set(train_pids).isdisjoint(set(test_pids)), "Train/Test patient leakage detected!"
        assert set(val_pids).isdisjoint(set(test_pids)), "Val/Test patient leakage detected!"

    print(
        f"[UNetSeg2D] Extracted unique frames in {time.time() - t_load:.1f}s | "
        f"Train: {len(train_recs)} frames ({len(train_pids)} patients) | "
        f"Val: {len(val_recs)} frames ({len(val_pids)} patients) | Zero leakage verified."
    )

    train_ds = UniqueEchoFrameDataset(train_recs, augment=(EchoSingleFrameAugment2D() if aug else None))
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) >= batch_size),
    )

    model = UNetSeg2D(in_channels=1, num_classes=3, channels=channels).to(device)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(f"[UNetSeg2D] Params={n_params:,} ({n_params / 1e6:.4f}M) | Device={device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ce_loss_fn = nn.CrossEntropyLoss()

    use_amp = bool(amp and device.type == "cuda")
    use_bf16 = bool(use_amp and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(use_amp and not use_bf16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history: List[Dict[str, Any]] = []
    best_dice = -1.0
    best_epoch = 0
    t_train0 = time.time()

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        cur_lr = adjust_learning_rate(optimizer, epoch, epochs, lr, schedule="cosine")
        loss_sum, ce_sum, dice_sum, n_seen = 0.0, 0.0, 0.0, 0

        for imgs, segs in train_loader:
            imgs = imgs.to(device, non_blocking=True).float()
            segs = segs.to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(imgs)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                logits_f = logits.float()
                loss_ce = ce_loss_fn(logits_f, segs)
                probs = F.softmax(logits_f, dim=1)
                loss_dice = soft_dice_loss(probs, seg_to_onehot(segs, num_classes=3), exclude_background=True)
                loss = loss_ce + loss_dice

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            bsz = imgs.size(0)
            loss_sum += float(loss.item()) * bsz
            ce_sum += float(loss_ce.item()) * bsz
            dice_sum += float(loss_dice.item()) * bsz
            n_seen += bsz

        val_m = _eval_seg_records(model, val_recs, device, num_classes=3, compute_surface=False)
        ep_sec = time.time() - t_ep
        row = {
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss": loss_sum / max(n_seen, 1),
            "train_ce": ce_sum / max(n_seen, 1),
            "train_dice_loss": dice_sum / max(n_seen, 1),
            "val_dice": val_m["dice"],
            "val_dice_lv": val_m["dice_lv"],
            "val_dice_myo": val_m["dice_myo"],
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)
        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] ({ep_sec:.1f}s) "
            f"loss={row['train_loss']:.4f} (ce={row['train_ce']:.4f}, dice={row['train_dice_loss']:.4f}) | "
            f"Val Dice={val_m['dice']:.4f} (LV={val_m['dice_lv']:.4f}, Myo={val_m['dice_myo']:.4f}) | lr={cur_lr:.2e}"
        )

        if np.isfinite(val_m["dice"]) and val_m["dice"] > best_dice:
            best_dice = val_m["dice"]
            best_epoch = epoch
            save_best_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "channels": list(channels),
                    "num_classes": 3,
                    "best_val_dice": best_dice,
                    "seed": seed,
                    "params": n_params,
                },
                str(ckpt_dir),
                "best_dice.pth.tar",
            )

    train_sec = round(time.time() - t_train0, 2)
    pd.DataFrame(history).to_csv(out_dir / "train_metrics.csv", index=False)
    train_meta = {
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "n_train_patients": len(train_pids),
        "n_train_frames": len(train_recs),
        "n_val_patients": len(val_pids),
        "n_val_frames": len(val_recs),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "aug": aug,
        "channels": list(channels),
        "params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "best_epoch": best_epoch,
        "best_val_dice": round(best_dice, 6),
        "train_sec": train_sec,
    }
    write_json(str(out_dir / "train_config.json"), train_meta)
    return ckpt_dir / "best_dice.pth.tar", train_meta


# =============================================================================
# 5. Evaluation Engines: TED Cycles/EF, CAMUS 4CH/2CH, and CardiacUDC Multi-Center
# =============================================================================
@torch.no_grad()
def _profile_seg_latency(model: nn.Module, device: torch.device, n_warmup: int = 10, n_runs: int = 40) -> Tuple[float, float]:
    model.eval()
    x = torch.rand((1, 1, 256, 256), device=device, dtype=torch.float32)
    for _ in range(n_warmup):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times_ms)), float(np.std(times_ms))


@torch.no_grad()
def evaluate_ted_direct_seg(
    model: nn.Module,
    cycles_manifest: Path,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """Evaluate direct UNetSeg2D on TED Canonical Test cycles (ED, ES, MID, full-cycle, and EF)."""
    model.eval()
    cycle_items = [json.loads(line) for line in open(cycles_manifest, "r", encoding="utf-8") if line.strip()]
    case_rows: List[Dict[str, Any]] = []

    for item in cycle_items:
        pid = str(item["patient_id"])
        quality = str(item.get("image_quality", "unknown"))
        ef_cfg = float(item.get("ef_gt_cfg", float("nan")))

        with np.load(item["seq_npz_path"], allow_pickle=True) as data:
            imgs_u8 = data["images"]
            segs_u8 = data["segs"]
            sp = data["spacing"].astype(np.float32).reshape(-1)
            spacing_hw = (float(sp[0]), float(sp[1]))
            ed_idx = int(data["ed_idx"])
            es_idx = int(data["es_idx"])
            mid_idx = int(data["mid_idx"]) if "mid_idx" in data.files else int((ed_idx + es_idx) // 2)
            T = int(imgs_u8.shape[0])

        # Batch-infer all T frames of this cardiac cycle
        seq_t = torch.from_numpy((imgs_u8.astype(np.float32) / 255.0)[:, None, :, :]).to(device)
        preds_np = model(seq_t).argmax(dim=1).detach().cpu().numpy().astype(np.int32)  # [T, H, W]

        def _score_frame(fidx: int, surf: bool = True) -> Dict[str, Any]:
            pt = torch.from_numpy(preds_np[fidx][None, None]).long()
            gt = torch.from_numpy(segs_u8[fidx].astype(np.int64)[None, None]).long()
            return seg_metrics_multiclass(pt, gt, num_classes=3, spacing_hw=spacing_hw, compute_surface=surf)

        sm_ed = _score_frame(ed_idx, surf=True)
        sm_es = _score_frame(es_idx, surf=True)
        sm_mid = _score_frame(mid_idx, surf=True)
        cycle_dices = [_score_frame(t, surf=False)["dice"] for t in range(T)]

        gt_ed_geom = compute_lv_geometry_4ch(segs_u8[ed_idx].astype(np.int32), spacing_hw)
        gt_es_geom = compute_lv_geometry_4ch(segs_u8[es_idx].astype(np.int32), spacing_hw)
        pred_ed_geom = compute_lv_geometry_4ch(preds_np[ed_idx], spacing_hw)
        pred_es_geom = compute_lv_geometry_4ch(preds_np[es_idx], spacing_hw)

        gt_func = compute_ef_and_strain(gt_ed_geom, gt_es_geom)
        seg_both_func = compute_ef_and_strain(pred_ed_geom, pred_es_geom)
        seg_es_only_func = compute_ef_and_strain(gt_ed_geom, pred_es_geom)

        case_rows.append({
            "patient_id": pid,
            "image_quality": quality,
            "num_frames": T,
            "dH_mm": spacing_hw[0],
            "dW_mm": spacing_hw[1],
            "ed_dice": sm_ed["dice"],
            "ed_dice_lv": sm_ed["per_class_dice"].get(1, float("nan")),
            "ed_dice_myo": sm_ed["per_class_dice"].get(2, float("nan")),
            "ed_hd95_mm": sm_ed["hd95_mm"],
            "ed_assd_mm": sm_ed["assd_mm"],
            "es_dice": sm_es["dice"],
            "es_dice_lv": sm_es["per_class_dice"].get(1, float("nan")),
            "es_dice_myo": sm_es["per_class_dice"].get(2, float("nan")),
            "es_hd95_mm": sm_es["hd95_mm"],
            "es_assd_mm": sm_es["assd_mm"],
            "mid_dice": sm_mid["dice"],
            "ed_es_mean_dice": 0.5 * (sm_ed["dice"] + sm_es["dice"]),
            "cycle_mean_dice": float(np.nanmean(cycle_dices)),
            "ef_gt_cfg": ef_cfg,
            "ef_gt_mask": gt_func["ef_pct"],
            "ef_pred_direct_seg": seg_both_func["ef_pct"],
            "ef_pred_gt_ed_seg_es": seg_es_only_func["ef_pct"],
            "fac_gt_mask": gt_func["fac_pct"],
            "fac_pred_direct_seg": seg_both_func["fac_pct"],
            "peri_strain_gt_mask": gt_func["peri_strain_pct"],
            "peri_strain_pred_direct_seg": seg_both_func["peri_strain_pct"],
        })

    df = pd.DataFrame(case_rows)
    df.to_csv(out_dir / "ted_cases.csv", index=False)

    def _ms(col: str) -> Dict[str, float]:
        vals = df[col].dropna().to_numpy(dtype=np.float64)
        return {"mean": float(vals.mean()) if vals.size else float("nan"), "std": float(vals.std(ddof=0)) if vals.size else float("nan")}

    summary = {
        "cycles_manifest": str(cycles_manifest),
        "num_patients": int(len(df)),
        "ed": {
            "dice": _ms("ed_dice"), "dice_lv": _ms("ed_dice_lv"), "dice_myo": _ms("ed_dice_myo"),
            "hd95_mm": _ms("ed_hd95_mm"), "assd_mm": _ms("ed_assd_mm"),
        },
        "es": {
            "dice": _ms("es_dice"), "dice_lv": _ms("es_dice_lv"), "dice_myo": _ms("es_dice_myo"),
            "hd95_mm": _ms("es_hd95_mm"), "assd_mm": _ms("es_assd_mm"),
        },
        "mid_dice": _ms("mid_dice"),
        "ed_es_mean_dice": _ms("ed_es_mean_dice"),
        "cycle_mean_dice": _ms("cycle_mean_dice"),
        "ef_direct_seg_vs_gt_mask": compute_agreement_stats(df["ef_gt_mask"].to_numpy(), df["ef_pred_direct_seg"].to_numpy()),
        "ef_direct_seg_vs_cfg": compute_agreement_stats(df["ef_gt_cfg"].to_numpy(), df["ef_pred_direct_seg"].to_numpy()),
        "ef_gt_ed_seg_es_vs_gt_mask": compute_agreement_stats(df["ef_gt_mask"].to_numpy(), df["ef_pred_gt_ed_seg_es"].to_numpy()),
        "fac_direct_seg_vs_gt_mask": compute_agreement_stats(df["fac_gt_mask"].to_numpy(), df["fac_pred_direct_seg"].to_numpy()),
        "peri_strain_direct_seg_vs_gt_mask": compute_agreement_stats(df["peri_strain_gt_mask"].to_numpy(), df["peri_strain_pred_direct_seg"].to_numpy()),
    }
    write_json(str(out_dir / "ted_metrics.json"), summary)
    return summary


@torch.no_grad()
def evaluate_camus_direct_seg(
    model: nn.Module,
    manifest_path: Path,
    device: torch.device,
    out_dir: Path,
    tag: str,
) -> Dict[str, Any]:
    """Evaluate direct UNetSeg2D on CAMUS 4CH or unseen 2CH (explicitly marking LA = N/A)."""
    model.eval()
    recs, pids = extract_unique_frames_from_pairs(str(manifest_path))
    rows: List[Dict[str, Any]] = []

    for rec in recs:
        img = torch.from_numpy((rec["img_u8"].astype(np.float32) / 255.0)[None, None]).to(device)
        gt = torch.from_numpy(rec["seg_u8"].astype(np.int64)[None, None]).to(device)
        pred = model(img).argmax(dim=1, keepdim=True).long()
        sp = tuple(float(v) for v in rec["spacing"][:2]) if rec.get("has_spacing") else None
        sm = seg_metrics_multiclass(pred, gt, num_classes=3, spacing_hw=sp, compute_surface=True)
        rows.append({
            "patient_id": rec["patient_id"],
            "frame_idx": rec["frame_idx"],
            "phase_label": rec["phase_label"],
            "image_quality": rec["image_quality"],
            "dice_lv_myo": sm["dice"],
            "dice_lv": sm["per_class_dice"].get(1, float("nan")),
            "dice_myo": sm["per_class_dice"].get(2, float("nan")),
            "dice_la": float("nan"),
            "hd95_mm": sm["hd95_mm"],
            "assd_mm": sm["assd_mm"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{tag}_cases.csv", index=False)

    def _ms(col: str) -> Dict[str, float]:
        vals = df[col].dropna().to_numpy(dtype=np.float64)
        return {"mean": float(vals.mean()) if vals.size else float("nan"), "std": float(vals.std(ddof=0)) if vals.size else float("nan")}

    summary = {
        "manifest": str(manifest_path),
        "num_patients": len(pids),
        "num_frames": len(rows),
        "dice_lv_myo": _ms("dice_lv_myo"),
        "dice_lv": _ms("dice_lv"),
        "dice_myo": _ms("dice_myo"),
        "dice_la": None,
        "la_status": "N/A (unannotated class — 3-class direct segmentation cannot predict unseen LA anatomy)",
        "hd95_mm": _ms("hd95_mm"),
        "assd_mm": _ms("assd_mm"),
    }
    write_json(str(out_dir / f"{tag}_metrics.json"), summary)
    return summary


@torch.no_grad()
def evaluate_cardiacudc_direct_seg(
    model: nn.Module,
    manifest_path: Path,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """Evaluate direct UNetSeg2D on external multi-center CardiacUDC (Site G & Site R).

    Evaluates LV Dice (label=1) and LV FAC MAE vs GT; explicitly logs LA/RA/RV as N/A.
    """
    model.eval()
    items = load_items(str(manifest_path))
    by_video_frame: Dict[Tuple[str, int], Dict[str, Any]] = {}
    video_pairs: Dict[str, Dict[str, Any]] = {}

    for it in items:
        with np.load(it["npz_path"], allow_pickle=True) as d:
            mov = d["moving"].astype(np.float32)
            fix = d["fixed"].astype(np.float32)
            m_seg = d["moving_seg_5c"] if "moving_seg_5c" in d.files else d["moving_seg"]
            f_seg = d["fixed_seg_5c"] if "fixed_seg_5c" in d.files else d["fixed_seg"]
        vid = str(it.get("video_id", it.get("patient_id", os.path.basename(it["npz_path"]))))
        site = str(it.get("site", "unknown"))
        gid = str(it.get("group_id", vid))
        src_idx = int(it.get("src_idx", it.get("ed_idx", 0)))
        tgt_idx = int(it.get("tgt_idx", it.get("es_idx", 1)))
        ptype = str(it.get("pair_type", "ed_to_es"))

        for img, seg, fidx in ((mov, m_seg, src_idx), (fix, f_seg, tgt_idx)):
            key = (vid, fidx)
            if key not in by_video_frame:
                by_video_frame[key] = {
                    "video_id": vid, "group_id": gid, "site": site,
                    "frame_idx": fidx, "img": img, "gt_lv": (seg == 1).astype(np.int64),
                }
        if ptype == "ed_to_es" and vid not in video_pairs:
            video_pairs[vid] = {"site": site, "group_id": gid, "ed_idx": src_idx, "es_idx": tgt_idx}

    pred_lv_cache: Dict[Tuple[str, int], np.ndarray] = {}
    frame_rows: List[Dict[str, Any]] = []
    for key in sorted(by_video_frame.keys()):
        rec = by_video_frame[key]
        img_t = torch.from_numpy(rec["img"][None, None].astype(np.float32)).to(device)
        pred_cls = model(img_t).argmax(dim=1)[0].detach().cpu().numpy()
        pred_lv = (pred_cls == 1).astype(np.int64)
        pred_lv_cache[key] = pred_lv

        inter = int(((pred_lv == 1) & (rec["gt_lv"] == 1)).sum())
        denom = int((pred_lv == 1).sum() + (rec["gt_lv"] == 1).sum())
        lv_dice = (2.0 * inter / float(denom)) if denom > 0 else float("nan")
        frame_rows.append({
            "video_id": rec["video_id"],
            "group_id": rec["group_id"],
            "site": rec["site"],
            "frame_idx": rec["frame_idx"],
            "lv_dice": lv_dice,
        })

    fac_rows: List[Dict[str, Any]] = []
    for vid, vp in sorted(video_pairs.items()):
        ed_k = (vid, vp["ed_idx"])
        es_k = (vid, vp["es_idx"])
        if ed_k not in by_video_frame or es_k not in by_video_frame:
            continue
        gt_ed_a = float(by_video_frame[ed_k]["gt_lv"].sum())
        gt_es_a = float(by_video_frame[es_k]["gt_lv"].sum())
        pr_ed_a = float(pred_lv_cache[ed_k].sum())
        pr_es_a = float(pred_lv_cache[es_k].sum())
        gt_fac = ((gt_ed_a - gt_es_a) / gt_ed_a * 100.0) if gt_ed_a > 0 else float("nan")
        pr_fac = ((pr_ed_a - pr_es_a) / pr_ed_a * 100.0) if pr_ed_a > 0 else float("nan")
        fac_rows.append({
            "video_id": vid, "group_id": vp["group_id"], "site": vp["site"],
            "gt_fac_pct": gt_fac, "pred_fac_pct": pr_fac,
            "fac_abs_err_pct": abs(pr_fac - gt_fac) if (np.isfinite(gt_fac) and np.isfinite(pr_fac)) else float("nan"),
        })

    df_f = pd.DataFrame(frame_rows)
    df_fac = pd.DataFrame(fac_rows)
    df_f.to_csv(out_dir / "cardiacudc_cases.csv", index=False)

    def _agg(sub_f: pd.DataFrame, sub_fac: pd.DataFrame) -> Dict[str, Any]:
        vals = sub_f["lv_dice"].dropna().to_numpy(dtype=np.float64)
        ferr = sub_fac["fac_abs_err_pct"].dropna().to_numpy(dtype=np.float64) if len(sub_fac) else np.array([])
        return {
            "n_frames": int(len(sub_f)),
            "n_videos": int(sub_f["video_id"].nunique()) if len(sub_f) else 0,
            "lv_dice_mean": float(vals.mean()) if vals.size else float("nan"),
            "lv_dice_std": float(vals.std(ddof=0)) if vals.size else float("nan"),
            "lv_fac_mae_vs_gt": float(ferr.mean()) if ferr.size else float("nan"),
            "la_dice": None,
            "ra_dice": None,
            "rv_dice": None,
            "unseen_3ch_status": "N/A (unannotated classes — direct 3-class segmentation cannot segment unseen LA/RA/RV)",
        }

    by_site = {}
    if len(df_f):
        for sname in sorted(df_f["site"].unique()):
            by_site[sname] = _agg(
                df_f[df_f["site"] == sname],
                df_fac[df_fac["site"] == sname] if len(df_fac) else df_fac,
            )

    summary = {
        "manifest": str(manifest_path),
        "overall": _agg(df_f, df_fac),
        "by_site": by_site,
    }
    write_json(str(out_dir / "cardiacudc_metrics.json"), summary)
    return summary


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("UNetSeg2D Direct Frame Segmentation Baseline (Route B)")
    p.add_argument("--mode", type=str, default="train_eval", choices=["train", "eval", "train_eval"])
    p.add_argument("--train_manifest", type=str, default=r"F:\Project\TransMorph\data\TED\TED_2D_phases\train_pairs.jsonl")
    p.add_argument("--val_manifest", type=str, default=r"F:\Project\TransMorph\data\TED\TED_2D_phases\val_pairs.jsonl")
    p.add_argument("--test_manifest", type=str, default=r"F:\Project\TransMorph\data\TED\TED_2D_phases\test_pairs.jsonl")
    p.add_argument("--cycles_manifest", type=str, default=r"F:\Project\TransMorph\data\TED\TED_2D_5fold\canonical\test_cycles.jsonl")
    p.add_argument("--camus_4ch_manifest", type=str, default=r"F:\Project\TransMorph\data\CAMUS_test\camus_4ch_disjoint_ed_es.jsonl")
    p.add_argument("--camus_2ch_manifest", type=str, default=r"F:\Project\TransMorph\data\CAMUS_test\camus_2ch_ed_es.jsonl")
    p.add_argument("--cardiacudc_manifest", type=str, default=r"F:\Project\TransMorph\data\CardiacUDC_ext\cardiacudc_pairs.jsonl")
    p.add_argument("--out_dir", type=str, default=str(REPO_2D / "paper_benchmark" / "results_registry" / "rb_b06_unet_seg_es"))
    p.add_argument("--ckpt_path", type=str, default=None)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_aug", action="store_true")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--gpu", type=int, default=0)
    return p


def main():
    args = build_argparser().parse_args()
    out_dir = Path(args.out_dir)
    ensure_dir(str(out_dir))

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    with TeeLogger(str(out_dir)):
        ckpt_path = Path(args.ckpt_path) if args.ckpt_path else (out_dir / "checkpoints" / "best_dice.pth.tar")
        train_meta: Dict[str, Any] = {}

        if args.mode in ("train", "train_eval"):
            ckpt_path, train_meta = train_unet_seg(
                train_manifest=args.train_manifest,
                val_manifest=args.val_manifest,
                test_manifest=args.test_manifest,
                out_dir=out_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                aug=(not args.no_aug),
                amp=(not args.no_amp),
                device=device,
            )

        if args.mode in ("eval", "train_eval"):
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            channels = ckpt.get("channels", (20, 40, 80, 128, 192))
            model = UNetSeg2D(in_channels=1, num_classes=int(ckpt.get("num_classes", 3)), channels=channels).to(device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
            lat_mean, lat_std = _profile_seg_latency(model, device)

            summary: Dict[str, Any] = {
                "exp_id": out_dir.name,
                "method_name": "UNetSeg2D (Direct Frame Segmentation)",
                "method_family": "DirectSeg",
                "checkpoint": str(ckpt_path),
                "params": n_params,
                "params_m": round(n_params / 1e6, 4),
                "latency_ms_frame_mean": round(lat_mean, 3),
                "latency_ms_frame_std": round(lat_std, 3),
                "train_meta": train_meta,
            }

            if Path(args.cycles_manifest).exists():
                ted_res = evaluate_ted_direct_seg(model, Path(args.cycles_manifest), device, out_dir)
                summary["ted"] = ted_res
                print(
                    f"[TED Canonical N={ted_res['num_patients']}] "
                    f"ED Dice={ted_res['ed']['dice']['mean']:.4f} | "
                    f"ES Dice={ted_res['es']['dice']['mean']:.4f} "
                    f"(LV={ted_res['es']['dice_lv']['mean']:.4f}, Myo={ted_res['es']['dice_myo']['mean']:.4f}, "
                    f"HD95={ted_res['es']['hd95_mm']['mean']:.2f}mm) | "
                    f"Cycle={ted_res['cycle_mean_dice']['mean']:.4f} | "
                    f"EF MAE vs GT={ted_res['ef_direct_seg_vs_gt_mask']['mae']:.2f}% "
                    f"(r={ted_res['ef_direct_seg_vs_gt_mask']['pearson_r']:.3f}) | "
                    f"vs cfg={ted_res['ef_direct_seg_vs_cfg']['mae']:.2f}%"
                )

            if Path(args.camus_4ch_manifest).exists():
                c4 = evaluate_camus_direct_seg(model, Path(args.camus_4ch_manifest), device, out_dir, "camus_4ch")
                summary["camus_4ch"] = c4
                print(
                    f"[CAMUS 4CH N={c4['num_patients']}] LV+Myo Dice={c4['dice_lv_myo']['mean']:.4f} "
                    f"(LV={c4['dice_lv']['mean']:.4f}, Myo={c4['dice_myo']['mean']:.4f}) | LA=N/A"
                )

            if Path(args.camus_2ch_manifest).exists():
                c2 = evaluate_camus_direct_seg(model, Path(args.camus_2ch_manifest), device, out_dir, "camus_2ch")
                summary["camus_2ch"] = c2
                print(
                    f"[CAMUS 2CH N={c2['num_patients']}] LV+Myo Dice={c2['dice_lv_myo']['mean']:.4f} "
                    f"(LV={c2['dice_lv']['mean']:.4f}, Myo={c2['dice_myo']['mean']:.4f}) | LA=N/A"
                )

            if Path(args.cardiacudc_manifest).exists():
                cudc = evaluate_cardiacudc_direct_seg(model, Path(args.cardiacudc_manifest), device, out_dir)
                summary["cardiacudc"] = cudc
                print(
                    f"[CardiacUDC] Overall LV Dice={cudc['overall']['lv_dice_mean']:.4f} | "
                    f"Sites={list(cudc['by_site'].keys())} | LA/RA/RV=N/A"
                )
            else:
                summary["cardiacudc"] = {"status": "pending (manifest not yet generated)", "manifest": args.cardiacudc_manifest}

            write_json(str(out_dir / "summary.json"), summary)
            print(f"[UNetSeg2D] Wrote full summary -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
