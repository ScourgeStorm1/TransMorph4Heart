"""Logging, seeding, LR scheduling, checkpointing, and CSV/JSON persistence helpers."""

import os
import sys
import csv
import glob
import json
import math
import random
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from natsort import natsorted


def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def set_seed(seed: int = 42, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = bool(deterministic)
    cudnn.benchmark = not bool(deterministic)


def adjust_learning_rate(
    optimizer,
    epoch: int,
    max_epochs: int,
    init_lr: float,
    schedule: str = "cosine",
    power: float = 0.9,
    min_lr: float = 1e-6,
) -> float:
    """1-indexed epoch in [1, max_epochs]."""
    progress = float(epoch - 1) / float(max(max_epochs, 1))
    if schedule == "cosine":
        lr = min_lr + 0.5 * (init_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    elif schedule == "poly":
        lr = max(init_lr * math.pow(max(1.0 - progress, 0.0), power), min_lr)
    else:
        raise ValueError(f"Unsupported lr_schedule: {schedule}")
    for pg in optimizer.param_groups:
        pg["lr"] = float(lr)
    return float(lr)


class TeeLogger:
    """Context-managed stdout tee to both terminal and logfile.log."""

    def __init__(self, save_dir: str):
        ensure_dir(save_dir)
        self.log_path = os.path.join(save_dir, "logfile.log")
        self._orig_stdout = None
        self._file = None

    def __enter__(self):
        self._orig_stdout = sys.stdout
        self._file = open(self.log_path, "a", encoding="utf-8")
        sys.stdout = self
        return self

    def write(self, message: str):
        self._orig_stdout.write(message)
        self._file.write(message)

    def flush(self):
        self._orig_stdout.flush()
        self._file.flush()

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._orig_stdout is not None:
            sys.stdout = self._orig_stdout
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass


# =========================================================
# Checkpointing
# =========================================================
def save_best_checkpoint(state: Dict, ckpt_dir: str, filename: str):
    ensure_dir(ckpt_dir)
    torch.save(state, os.path.join(ckpt_dir, filename))


def save_history_checkpoint(state: Dict, ckpt_dir: str, filename: str, max_keep: int = 4):
    ensure_dir(ckpt_dir)
    torch.save(state, os.path.join(ckpt_dir, filename))
    files = natsorted(glob.glob(os.path.join(ckpt_dir, "ep*.pth.tar")))
    for stale in files[:-max_keep] if len(files) > max_keep else []:
        try:
            os.remove(stale)
        except OSError:
            pass


def resolve_checkpoint(exp_dir: str, ckpt_name: Optional[str] = None) -> str:
    """Locate a checkpoint in either `exp_dir` or `exp_dir/checkpoints`."""
    search_dirs = [exp_dir, os.path.join(exp_dir, "checkpoints")]
    if ckpt_name is not None:
        for d in search_dirs:
            cand = os.path.join(d, ckpt_name)
            if os.path.exists(cand):
                return cand
        raise FileNotFoundError(f"Checkpoint '{ckpt_name}' not found under {search_dirs}")

    for pref in ("best_dice.pth.tar", "best_ssim.pth.tar"):
        for d in search_dirs:
            cand = os.path.join(d, pref)
            if os.path.exists(cand):
                return cand

    cands: List[str] = []
    for d in search_dirs:
        for pat in ("ep*.pth.tar", "*.pth.tar", "*.pth"):
            cands.extend(glob.glob(os.path.join(d, pat)))
    cands = natsorted(list(set(cands)))
    if not cands:
        raise FileNotFoundError(f"No checkpoints found under {search_dirs}")
    return cands[-1]


def load_latest_resume(model, optimizer, ckpt_dir: str, device: torch.device):
    files = natsorted(glob.glob(os.path.join(ckpt_dir, "ep*.pth.tar")))
    if not files:
        print("No checkpoint found, starting from scratch.")
        return 0, -1e9, -1e9
    path = files[-1]
    print(f"Resuming from latest checkpoint: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return (
        int(ckpt.get("epoch", 0)),
        float(ckpt.get("best_ssim_after", -1e9)),
        float(ckpt.get("best_dice_after", -1e9)),
    )


# =========================================================
# CSV / JSON Writers
# =========================================================
def init_csv(csv_path: str, fields: List[str]):
    ensure_dir(os.path.dirname(csv_path))
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(fields)


def append_csv_dict(csv_path: str, fields: List[str], row_dict: Dict[str, object]):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([row_dict.get(k, float("nan")) for k in fields])


def write_json(path: str, payload: Dict):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
