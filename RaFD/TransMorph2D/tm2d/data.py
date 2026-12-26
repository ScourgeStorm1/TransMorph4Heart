"""2D echocardiography pair datasets (TED & CAMUS), RAM caching, and spatially-consistent augmentation."""

import os
import glob
import json
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler


def _to_python_scalar(x):
    if x is None:
        return None
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, np.ndarray):
        if x.ndim == 0:
            x = x.item()
        elif x.size == 1:
            x = x.reshape(-1)[0]
            return x.item() if isinstance(x, np.generic) else x
        else:
            return x
    if isinstance(x, np.generic):
        return x.item()
    return x


def _safe_get(data, key, default=None):
    return _to_python_scalar(data[key]) if key in data.files else default


def _as_str(x, default="unknown") -> str:
    v = _to_python_scalar(x)
    return default if v is None else str(v)


def _as_int(x, default=-999) -> int:
    v = _to_python_scalar(x)
    try:
        return default if v is None else int(v)
    except Exception:
        return default


def _as_float(x, default=float("nan")) -> float:
    v = _to_python_scalar(x)
    try:
        return default if v is None else float(v)
    except Exception:
        return default


def _normalize_spacing(x) -> Tuple[np.ndarray, bool]:
    if x is None:
        return np.array([-1.0, -1.0], dtype=np.float32), False
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size >= 2 and np.all(np.isfinite(arr[:2])) and np.all(arr[:2] > 0):
        return arr[:2].astype(np.float32), True
    return np.array([-1.0, -1.0], dtype=np.float32), False


def npzload(path: str, fallback_meta=None):
    """
    Load one 2D cardiac pair .npz file.
    Supports both ('moving_seg', 'fixed_seg') and legacy ('moving_gt', 'fixed_gt') keys.
    """
    with np.load(path, allow_pickle=True) as data:
        moving = data["moving"].astype(np.float32)
        fixed = data["fixed"].astype(np.float32)

        moving_seg = data["moving_seg"] if "moving_seg" in data.files else (
            data["moving_gt"] if "moving_gt" in data.files else None
        )
        fixed_seg = data["fixed_seg"] if "fixed_seg" in data.files else (
            data["fixed_gt"] if "fixed_gt" in data.files else None
        )

        raw_sp = _safe_get(data, "spacing", None)
        if raw_sp is None and fallback_meta is not None:
            raw_sp = fallback_meta.get("spacing", None)
        spacing, has_spacing = _normalize_spacing(raw_sp)

        meta = {
            "path": path,
            "spacing": spacing,
            "has_spacing": bool(has_spacing),
            "patient_id": _as_str(_safe_get(data, "patient_id"), os.path.basename(path)),
            "pair_name": _as_str(_safe_get(data, "pair_name"), os.path.splitext(os.path.basename(path))[0]),
            "pair_type": _as_str(_safe_get(data, "pair_type"), "unknown"),
            "src": _as_str(_safe_get(data, "src"), "unknown"),
            "tgt": _as_str(_safe_get(data, "tgt"), "unknown"),
            "src_idx": _as_int(_safe_get(data, "src_idx", _safe_get(data, "moving_index")), -999),
            "tgt_idx": _as_int(_safe_get(data, "tgt_idx", _safe_get(data, "fixed_index")), -999),
            "view": _as_str(_safe_get(data, "view"), "unknown"),
            "pair_mode": _as_str(_safe_get(data, "pair_mode"), "unknown"),
            "image_quality": _as_str(_safe_get(data, "image_quality"), "unknown"),
            "ef": _as_float(_safe_get(data, "ef"), float("nan")),
        }

    if fallback_meta is not None:
        for k in ("pair_type", "src", "tgt", "src_idx", "tgt_idx", "view", "pair_mode", "image_quality"):
            if meta.get(k) in ("unknown", -999) and k in fallback_meta:
                meta[k] = _as_int(fallback_meta[k], -999) if k in ("src_idx", "tgt_idx") else _as_str(fallback_meta[k])
        if np.isnan(meta["ef"]) and "ef" in fallback_meta:
            meta["ef"] = _as_float(fallback_meta["ef"])

    return moving, fixed, moving_seg, fixed_seg, meta


def load_items(data_path):
    """Load dataset item descriptors from a list, directory, glob pattern, or .jsonl manifest."""
    if isinstance(data_path, (list, tuple)):
        return [{"npz_path": p} for p in sorted(list(data_path))]
    if not isinstance(data_path, str):
        raise TypeError(f"Unsupported data_path type: {type(data_path)}")

    if data_path.endswith(".jsonl"):
        base_dir = os.path.dirname(os.path.abspath(data_path))
        items = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if "npz_path" not in item:
                    raise ValueError(f"jsonl item missing npz_path: {item}")
                p = item["npz_path"]
                if not os.path.isabs(p) and not os.path.exists(p):
                    cand = os.path.join(base_dir, p)
                    if os.path.exists(cand):
                        item["npz_path"] = cand
                items.append(item)
        return sorted(items, key=lambda x: x["npz_path"])

    if os.path.isdir(data_path):
        paths = sorted(glob.glob(os.path.join(data_path, "*.npz")))
        if not paths:
            raise ValueError(f"No .npz files found in directory: {data_path}")
        return [{"npz_path": p} for p in paths]

    paths = sorted(glob.glob(data_path))
    if paths:
        return [{"npz_path": p} for p in paths]

    raise ValueError(f"Cannot parse data_path (not found or empty): {data_path}")


class EchoAugment2D:
    """Spatially consistent 2D ultrasound augmentation (shared hflip + mild affine + image-only gamma/contrast)."""

    def __init__(
        self,
        hflip_prob: float = 0.5,
        affine_prob: float = 0.7,
        max_rot_deg: float = 12.0,
        scale_range=(0.90, 1.10),
        max_shift_frac: float = 0.06,
        intensity_prob: float = 0.5,
        gamma_range=(0.85, 1.15),
        contrast_range=(0.90, 1.10),
    ):
        self.hflip_prob = hflip_prob
        self.affine_prob = affine_prob
        self.max_rot_deg = max_rot_deg
        self.scale_range = scale_range
        self.max_shift_frac = max_shift_frac
        self.intensity_prob = intensity_prob
        self.gamma_range = gamma_range
        self.contrast_range = contrast_range

    def __call__(self, tensors):
        has_seg = len(tensors) == 4
        x = torch.from_numpy(np.ascontiguousarray(tensors[0], dtype=np.float32)).unsqueeze(0)
        y = torch.from_numpy(np.ascontiguousarray(tensors[1], dtype=np.float32)).unsqueeze(0)
        if has_seg:
            xs = torch.from_numpy(np.ascontiguousarray(tensors[2], dtype=np.float32)).unsqueeze(0)
            ys = torch.from_numpy(np.ascontiguousarray(tensors[3], dtype=np.float32)).unsqueeze(0)

        if random.random() < self.hflip_prob:
            x, y = torch.flip(x, dims=[-1]), torch.flip(y, dims=[-1])
            if has_seg:
                xs, ys = torch.flip(xs, dims=[-1]), torch.flip(ys, dims=[-1])

        if random.random() < self.affine_prob:
            angle = np.deg2rad(random.uniform(-self.max_rot_deg, self.max_rot_deg))
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            tx = random.uniform(-self.max_shift_frac, self.max_shift_frac) * 2.0
            ty = random.uniform(-self.max_shift_frac, self.max_shift_frac) * 2.0
            ca, sa = float(np.cos(angle)) / scale, float(np.sin(angle)) / scale
            theta = torch.tensor([[[ca, -sa, tx], [sa, ca, ty]]], dtype=torch.float32)
            grid = F.affine_grid(theta, x.size(), align_corners=True)

            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            y = F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            if has_seg:
                xs = F.grid_sample(xs, grid, mode="nearest", padding_mode="zeros", align_corners=True)
                ys = F.grid_sample(ys, grid, mode="nearest", padding_mode="zeros", align_corners=True)

        if random.random() < self.intensity_prob:
            for img_t in (x, y):
                gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
                contrast = random.uniform(self.contrast_range[0], self.contrast_range[1])
                mask = img_t > 1e-6
                if mask.any():
                    vals = img_t[mask].clamp(1e-6, 1.0)
                    img_t[mask] = (vals.pow(gamma) * contrast).clamp(0.0, 1.0)

        out_x = x[0].numpy().astype(np.float32)
        out_y = y[0].numpy().astype(np.float32)
        if has_seg:
            return [out_x, out_y, np.rint(xs[0].numpy()).astype(np.int16), np.rint(ys[0].numpy()).astype(np.int16)]
        return [out_x, out_y]


class CAMUSDataset(Dataset):
    """Image-only 2D registration dataset returning (x, y) or (x, y, meta)."""

    def __init__(self, data_path, transforms=None, return_meta=False, filter_pair_types=None):
        self.items = load_items(data_path)
        self.transforms = transforms
        self.return_meta = return_meta
        if filter_pair_types is not None:
            allowed = set(filter_pair_types)
            self.items = [it for it in self.items if (it.get("pair_type") or "unknown") in allowed]

    def __getitem__(self, index):
        item = self.items[index]
        x, y, _, _, meta = npzload(item["npz_path"], fallback_meta=item)
        x = x[None, ...] if x.ndim == 2 else x
        y = y[None, ...] if y.ndim == 2 else y
        if self.transforms is not None:
            x, y = self.transforms([x, y])
        xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
        return (xt, yt, meta) if self.return_meta else (xt, yt)

    def __len__(self):
        return len(self.items)


class CAMUSInferDataset(Dataset):
    """
    2D registration dataset with segmentation masks, optional compact uint8 RAM cache,
    and collate-safe fallback zero masks when masks are missing.
    """

    def __init__(
        self,
        data_path,
        transforms=None,
        one_hot_seg=False,
        num_classes=None,
        return_meta=False,
        filter_pair_types=None,
        cache_ram=False,
        cache_workers=8,
    ):
        self.items = load_items(data_path)
        self.transforms = transforms
        self.one_hot_seg = one_hot_seg
        self.num_classes = num_classes
        self.return_meta = return_meta
        self._cache = None

        if filter_pair_types is not None:
            allowed = set(filter_pair_types)
            self.items = [it for it in self.items if (it.get("pair_type") or "unknown") in allowed]

        if cache_ram and self.items:
            with ThreadPoolExecutor(max_workers=max(1, int(cache_workers))) as ex:
                self._cache = list(ex.map(self._load_compact, self.items))

    def _load_compact(self, item):
        x, y, x_seg, y_seg, meta = npzload(item["npz_path"], fallback_meta=item)
        has_seg = (x_seg is not None) and (y_seg is not None)
        meta["has_seg"] = bool(has_seg)
        x_u8 = np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)
        y_u8 = np.clip(np.rint(y * 255.0), 0, 255).astype(np.uint8)
        xs_u8 = x_seg.astype(np.uint8) if has_seg else np.zeros_like(x_u8, dtype=np.uint8)
        ys_u8 = y_seg.astype(np.uint8) if has_seg else np.zeros_like(y_u8, dtype=np.uint8)
        return x_u8, y_u8, xs_u8, ys_u8, meta

    @staticmethod
    def one_hot(img, C):
        if img.ndim == 3:
            img = img[0]
        out = np.zeros((C, img.shape[0], img.shape[1]), dtype=np.float32)
        for i in range(C):
            out[i, ...] = (img == i).astype(np.float32)
        return out

    def __getitem__(self, index):
        if self._cache is not None:
            x_u8, y_u8, xs_u8, ys_u8, meta = self._cache[index]
            x = x_u8.astype(np.float32) * (1.0 / 255.0)
            y = y_u8.astype(np.float32) * (1.0 / 255.0)
            x_seg = xs_u8.astype(np.int16)
            y_seg = ys_u8.astype(np.int16)
            has_seg = bool(meta["has_seg"])
        else:
            item = self.items[index]
            x, y, x_seg, y_seg, meta = npzload(item["npz_path"], fallback_meta=item)
            has_seg = (x_seg is not None) and (y_seg is not None)
            meta["has_seg"] = bool(has_seg)

        x = x[None, ...] if x.ndim == 2 else x
        y = y[None, ...] if y.ndim == 2 else y
        if has_seg:
            x_seg = x_seg[None, ...] if x_seg.ndim == 2 else x_seg
            y_seg = y_seg[None, ...] if y_seg.ndim == 2 else y_seg
        else:
            x_seg = np.zeros_like(x, dtype=np.int16)
            y_seg = np.zeros_like(y, dtype=np.int16)

        if self.transforms is not None:
            x, y, x_seg, y_seg = self.transforms([x, y, x_seg, y_seg])

        xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
        if self.one_hot_seg:
            if self.num_classes is None:
                raise ValueError("num_classes must be set when one_hot_seg=True")
            xst = torch.from_numpy(np.ascontiguousarray(self.one_hot(x_seg, self.num_classes), dtype=np.float32))
            yst = torch.from_numpy(np.ascontiguousarray(self.one_hot(y_seg, self.num_classes), dtype=np.float32))
        else:
            xst = torch.from_numpy(np.ascontiguousarray(x_seg, dtype=np.int16))
            yst = torch.from_numpy(np.ascontiguousarray(y_seg, dtype=np.int16))

        return (xt, yt, xst, yst, meta) if self.return_meta else (xt, yt, xst, yst)

    def __len__(self):
        return len(self.items)


# =========================================================
# Dataset Helpers
# =========================================================
def meta_first(meta_dict, key, default="unknown"):
    if meta_dict is None or key not in meta_dict:
        return default
    v = meta_dict[key]
    if isinstance(v, (list, tuple)):
        return v[0] if v else default
    if torch.is_tensor(v):
        return v.item() if v.ndim == 0 else v[0]
    return v


def extract_spacing_hw(meta_dict) -> Optional[Tuple[float, float]]:
    if meta_dict is None:
        return None
    has_sp = meta_first(meta_dict, "has_spacing", False)
    if torch.is_tensor(has_sp):
        has_sp = bool(has_sp.item())
    if not has_sp:
        return None
    sp = meta_first(meta_dict, "spacing", None)
    if sp is None:
        return None
    if torch.is_tensor(sp):
        sp = sp.detach().cpu().numpy()
    sp = np.asarray(sp, dtype=np.float32).reshape(-1)
    if sp.size >= 2 and np.all(np.isfinite(sp[:2])) and np.all(sp[:2] > 0):
        return (float(sp[0]), float(sp[1]))
    return None


def infer_num_classes(dataset, max_scan: int = 32) -> int:
    max_lbl = 0
    for i in range(min(len(dataset), max_scan)):
        sample = dataset[i]
        max_lbl = max(max_lbl, int(sample[2].max().item()), int(sample[3].max().item()))
    return max(max_lbl + 1, 2)


def build_balanced_pair_sampler(dataset) -> Tuple[WeightedRandomSampler, Dict[str, int]]:
    counts: Dict[str, int] = {}
    pts = [str(it.get("pair_type", "unknown")) for it in dataset.items]
    for pt in pts:
        counts[pt] = counts.get(pt, 0) + 1
    weights = [1.0 / max(counts[pt], 1) for pt in pts]
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True), counts
