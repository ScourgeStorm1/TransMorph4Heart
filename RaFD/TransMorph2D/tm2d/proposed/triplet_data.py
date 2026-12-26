"""Triplet datasets and spatially-consistent 3-frame ultrasound augmentation.

Supports 4 input formats transparently so `SpeckleCycleDiff` works on BOTH
canonical `TED_2D_phases/*_pairs.jsonl` and 5-fold `TED_2D_5fold/*_triplets.jsonl`:
  1. Sequence-indexed triplets `.jsonl`:
         {"patient_id": ..., "seq_npz_path"|"npz_path": ..., "idx_a": int, "idx_b": int, "idx_c": int, ...}
     where the `.npz` contains multi-frame array `frames`/`images` `[T, H, W]` and optional `segs`/`masks`.
  2. Triplet `.npz` files (`.jsonl` with `npz_path` or list of paths):
     `.npz` contains `img_a`/`img_b`/`img_c` (or `frame_a`/`frame_b`/`frame_c`) and optional `seg_a`/`seg_b`/`seg_c`.
  3. 3-pair paths `.jsonl`:
         {"patient_id": ..., "pair_ab_path": ..., "pair_bc_path": ..., "pair_ac_path": ...}
  4. Automatic on-the-fly triplet mining from any standard `*_pairs.jsonl` manifest
     (e.g., `TED_2D_phases/train_pairs.jsonl`), strictly matching same-patient `(A->B, B->C)`
     chains with zero cross-patient mixing and deduplicated uint8 RAM frame caching.
"""

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler

from tm2d.data import load_items, npzload


def _resolve_path(path: str, base_dir: str) -> str:
    if not path:
        return path
    if not os.path.isabs(path) and not os.path.exists(path):
        cand = os.path.join(base_dir, path)
        if os.path.exists(cand):
            return cand
    return path


def _load_jsonl(path: str) -> Tuple[List[Dict], str]:
    base_dir = os.path.dirname(os.path.abspath(path))
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            for k in ("npz_path", "seq_npz_path", "patient_npz_path", "pair_ab_path", "pair_bc_path", "pair_ac_path"):
                if k in item and isinstance(item[k], str):
                    item[k] = _resolve_path(item[k], base_dir)
            rows.append(item)
    return rows, base_dir


def _to_float01(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint8:
        return a.astype(np.float32) * (1.0 / 255.0)
    a = a.astype(np.float32)
    if a.size > 0 and float(a.max()) > 1.5:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint8:
        return a
    af = _to_float01(a)
    return np.clip(np.rint(af * 255.0), 0, 255).astype(np.uint8)


def _extract_triplet_indices(item: Dict) -> Optional[Tuple[int, int, int]]:
    for keys in (
        ("idx_a", "idx_b", "idx_c"),
        ("a_idx", "b_idx", "c_idx"),
        ("frame_a", "frame_b", "frame_c"),
        ("t0", "t1", "t2"),
    ):
        if all(k in item for k in keys):
            return int(item[keys[0]]), int(item[keys[1]]), int(item[keys[2]])
    for key in ("indices", "frame_indices"):
        if key in item and isinstance(item[key], (list, tuple)) and len(item[key]) == 3:
            return int(item[key][0]), int(item[key][1]), int(item[key][2])
    return None


def _extract_seq_path(item: Dict) -> Optional[str]:
    for key in ("seq_npz_path", "patient_npz_path", "sequence_npz", "npz_path"):
        if key in item and isinstance(item[key], str):
            return item[key]
    return None


def _mine_triplets_from_pair_items(
    pair_items: Sequence[Dict],
    require_direct_ac: bool = False,
    max_per_patient: Optional[int] = None,
) -> List[Dict]:
    """
    Strictly same-patient triplet mining from a pair manifest.
    Finds ordered chains (A -> B -> C) where A != B, B != C, A != C, and
    patient_id(AB) == patient_id(BC).
    """
    by_patient: Dict[str, List[Dict]] = {}
    for it in pair_items:
        pid = str(it.get("patient_id", ""))
        if not pid:
            pid = os.path.basename(it["npz_path"]).split("_")[0]
        by_patient.setdefault(pid, []).append(it)

    triplets: List[Dict] = []
    for pid in sorted(by_patient.keys()):
        p_items = by_patient[pid]
        edge_map: Dict[Tuple[int, int], Dict] = {}
        for it in p_items:
            s = it.get("src_idx", None)
            t = it.get("tgt_idx", None)
            if s is None or t is None:
                continue
            s_i, t_i = int(s), int(t)
            if s_i == t_i or s_i < 0 or t_i < 0:
                continue
            # Prefer phase pairs over generic stride pairs on duplicate (s, t)
            key = (s_i, t_i)
            pt = str(it.get("pair_type", "unknown"))
            if key not in edge_map or pt in ("ed_to_mid", "mid_to_es", "ed_to_es", "es_to_ed"):
                edge_map[key] = it

        # Group outgoing edges by start index for O(E * deg) mining
        out_edges: Dict[int, List[Tuple[int, Dict]]] = {}
        for (s_i, t_i), it in edge_map.items():
            out_edges.setdefault(s_i, []).append((t_i, it))

        p_trips: List[Dict] = []
        seen_abc = set()
        for (a, b), it_ab in sorted(edge_map.items()):
            for c, it_bc in sorted(out_edges.get(b, []), key=lambda x: x[0]):
                if c == a or c == b:
                    continue
                # Keep monotonic cardiac trajectories (either a < b < c or a > b > c)
                if not ((a < b < c) or (a > b > c)):
                    continue
                if (a, b, c) in seen_abc:
                    continue
                it_ac = edge_map.get((a, c), None)
                if require_direct_ac and it_ac is None:
                    continue
                seen_abc.add((a, b, c))

                pt_ab = str(it_ab.get("pair_type", "unknown"))
                pt_bc = str(it_bc.get("pair_type", "unknown"))
                if pt_ab == "ed_to_mid" and pt_bc == "mid_to_es":
                    ttype = "phase_ed_mid_es"
                elif it_ac is not None:
                    ttype = "stride_closed"
                else:
                    ttype = "stride_chain"

                p_trips.append(
                    {
                        "mode": "pair_chain",
                        "patient_id": pid,
                        "idx_a": a,
                        "idx_b": b,
                        "idx_c": c,
                        "triplet_type": ttype,
                        "pair_ab_path": it_ab["npz_path"],
                        "pair_bc_path": it_bc["npz_path"],
                        "pair_ac_path": it_ac["npz_path"] if it_ac is not None else None,
                        "image_quality": it_ab.get("image_quality", "unknown"),
                        "spacing": it_ab.get("spacing", None),
                    }
                )

        # Put crown-jewel phase triplets first, then cap if requested
        p_trips.sort(key=lambda r: (0 if r["triplet_type"] == "phase_ed_mid_es" else 1, r["idx_a"], r["idx_b"], r["idx_c"]))
        if max_per_patient is not None and len(p_trips) > max_per_patient:
            p_trips = p_trips[:max_per_patient]
        triplets.extend(p_trips)

    return triplets


class EchoTripletAugment2D:
    """
    Spatially consistent 2D ultrasound augmentation across all 3 frames (A, B, C):
      - Optional temporal direction reversal (A, B, C) <-> (C, B, A) with prob `reverse_prob`
        so systolic contraction and diastolic expansion are trained equally.
      - Shared horizontal flip and mild affine transform across all 3 images (and optional masks).
      - Mild independent per-frame gamma/contrast jitter inside the acoustic sector.
    """

    def __init__(
        self,
        reverse_prob: float = 0.5,
        hflip_prob: float = 0.5,
        affine_prob: float = 0.7,
        max_rot_deg: float = 12.0,
        scale_range: Tuple[float, float] = (0.90, 1.10),
        max_shift_frac: float = 0.06,
        intensity_prob: float = 0.5,
        gamma_range: Tuple[float, float] = (0.85, 1.15),
        contrast_range: Tuple[float, float] = (0.90, 1.10),
    ):
        self.reverse_prob = float(reverse_prob)
        self.hflip_prob = float(hflip_prob)
        self.affine_prob = float(affine_prob)
        self.max_rot_deg = float(max_rot_deg)
        self.scale_range = scale_range
        self.max_shift_frac = float(max_shift_frac)
        self.intensity_prob = float(intensity_prob)
        self.gamma_range = gamma_range
        self.contrast_range = contrast_range

    def __call__(
        self,
        imgs: Sequence[np.ndarray],
        segs: Optional[Sequence[np.ndarray]] = None,
    ):
        imgs_list = list(imgs)
        segs_list = list(segs) if segs is not None else None

        if random.random() < self.reverse_prob:
            imgs_list = imgs_list[::-1]
            if segs_list is not None:
                segs_list = segs_list[::-1]

        img_t = [torch.from_numpy(np.ascontiguousarray(im, dtype=np.float32)).unsqueeze(0) for im in imgs_list]
        seg_t = (
            [torch.from_numpy(np.ascontiguousarray(sg, dtype=np.float32)).unsqueeze(0) for sg in segs_list]
            if segs_list is not None
            else None
        )

        if random.random() < self.hflip_prob:
            img_t = [torch.flip(t, dims=[-1]) for t in img_t]
            if seg_t is not None:
                seg_t = [torch.flip(t, dims=[-1]) for t in seg_t]

        if random.random() < self.affine_prob:
            angle = np.deg2rad(random.uniform(-self.max_rot_deg, self.max_rot_deg))
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            tx = random.uniform(-self.max_shift_frac, self.max_shift_frac) * 2.0
            ty = random.uniform(-self.max_shift_frac, self.max_shift_frac) * 2.0
            ca, sa = float(np.cos(angle)) / scale, float(np.sin(angle)) / scale
            theta = torch.tensor([[[ca, -sa, tx], [sa, ca, ty]]], dtype=torch.float32)
            grid = F.affine_grid(theta, img_t[0].size(), align_corners=True)
            img_t = [F.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=True) for t in img_t]
            if seg_t is not None:
                seg_t = [F.grid_sample(t, grid, mode="nearest", padding_mode="zeros", align_corners=True) for t in seg_t]

        if random.random() < self.intensity_prob:
            for t in img_t:
                gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
                contrast = random.uniform(self.contrast_range[0], self.contrast_range[1])
                mask = t > 1e-6
                if mask.any():
                    vals = t[mask].clamp(1e-6, 1.0)
                    t[mask] = (vals.pow(gamma) * contrast).clamp(0.0, 1.0)

        out_imgs = [t[0].numpy().astype(np.float32) for t in img_t]
        if seg_t is not None:
            out_segs = [np.rint(t[0].numpy()).astype(np.int16) for t in seg_t]
            return out_imgs, out_segs
        return out_imgs, None


class CardiacTripletDataset(Dataset):
    """
    Unsupervised / weakly-supervised cardiac-cycle triplet dataset returning:
        (img_a, img_b, img_c)               if return_meta=False and return_seg=False
        (img_a, img_b, img_c, meta)         if return_meta=True  and return_seg=False
        (img_a, img_b, img_c, seg_a, seg_b, seg_c[, meta])  if return_seg=True

    Note: In Pure Unsupervised training (`lambda_dice == 0`), keep `return_seg=False`
    so segmentation masks are NEVER even read or returned!
    """

    def __init__(
        self,
        source_path: str,
        transforms: Optional[EchoTripletAugment2D] = None,
        return_seg: bool = False,
        return_meta: bool = False,
        cache_ram: bool = False,
        cache_workers: int = 8,
        require_direct_ac: bool = False,
        max_triplets_per_patient: Optional[int] = None,
    ):
        super().__init__()
        self.source_path = str(source_path)
        self.transforms = transforms
        self.return_seg = bool(return_seg)
        self.return_meta = bool(return_meta)
        self.cache_ram = bool(cache_ram)

        self.items: List[Dict] = []
        self._seq_cache: Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]] = {}
        self._frame_cache: Dict[Tuple[str, int], Tuple[np.ndarray, Optional[np.ndarray]]] = {}
        self._triplet_npz_cache: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]]] = None

        self._build_index(require_direct_ac=require_direct_ac, max_per_patient=max_triplets_per_patient)
        if self.cache_ram and self.items:
            self._populate_cache(cache_workers=cache_workers)

    def _build_index(self, require_direct_ac: bool, max_per_patient: Optional[int]):
        if self.source_path.endswith(".jsonl"):
            rows, _ = _load_jsonl(self.source_path)
            if not rows:
                raise ValueError(f"Empty jsonl manifest: {self.source_path}")
            sample = rows[0]

            # Format 1: Sequence-indexed triplet manifest
            if _extract_triplet_indices(sample) is not None and _extract_seq_path(sample) is not None:
                for r in rows:
                    ia, ib, ic = _extract_triplet_indices(r)
                    sp = _extract_seq_path(r)
                    self.items.append(
                        {
                            "mode": "seq_indexed",
                            "patient_id": str(r.get("patient_id", "unknown")),
                            "seq_npz_path": sp,
                            "idx_a": ia,
                            "idx_b": ib,
                            "idx_c": ic,
                            "triplet_type": str(r.get("triplet_type", r.get("pair_type", "triplet"))),
                            "image_quality": str(r.get("image_quality", "unknown")),
                            "spacing": r.get("spacing", None),
                        }
                    )
                return

            # Format 3: Explicit 3-pair paths manifest
            if "pair_ab_path" in sample and "pair_bc_path" in sample:
                for r in rows:
                    self.items.append(
                        {
                            "mode": "pair_chain",
                            "patient_id": str(r.get("patient_id", "unknown")),
                            "idx_a": int(r.get("idx_a", -1)),
                            "idx_b": int(r.get("idx_b", -2)),
                            "idx_c": int(r.get("idx_c", -3)),
                            "triplet_type": str(r.get("triplet_type", "triplet")),
                            "pair_ab_path": r["pair_ab_path"],
                            "pair_bc_path": r["pair_bc_path"],
                            "pair_ac_path": r.get("pair_ac_path", None),
                            "image_quality": str(r.get("image_quality", "unknown")),
                            "spacing": r.get("spacing", None),
                        }
                    )
                return

            # Format 4: Standard pair manifest -> auto-mine same-patient triplets
            if "src_idx" in sample and "tgt_idx" in sample and "npz_path" in sample:
                self.items = _mine_triplets_from_pair_items(
                    rows,
                    require_direct_ac=require_direct_ac,
                    max_per_patient=max_per_patient,
                )
                if not self.items:
                    raise ValueError(f"No valid same-patient triplets could be mined from {self.source_path}")
                return

            # Format 2: Direct triplet .npz manifest
            if "npz_path" in sample:
                for r in rows:
                    self.items.append(
                        {
                            "mode": "triplet_npz",
                            "patient_id": str(r.get("patient_id", "unknown")),
                            "npz_path": r["npz_path"],
                            "idx_a": int(r.get("idx_a", 0)),
                            "idx_b": int(r.get("idx_b", 1)),
                            "idx_c": int(r.get("idx_c", 2)),
                            "triplet_type": str(r.get("triplet_type", "triplet")),
                            "image_quality": str(r.get("image_quality", "unknown")),
                            "spacing": r.get("spacing", None),
                        }
                    )
                return

            raise ValueError(f"Unrecognized triplet/pair jsonl schema in {self.source_path}: keys={list(sample.keys())}")

        # Fallback: directory or glob of triplet .npz files
        raw_items = load_items(self.source_path)
        for r in raw_items:
            self.items.append(
                {
                    "mode": "triplet_npz",
                    "patient_id": str(r.get("patient_id", os.path.basename(r["npz_path"]))),
                    "npz_path": r["npz_path"],
                    "idx_a": 0,
                    "idx_b": 1,
                    "idx_c": 2,
                    "triplet_type": "triplet",
                    "image_quality": "unknown",
                    "spacing": None,
                }
            )

    @staticmethod
    def _load_seq_npz(path: str, load_seg: bool) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        with np.load(path, allow_pickle=True) as data:
            frames = None
            for k in ("frames", "images", "imgs", "video", "data"):
                if k in data.files:
                    frames = _to_uint8(data[k])
                    break
            if frames is None:
                raise KeyError(f"Sequence npz {path} missing frames/images key; found {data.files}")
            segs = None
            if load_seg:
                for k in ("segs", "masks", "gt", "labels"):
                    if k in data.files:
                        segs = data[k].astype(np.uint8)
                        break
        return frames, segs

    @staticmethod
    def _load_triplet_npz(path: str, load_seg: bool):
        with np.load(path, allow_pickle=True) as data:
            for ka, kb, kc in (
                ("img_a", "img_b", "img_c"),
                ("frame_a", "frame_b", "frame_c"),
                ("a", "b", "c"),
            ):
                if ka in data.files and kb in data.files and kc in data.files:
                    ia, ib, ic = _to_uint8(data[ka]), _to_uint8(data[kb]), _to_uint8(data[kc])
                    break
            else:
                raise KeyError(f"Triplet npz {path} missing img_a/b/c keys; found {data.files}")
            sa = sb = sc = None
            if load_seg:
                for ka, kb, kc in (
                    ("seg_a", "seg_b", "seg_c"),
                    ("gt_a", "gt_b", "gt_c"),
                    ("mask_a", "mask_b", "mask_c"),
                ):
                    if ka in data.files and kb in data.files and kc in data.files:
                        sa = data[ka].astype(np.uint8)
                        sb = data[kb].astype(np.uint8)
                        sc = data[kc].astype(np.uint8)
                        break
        return ia, ib, ic, sa, sb, sc

    def _populate_cache(self, cache_workers: int = 8):
        mode = self.items[0]["mode"]
        if mode == "seq_indexed":
            unique_paths = sorted(set(it["seq_npz_path"] for it in self.items))
            with ThreadPoolExecutor(max_workers=max(1, int(cache_workers))) as ex:
                loaded = list(ex.map(lambda p: self._load_seq_npz(p, self.return_seg), unique_paths))
            self._seq_cache = dict(zip(unique_paths, loaded))
        elif mode == "pair_chain":
            # Deduplicate unique (patient_id, frame_idx) -> load each needed pair npz once
            needed_sources: Dict[Tuple[str, int], Tuple[str, str]] = {}
            for it in self.items:
                pid = it["patient_id"]
                ka = (pid, int(it["idx_a"]))
                kb = (pid, int(it["idx_b"]))
                kc = (pid, int(it["idx_c"]))
                if ka not in needed_sources:
                    needed_sources[ka] = (it["pair_ab_path"], "moving")
                if kb not in needed_sources:
                    needed_sources[kb] = (it["pair_ab_path"], "fixed")
                if kc not in needed_sources:
                    needed_sources[kc] = (it["pair_bc_path"], "fixed")

            # Group by unique pair npz path so each file is opened at most once
            by_file: Dict[str, List[Tuple[Tuple[str, int], str]]] = {}
            for fkey, (fpath, side) in needed_sources.items():
                by_file.setdefault(fpath, []).append((fkey, side))

            def _read_pair_frames(entry):
                fpath, reqs = entry
                m, f, ms, fs, _ = npzload(fpath)
                out = []
                for fkey, side in reqs:
                    im = _to_uint8(m if side == "moving" else f)
                    sg = None
                    if self.return_seg:
                        raw_s = ms if side == "moving" else fs
                        sg = raw_s.astype(np.uint8) if raw_s is not None else np.zeros_like(im, dtype=np.uint8)
                    out.append((fkey, (im, sg)))
                return out

            with ThreadPoolExecutor(max_workers=max(1, int(cache_workers))) as ex:
                for batch_res in ex.map(_read_pair_frames, list(by_file.items())):
                    for fkey, val in batch_res:
                        self._frame_cache[fkey] = val
        elif mode == "triplet_npz":
            with ThreadPoolExecutor(max_workers=max(1, int(cache_workers))) as ex:
                self._triplet_npz_cache = list(
                    ex.map(lambda it: self._load_triplet_npz(it["npz_path"], self.return_seg), self.items)
                )

    def _read_item_raw(self, index: int):
        it = self.items[index]
        mode = it["mode"]
        if mode == "seq_indexed":
            sp = it["seq_npz_path"]
            if sp in self._seq_cache:
                frames, segs = self._seq_cache[sp]
            else:
                frames, segs = self._load_seq_npz(sp, self.return_seg)
            ia, ib, ic = it["idx_a"], it["idx_b"], it["idx_c"]
            imgs = [_to_float01(frames[ia]), _to_float01(frames[ib]), _to_float01(frames[ic])]
            if self.return_seg:
                if segs is not None:
                    out_segs = [segs[ia].astype(np.int16), segs[ib].astype(np.int16), segs[ic].astype(np.int16)]
                else:
                    out_segs = [np.zeros_like(im, dtype=np.int16) for im in imgs]
            else:
                out_segs = None
            return imgs, out_segs, it

        if mode == "pair_chain":
            pid = it["patient_id"]
            ka, kb, kc = (pid, int(it["idx_a"])), (pid, int(it["idx_b"])), (pid, int(it["idx_c"]))
            if ka in self._frame_cache and kb in self._frame_cache and kc in self._frame_cache:
                fa, sa = self._frame_cache[ka]
                fb, sb = self._frame_cache[kb]
                fc, sc = self._frame_cache[kc]
                imgs = [_to_float01(fa), _to_float01(fb), _to_float01(fc)]
                out_segs = (
                    [sa.astype(np.int16), sb.astype(np.int16), sc.astype(np.int16)]
                    if (self.return_seg and sa is not None)
                    else None
                )
            else:
                ma, mb, msa, msb, _ = npzload(it["pair_ab_path"])
                _, mc, _, msc, _ = npzload(it["pair_bc_path"])
                imgs = [_to_float01(ma), _to_float01(mb), _to_float01(mc)]
                if self.return_seg:
                    out_segs = [
                        (msa.astype(np.int16) if msa is not None else np.zeros_like(imgs[0], dtype=np.int16)),
                        (msb.astype(np.int16) if msb is not None else np.zeros_like(imgs[1], dtype=np.int16)),
                        (msc.astype(np.int16) if msc is not None else np.zeros_like(imgs[2], dtype=np.int16)),
                    ]
                else:
                    out_segs = None
            return imgs, out_segs, it

        # mode == "triplet_npz"
        if self._triplet_npz_cache is not None:
            fa, fb, fc, sa, sb, sc = self._triplet_npz_cache[index]
        else:
            fa, fb, fc, sa, sb, sc = self._load_triplet_npz(it["npz_path"], self.return_seg)
        imgs = [_to_float01(fa), _to_float01(fb), _to_float01(fc)]
        if self.return_seg:
            out_segs = [
                (sa.astype(np.int16) if sa is not None else np.zeros_like(imgs[0], dtype=np.int16)),
                (sb.astype(np.int16) if sb is not None else np.zeros_like(imgs[1], dtype=np.int16)),
                (sc.astype(np.int16) if sc is not None else np.zeros_like(imgs[2], dtype=np.int16)),
            ]
        else:
            out_segs = None
        return imgs, out_segs, it

    def __getitem__(self, index: int):
        imgs, segs, it = self._read_item_raw(index)
        imgs = [im[None, ...] if im.ndim == 2 else im for im in imgs]
        if segs is not None:
            segs = [sg[None, ...] if sg.ndim == 2 else sg for sg in segs]

        if self.transforms is not None:
            imgs, segs = self.transforms(imgs, segs)

        t_imgs = tuple(torch.from_numpy(np.ascontiguousarray(im, dtype=np.float32)) for im in imgs)
        meta = {
            "patient_id": it["patient_id"],
            "triplet_type": it["triplet_type"],
            "idx_a": int(it["idx_a"]),
            "idx_b": int(it["idx_b"]),
            "idx_c": int(it["idx_c"]),
            "image_quality": it.get("image_quality", "unknown"),
        }

        if self.return_seg:
            t_segs = tuple(torch.from_numpy(np.ascontiguousarray(sg, dtype=np.int16)) for sg in segs)
            return (*t_imgs, *t_segs, meta) if self.return_meta else (*t_imgs, *t_segs)
        return (*t_imgs, meta) if self.return_meta else t_imgs

    def __len__(self) -> int:
        return len(self.items)


def build_balanced_triplet_sampler(dataset: CardiacTripletDataset) -> Tuple[WeightedRandomSampler, Dict[str, int]]:
    """Balance sampling across triplet types (e.g., ED->Mid->ES vs stride chains)."""
    counts: Dict[str, int] = {}
    ttypes = [str(it.get("triplet_type", "triplet")) for it in dataset.items]
    for t in ttypes:
        counts[t] = counts.get(t, 0) + 1
    weights = [1.0 / max(counts[t], 1) for t in ttypes]
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True), counts
