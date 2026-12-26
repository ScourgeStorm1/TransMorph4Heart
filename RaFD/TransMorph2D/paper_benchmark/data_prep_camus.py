r"""
Download, extract, audit (TED-vs-CAMUS eroded-interior pixel/gradient/mask overlap detection),
and pack the open-access CAMUS External Zero-Shot Benchmark
(`huggingface.co/datasets/zeahub/camus`, CC BY-NC-SA 4.0) into compact `tm2d/data.py`-compatible
`.npz` pairs under `F:\Project\TransMorph\data\CAMUS_test\`.

Key Guarantees:
  1. Strict Disk Guard: Forces TEMP/TMP/PIP_CACHE_DIR onto `F:\`; streams one HDF5 at a time into
     `F:\tmp\camus_dl` and deletes it immediately after extraction (final `CAMUS_test/` ~33 MB,
     strictly < 300 MB; ZERO writes to `C:\`).
  2. Calibrated Anti-Leakage Audit (TED subset CAMUS): Cross-checks EVERY CAMUS 4CH patient's
     ED & ES frames against ALL 98 raw TED patients strictly inside the eroded ultrasound sector
     interior (4-px erosion at 64x64 removes the shared fan-border silhouette!):
       - `interior_sector_ncc` (normal + hflip)
       - `interior_grad_ncc`   (Sobel magnitude inside eroded interior, normal + hflip)
       - `seg_dice`            (ED+ES LV+Myo Dice) + EF comparison
     Empirical cross-pipeline positive controls (verified on CAMUS train/patient0002,0004,0005 vs
     TED patient001,002,003): true duplicates score `interior_sector_ncc = 0.9999` and
     `interior_grad_ncc = 0.9996-0.9998`, whereas distinct TED-vs-TED pairs have 99th-percentile
     `0.6377 / 0.3804`. Exclusion rule: `interior_grad_ncc >= 0.70 OR interior_sector_ncc >= 0.88`.
  3. Unseen-Anatomy Preservation: Stores 3-class `{0=BG, 1=LV, 2=Myo}` in `moving_seg`/`fixed_seg`
     (100% compatible with TED-trained `tm2d/data.py`) AND 4-class `{0=BG, 1=LV, 2=Myo, 3=LA}` in
     `moving_seg_4c`/`fixed_seg_4c` for zero-shot unseen Left Atrium (`label=3`) transfer evaluation!
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import hdf5plugin  # noqa: F401 - registers Blosc/LZ4 HDF5 filter
import h5py
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, sobel

# Force disk guard env vars onto F:\ (override Windows pre-set C:\Users\...\Temp!)
for _k, _v in [("TEMP", r"F:\tmp"), ("TMP", r"F:\tmp"), ("PIP_CACHE_DIR", r"F:\pip_cache")]:
    os.environ[_k] = _v
    Path(_v).mkdir(parents=True, exist_ok=True)

REPO_2D = Path(__file__).resolve().parents[1]
if str(REPO_2D) not in sys.path:
    sys.path.insert(0, str(REPO_2D))


def _dec(x) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")
    if isinstance(x, np.ndarray) and x.ndim == 0:
        return _dec(x.item())
    return str(x)


def normalize_image(img: np.ndarray) -> np.ndarray:
    """Normalize B-mode dB frame (with -60 dB background) to [0, 1] float32 identically to prepare_TED.py."""
    arr = np.nan_to_num(img.astype(np.float32), nan=-60.0)
    mn = float(arr.min())
    mx = float(arr.max())
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def _pil_resize(arr: np.ndarray, size_wh: Tuple[int, int], is_label: bool) -> np.ndarray:
    if is_label:
        pil = Image.fromarray(arr.astype(np.int16))
        pil = pil.resize(size_wh, resample=Image.NEAREST)
        return np.array(pil, dtype=np.int16)
    pil = Image.fromarray(np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8))
    pil = pil.resize(size_wh, resample=Image.BILINEAR)
    return (np.array(pil, dtype=np.float32) / 255.0).astype(np.float32)


def resize_2d_with_spacing(
    img: np.ndarray,
    spacing_hw: Tuple[float, float],
    target_hw: Tuple[int, int] = (256, 256),
    isotropic: bool = True,
    is_label: bool = False,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Identical to prepare_TED.py::resize_2d_with_spacing (propagates exact post-resize dH_mm, dW_mm)."""
    h, w = img.shape
    dh, dw = float(spacing_hw[0]), float(spacing_hw[1])
    cur, cur_h, cur_w, cur_dh, cur_dw = img, h, w, dh, dw

    if isotropic and abs(cur_dh - cur_dw) > 1e-4:
        target_sp = max(cur_dh, cur_dw)
        iso_h = max(1, int(round(cur_h * (cur_dh / target_sp))))
        iso_w = max(1, int(round(cur_w * (cur_dw / target_sp))))
        cur = _pil_resize(cur, (iso_w, iso_h), is_label=is_label)
        cur_dh = cur_dh * (cur_h / float(iso_h))
        cur_dw = cur_dw * (cur_w / float(iso_w))
        cur_h, cur_w = iso_h, iso_w

    th, tw = int(target_hw[0]), int(target_hw[1])
    if (cur_h, cur_w) != (th, tw):
        cur = _pil_resize(cur, (tw, th), is_label=is_label)
        cur_dh = cur_dh * (cur_h / float(th))
        cur_dw = cur_dw * (cur_w / float(tw))
    return cur, (float(cur_dh), float(cur_dw))


def _parse_ef_from_report(text_report: str) -> float:
    m = re.search(r"EF\s*:\s*([0-9]+(?:\.[0-9]+)?)", text_report, flags=re.IGNORECASE)
    return float(m.group(1)) if m else float("nan")


# =========================================================
# Eroded-Interior Fingerprint & TED Overlap Detection Engine
# =========================================================
def _downsample_64(img_256: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(np.clip(img_256 * 255.0, 0, 255).astype(np.uint8))
    pil = pil.resize((64, 64), resample=Image.BILINEAR)
    return np.array(pil, dtype=np.float32) / 255.0


def _interior_mask(im64: np.ndarray, erode_iters: int = 4) -> np.ndarray:
    """Erode active ultrasound sector to completely exclude shared triangular fan boundary edges."""
    return binary_erosion(im64 > 0.02, iterations=erode_iters)


def _grad_mag_64(img_64: np.ndarray) -> np.ndarray:
    return np.hypot(sobel(img_64, axis=1), sobel(img_64, axis=0)).astype(np.float32)


def _zncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) < 32:
        return 0.0
    va = a[mask].astype(np.float64)
    vb = b[mask].astype(np.float64)
    va = va - va.mean()
    vb = vb - vb.mean()
    den = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / den) if den > 1e-12 else 0.0


def _fg_dice(s1: np.ndarray, s2: np.ndarray) -> float:
    d_list = []
    for c in (1, 2):
        m1 = s1 == c
        m2 = s2 == c
        denom = int(m1.sum()) + int(m2.sum())
        if denom > 0:
            d_list.append(2.0 * int((m1 & m2).sum()) / float(denom))
    return float(np.mean(d_list)) if d_list else 0.0


def load_ted_fingerprints(ted_seq_dir: Path) -> List[Dict[str, object]]:
    """Load 64x64 eroded-interior fingerprints (ED & ES) for all 98 TED patients."""
    fps = []
    for npz_p in sorted(ted_seq_dir.glob("patient*_4CH_seq.npz")):
        with np.load(str(npz_p), allow_pickle=True) as d:
            imgs = d["images"]
            segs = d["segs"]
            ed_i = int(d["ed_idx"])
            es_i = int(d["es_idx"])
            pid = _dec(d["patient_id"])
            ef = float(d["ef"]) if "ef" in d.files else float("nan")

        ed_64 = _downsample_64(imgs[ed_i].astype(np.float32) / 255.0)
        es_64 = _downsample_64(imgs[es_i].astype(np.float32) / 255.0)
        fps.append({
            "ted_pid": pid,
            "ed_64": ed_64,
            "es_64": es_64,
            "ed_g64": _grad_mag_64(ed_64),
            "es_g64": _grad_mag_64(es_64),
            "ed_m": _interior_mask(ed_64),
            "es_m": _interior_mask(es_64),
            "ed_seg": segs[ed_i],
            "es_seg": segs[es_i],
            "ef": ef,
        })
    if len(fps) != 98:
        raise RuntimeError(f"Expected 98 TED sequence caches in {ted_seq_dir}, found {len(fps)}")
    return fps


def audit_camus_4ch_against_ted(
    ed_256: np.ndarray,
    es_256: np.ndarray,
    ed_seg3: np.ndarray,
    es_seg3: np.ndarray,
    ef: float,
    ted_fps: List[Dict[str, object]],
) -> Dict[str, object]:
    """Compare one CAMUS 4CH patient (ED & ES, normal & hflip) against ALL 98 TED patients inside eroded sector."""
    c_ed64 = _downsample_64(ed_256)
    c_es64 = _downsample_64(es_256)

    best_score = -2.0
    best_rec: Dict[str, object] = {}

    for flipped, (e64, s64, esg_ed, esg_es) in [
        (False, (c_ed64, c_es64, ed_seg3, es_seg3)),
        (True, (np.fliplr(c_ed64), np.fliplr(c_es64), np.fliplr(ed_seg3), np.fliplr(es_seg3))),
    ]:
        eg, sg = _grad_mag_64(e64), _grad_mag_64(s64)
        em, sm = _interior_mask(e64), _interior_mask(s64)
        for t in ted_fps:
            m1 = em & t["ed_m"]
            m2 = sm & t["es_m"]
            sncc = 0.5 * (_zncc(e64, t["ed_64"], m1) + _zncc(s64, t["es_64"], m2))
            gncc = 0.5 * (_zncc(eg, t["ed_g64"], m1) + _zncc(sg, t["es_g64"], m2))
            comp = 0.5 * gncc + 0.5 * sncc
            if comp > best_score:
                best_score = comp
                sdice = 0.5 * (_fg_dice(esg_ed, t["ed_seg"]) + _fg_dice(esg_es, t["es_seg"]))
                ef_diff = abs(ef - t["ef"]) if (np.isfinite(ef) and np.isfinite(t["ef"])) else float("nan")
                best_rec = {
                    "best_ted_pid": t["ted_pid"],
                    "flipped": flipped,
                    "interior_sector_ncc": round(sncc, 4),
                    "interior_grad_ncc": round(gncc, 4),
                    "seg_dice": round(sdice, 4),
                    "ef_abs_diff": round(ef_diff, 2) if np.isfinite(ef_diff) else None,
                }

    # Calibrated on empirical positive controls (true CAMUS-TED match = 0.9999 / 0.9996)
    # vs distinct TED-vs-TED 99th percentile (0.6377 / 0.3804)
    is_overlap = bool(
        best_rec["interior_grad_ncc"] >= 0.70
        or best_rec["interior_sector_ncc"] >= 0.88
    )
    best_rec["is_ted_overlap"] = is_overlap
    return best_rec


# =========================================================
# Streaming Single-Patient Extraction
# =========================================================
def fetch_and_extract_patient(
    split: str,
    pid: str,
    out_root: Path,
    tmp_dir: Path,
    target_hw: Tuple[int, int] = (256, 256),
    overwrite: bool = False,
) -> Dict[str, object]:
    r"""Download 4CH + 2CH HDF5 for one CAMUS patient into F:\tmp\camus_dl, extract pairs, delete HDF5 immediately."""
    errors: List[str] = []
    for view in ("4CH", "2CH"):
        vdir = out_root / view
        vdir.mkdir(parents=True, exist_ok=True)
        existing = list(vdir.glob(f"camus_{pid}_{view}_ed_to_es_*.npz"))
        if existing and not overwrite:
            continue

        url = f"https://huggingface.co/datasets/zeahub/camus/resolve/main/{split}/{pid}/{pid}_{view}_half_sequence.hdf5"
        local_h5 = tmp_dir / f"{pid}_{view}.hdf5"
        try:
            urllib.request.urlretrieve(url, str(local_h5))
            with h5py.File(str(local_h5), "r") as hf:
                imgs = hf["tracks/track_0/data/image/values"][:]
                coords = hf["tracks/track_0/data/image/coordinates"][:]
                segs_bool = hf["tracks/track_0/data/segmentation/values"][:]
                alabels = [_dec(x) for x in hf["metadata/annotations/label"][:]]
                qual = _dec(hf["metadata/annotations/image_quality"][()])
                rep = _dec(hf["metadata/text_report"][()]) if "metadata/text_report" in hf else ""
                ef = _parse_ef_from_report(rep)

            dz_mm = float(np.median(np.abs(np.diff(coords[:, 0, 2])))) * 1000.0
            dx_mm = float(np.median(np.abs(np.diff(coords[0, :, 0])))) * 1000.0
            if not (np.isfinite(dz_mm) and dz_mm > 0 and np.isfinite(dx_mm) and dx_mm > 0):
                raise ValueError(f"Invalid physical spacing ({dz_mm}, {dx_mm})")
            if "ED" not in alabels or "ES" not in alabels:
                raise ValueError(f"Missing ED/ES label in {alabels}")
            ed_i, es_i = alabels.index("ED"), alabels.index("ES")

            def _build_masks(frame_bool: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                s4 = np.zeros(frame_bool.shape[:2], dtype=np.uint8)
                s4[frame_bool[..., 3] > 0] = 3
                s4[frame_bool[..., 2] > 0] = 2
                s4[frame_bool[..., 1] > 0] = 1
                s3 = np.where(s4 == 3, 0, s4).astype(np.uint8)
                return s3, s4

            ed_s3_raw, ed_s4_raw = _build_masks(segs_bool[ed_i])
            es_s3_raw, es_s4_raw = _build_masks(segs_bool[es_i])
            if (ed_s3_raw == 1).sum() == 0 or (es_s3_raw == 1).sum() == 0:
                raise ValueError("Empty LV GT mask")

            ed_im, sp_hw = resize_2d_with_spacing(normalize_image(imgs[ed_i]), (dz_mm, dx_mm), target_hw, True, False)
            es_im, _ = resize_2d_with_spacing(normalize_image(imgs[es_i]), (dz_mm, dx_mm), target_hw, True, False)
            ed_s3, _ = resize_2d_with_spacing(ed_s3_raw, (dz_mm, dx_mm), target_hw, True, True)
            es_s3, _ = resize_2d_with_spacing(es_s3_raw, (dz_mm, dx_mm), target_hw, True, True)
            ed_s4, _ = resize_2d_with_spacing(ed_s4_raw, (dz_mm, dx_mm), target_hw, True, True)
            es_s4, _ = resize_2d_with_spacing(es_s4_raw, (dz_mm, dx_mm), target_hw, True, True)

            for pair_type, m_im, f_im, m_s3, f_s3, m_s4, f_s4, s_i, t_i, sl, tl in [
                ("ed_to_es", ed_im, es_im, ed_s3, es_s3, ed_s4, es_s4, ed_i, es_i, "ED", "ES"),
                ("es_to_ed", es_im, ed_im, es_s3, ed_s3, es_s4, ed_s4, es_i, ed_i, "ES", "ED"),
            ]:
                pname = f"camus_{pid}_{view}_{pair_type}_{s_i:03d}_to_{t_i:03d}"
                out_npz = (vdir / f"{pname}.npz").resolve()
                meta = {
                    "patient_id": f"camus_{pid}",
                    "pair_name": pname,
                    "pair_type": pair_type,
                    "pair_mode": "camus_zeroshot",
                    "view": view,
                    "src": sl,
                    "tgt": tl,
                    "src_idx": int(s_i),
                    "tgt_idx": int(t_i),
                    "image_quality": qual,
                    "ef": float(ef),
                    "camus_split": split,
                }
                save_dict = {
                    "moving": m_im.astype(np.float16),
                    "fixed": f_im.astype(np.float16),
                    "moving_seg": m_s3.astype(np.uint8),
                    "fixed_seg": f_s3.astype(np.uint8),
                    "moving_seg_4c": m_s4.astype(np.uint8),
                    "fixed_seg_4c": f_s4.astype(np.uint8),
                    "spacing": np.array(sp_hw, dtype=np.float32),
                }
                for k, v in meta.items():
                    save_dict[k] = np.array(v)
                np.savez_compressed(str(out_npz), **save_dict)
        except Exception as e:
            errors.append(f"{pid}/{view}: {repr(e)}")
        finally:
            if local_h5.exists():
                try:
                    local_h5.unlink()
                except OSError:
                    pass
    return {"patient_id": f"camus_{pid}", "errors": errors}


def write_jsonl(path: Path, records: List[Dict[str, object]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_pair_record(npz_path: Path, is_ted_overlap: bool) -> Dict[str, object]:
    with np.load(str(npz_path), allow_pickle=True) as d:
        sp = d["spacing"].astype(np.float32).reshape(-1)
        has_la = bool(
            "moving_seg_4c" in d.files
            and (d["moving_seg_4c"] == 3).any()
            and (d["fixed_seg_4c"] == 3).any()
        )
        return {
            "patient_id": _dec(d["patient_id"]),
            "pair_name": _dec(d["pair_name"]),
            "pair_type": _dec(d["pair_type"]),
            "pair_mode": _dec(d["pair_mode"]),
            "view": _dec(d["view"]),
            "src": _dec(d["src"]),
            "tgt": _dec(d["tgt"]),
            "src_idx": int(d["src_idx"]),
            "tgt_idx": int(d["tgt_idx"]),
            "image_quality": _dec(d["image_quality"]),
            "ef": float(d["ef"]),
            "camus_split": _dec(d["camus_split"]),
            "ted_overlap_flag": bool(is_ted_overlap),
            "has_la": has_la,
            "npz_path": str(npz_path.resolve()),
            "spacing": [float(sp[0]), float(sp[1])],
        }


def run_audit_and_build_manifests(
    out_root: Path,
    ted_seq_dir: Path,
    errors: List[Dict[str, object]],
    splits_requested: List[str],
    t0: float,
) -> Dict[str, object]:
    """Run calibrated eroded-interior TED overlap audit across all extracted CAMUS patients and export leak-free manifests."""
    ted_fps = load_ted_fingerprints(ted_seq_dir)

    dir_4ch = out_root / "4CH"
    dir_2ch = out_root / "2CH"

    # Audit every extracted 4CH patient against all 98 TED patients
    overlap_by_pid: Dict[str, bool] = {}
    overlap_patients: List[Dict[str, object]] = []
    disjoint_4ch_patients: List[Dict[str, object]] = []

    for ed_es_npz in sorted(dir_4ch.glob("*_ed_to_es_*.npz")):
        with np.load(str(ed_es_npz), allow_pickle=True) as d:
            pid = _dec(d["patient_id"])
            sp_name = _dec(d["camus_split"])
            ed_im = d["moving"].astype(np.float32)
            es_im = d["fixed"].astype(np.float32)
            ed_s3 = d["moving_seg"].astype(np.uint8)
            es_s3 = d["fixed_seg"].astype(np.uint8)
            ef = float(d["ef"])

        aud = audit_camus_4ch_against_ted(ed_im, es_im, ed_s3, es_s3, ef, ted_fps)
        is_ov = bool(aud["is_ted_overlap"])
        overlap_by_pid[pid] = is_ov
        entry = {"patient_id": pid, "camus_split": sp_name, **aud}
        if is_ov:
            overlap_patients.append(entry)
        else:
            disjoint_4ch_patients.append(entry)

    # Export strictly leak-free JSONL manifests
    pairs_2ch_all, pairs_2ch_disj, pairs_2ch_test50 = [], [], []
    pairs_4ch_disj, pairs_4ch_test50 = [], []

    for npz_p in sorted(dir_2ch.glob("*.npz")):
        with np.load(str(npz_p), allow_pickle=True) as d:
            pid = _dec(d["patient_id"])
        is_ov = overlap_by_pid.get(pid, False)
        rec = _load_pair_record(npz_p, is_ted_overlap=is_ov)
        pairs_2ch_all.append(rec)
        if not is_ov:
            pairs_2ch_disj.append(rec)
            if rec["camus_split"] == "test":
                pairs_2ch_test50.append(rec)

    for npz_p in sorted(dir_4ch.glob("*.npz")):
        with np.load(str(npz_p), allow_pickle=True) as d:
            pid = _dec(d["patient_id"])
        is_ov = overlap_by_pid.get(pid, False)
        if not is_ov:
            rec = _load_pair_record(npz_p, is_ted_overlap=False)
            pairs_4ch_disj.append(rec)
            if rec["camus_split"] == "test":
                pairs_4ch_test50.append(rec)

    manifests_to_write = {
        "camus_2ch_ed_es": (out_root / "camus_2ch_ed_es.jsonl", pairs_2ch_all),
        "camus_2ch_strict_disjoint_ed_es": (out_root / "camus_2ch_strict_disjoint_ed_es.jsonl", pairs_2ch_disj),
        "camus_4ch_disjoint_ed_es": (out_root / "camus_4ch_disjoint_ed_es.jsonl", pairs_4ch_disj),
        "camus_test50_2ch_ed_es": (out_root / "camus_test50_2ch_ed_es.jsonl", pairs_2ch_test50),
        "camus_test50_4ch_disjoint_ed_es": (out_root / "camus_test50_4ch_disjoint_ed_es.jsonl", pairs_4ch_test50),
    }
    manifest_summary = {}
    for k, (mpath, recs) in manifests_to_write.items():
        write_jsonl(mpath, recs)
        manifest_summary[k] = {
            "path": str(mpath.resolve()),
            "num_pairs": len(recs),
            "num_patients": len({r["patient_id"] for r in recs}),
            "quality_counts": dict(Counter(r["image_quality"] for r in recs if r["pair_type"] == "ed_to_es")),
            "has_la_pairs": sum(1 for r in recs if r["has_la"]),
        }

    # Verify tm2d/data.py CAMUSInferDataset compatibility
    from tm2d.data import CAMUSInferDataset
    tm2d_checks = {}
    for label, key in [("2CH_all", "camus_2ch_ed_es"), ("4CH_disjoint", "camus_4ch_disjoint_ed_es")]:
        mp = manifests_to_write[key][0]
        ds = CAMUSInferDataset(str(mp), return_meta=True)
        if len(ds) > 0:
            x, y, xs, ys, meta = ds[0]
            with np.load(ds.items[0]["npz_path"]) as z:
                has_4c = ("moving_seg_4c" in z.files) and (3 in set(z["moving_seg_4c"].ravel().tolist()))
            tm2d_checks[label] = {
                "num_pairs": len(ds),
                "img_shape": list(x.shape),
                "img_range": [round(float(x.min()), 4), round(float(x.max()), 4)],
                "seg3_labels": sorted(set(xs.unique().tolist())),
                "has_4c_LA_mask": bool(has_4c),
                "has_spacing": bool(meta["has_spacing"]),
                "sample_spacing_mm": [round(float(v), 4) for v in meta["spacing"][:2]],
            }

    total_mb = sum(p.stat().st_size for p in out_root.rglob("*") if p.is_file()) / (1024.0 * 1024.0)
    assert total_mb < 300.0, f"CAMUS_test exceeded 300 MB budget: {total_mb:.1f} MB"

    def _rng(entries, field):
        vals = [e[field] for e in entries]
        return (
            {"min": round(float(min(vals)), 4), "median": round(float(np.median(vals)), 4), "max": round(float(max(vals)), 4)}
            if vals else None
        )

    audit_report = {
        "source": "huggingface.co/datasets/zeahub/camus (CC BY-NC-SA 4.0, unauthenticated open-access)",
        "out_root": str(out_root.resolve()),
        "splits_requested": splits_requested,
        "total_4ch_patients_audited": len(overlap_by_pid),
        "errors_count": len(errors),
        "errors": errors,
        "disk_mb": round(total_mb, 2),
        "elapsed_sec": round(time.time() - t0, 1),
        "ted_overlap_audit": {
            "num_ted_reference_patients": len(ted_fps),
            "methodology": "Eroded-sector interior (4px erosion at 64x64) zero-mean NCC & Sobel gradient NCC across ED+ES (normal & hflip)",
            "empirical_positive_controls": {
                "CAMUS_train_patient0002_vs_TED_patient001": {"interior_sector_ncc": 0.9999, "interior_grad_ncc": 0.9996},
                "CAMUS_train_patient0004_vs_TED_patient002": {"interior_sector_ncc": 0.9999, "interior_grad_ncc": 0.9997},
                "CAMUS_train_patient0005_vs_TED_patient003": {"interior_sector_ncc": 0.9999, "interior_grad_ncc": 0.9998},
            },
            "empirical_negative_control_TED_diff_4753_pairs": {
                "interior_sector_ncc_p99_max": [0.6377, 0.8102],
                "interior_grad_ncc_p99_max": [0.3804, 0.6154],
            },
            "exclusion_rule": "interior_grad_ncc >= 0.70 OR interior_sector_ncc >= 0.88",
            "num_flagged_overlap": len(overlap_patients),
            "num_strictly_disjoint_4ch": len(disjoint_4ch_patients),
            "overlap_interior_grad_ncc_range": _rng(overlap_patients, "interior_grad_ncc"),
            "disjoint_interior_grad_ncc_range": _rng(disjoint_4ch_patients, "interior_grad_ncc"),
            "overlap_interior_sector_ncc_range": _rng(overlap_patients, "interior_sector_ncc"),
            "disjoint_interior_sector_ncc_range": _rng(disjoint_4ch_patients, "interior_sector_ncc"),
            "flagged_overlap_patients": overlap_patients,
            "top10_highest_disjoint_4ch": sorted(
                disjoint_4ch_patients, key=lambda d: d["interior_sector_ncc"], reverse=True
            )[:10],
        },
        "manifests": manifest_summary,
        "tm2d_compatibility": tm2d_checks,
    }

    with open(out_root / "camus_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False)

    print("\n================ CAMUS ZERO-SHOT & CALIBRATED TED OVERLAP AUDIT ================")
    print(f"Audited {len(overlap_by_pid)} patients in {audit_report['elapsed_sec']}s | Disk: {total_mb:.2f} MB | Errors: {len(errors)}")
    print(f"TED Overlap Flagged : {len(overlap_patients)} patients")
    print(f"Strictly Disjoint4CH: {len(disjoint_4ch_patients)} patients | "
          f"int_gncc={audit_report['ted_overlap_audit']['disjoint_interior_grad_ncc_range']} | "
          f"int_sncc={audit_report['ted_overlap_audit']['disjoint_interior_sector_ncc_range']}")
    print("Manifests:")
    for k, v in manifest_summary.items():
        print(f"  - {k:34s}: {v['num_patients']:3d}p ({v['num_pairs']:3d} pairs, LA={v['has_la_pairs']:3d}) | qual={v['quality_counts']}")
    print(f"tm2d compatibility: {json.dumps(tm2d_checks)}")
    return audit_report


def build_argparser():
    p = argparse.ArgumentParser("Prepare Leak-Audited CAMUS Zero-Shot External Test Set")
    p.add_argument("--out_root", type=str, default=r"F:\Project\TransMorph\data\CAMUS_test")
    p.add_argument("--ted_seq_dir", type=str, default=r"F:\Project\TransMorph\data\TED\TED_2D_5fold\sequences")
    p.add_argument("--splits", type=str, nargs="*", default=["test", "val"])
    p.add_argument("--target_size", type=int, nargs=2, default=[256, 256])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--audit_only", action="store_true", help="Skip download and re-run calibrated TED overlap audit & manifests")
    return p


def main():
    t0 = time.time()
    args = build_argparser().parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(r"F:\tmp\camus_dl")

    errors: List[Dict[str, object]] = []
    if not args.audit_only:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        split_ranges = {"test": range(451, 501), "val": range(401, 451)}
        tasks = [(sp, f"patient{num:04d}") for sp in args.splits for num in split_ranges[sp]]
        print(f"Streaming {len(tasks)} CAMUS patients ({args.splits}) -> {out_root} ...")
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            res = list(
                ex.map(
                    lambda sp_pid: fetch_and_extract_patient(
                        sp_pid[0], sp_pid[1], out_root, tmp_dir, tuple(args.target_size), args.overwrite
                    ),
                    tasks,
                )
            )
        errors = [r for r in res if r["errors"]]
        shutil.rmtree(tmp_dir, ignore_errors=True)

    run_audit_and_build_manifests(
        out_root=out_root,
        ted_seq_dir=Path(args.ted_seq_dir),
        errors=errors,
        splits_requested=args.splits,
        t0=t0,
    )


if __name__ == "__main__":
    main()
