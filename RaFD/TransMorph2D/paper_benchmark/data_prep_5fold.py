r"""
Build compact, leakage-verified Stratified 5-Fold CV splits, full-cycle sequence cache,
and monotonic cardiac-cycle triplet manifests for the 98-patient TED 4CH dataset.

Outputs under F:\Project\TransMorph\data\TED\TED_2D_5fold\ (< 450 MB total, strictly < 1.5 GB):
  - sequences/patientXXX_4CH_seq.npz   : compact uint8 [T, 256, 256] full cardiac cycles + segs
  - pair_pool/patientXXX/*.npz         : deduplicated float16 [256, 256] pairs (100% tm2d/data.py compatible)
  - canonical/{train_triplets,val_cycles,test_cycles}.jsonl
  - fold_{0..4}/{train_pairs,val_pairs,test_pairs,train_triplets,val_cycles,test_cycles}.jsonl
  - all_cycles.jsonl
  - 5fold_summary.json

Does NOT touch or overwrite F:\Project\TransMorph\data\TED\TED_2D_phases\.
"""

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk
from PIL import Image
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

# Force disk guard env vars onto F:\ (override Windows pre-set C:\Users\...\Temp!)
for _k, _v in [("TEMP", r"F:\tmp"), ("TMP", r"F:\tmp"), ("PIP_CACHE_DIR", r"F:\pip_cache")]:
    os.environ[_k] = _v
    Path(_v).mkdir(parents=True, exist_ok=True)


# =========================================================
# Exact Preprocessing Matching prepare_TED.py Bit-for-Bit
# =========================================================
def parse_info_cfg(cfg_path: Path) -> Dict[str, str]:
    info: Dict[str, str] = {}
    if not cfg_path.exists():
        return info
    for line in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return info


def normalize_image(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    mn = float(img.min())
    mx = float(img.max())
    if mx - mn < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - mn) / (mx - mn)).astype(np.float32)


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

    cur = img
    cur_h, cur_w = h, w
    cur_dh, cur_dw = dh, dw

    if isotropic and abs(cur_dh - cur_dw) > 1e-6:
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


def load_mhd_with_spacing(mhd_path: Path) -> Tuple[np.ndarray, Tuple[float, float]]:
    img = sitk.ReadImage(str(mhd_path))
    arr = sitk.GetArrayFromImage(img)
    sp = img.GetSpacing()
    return arr, (float(sp[1]), float(sp[0]))  # (dH_mm, dW_mm)


# =========================================================
# Pair & Triplet Construction Rules
# =========================================================
def build_patient_pair_specs(
    T: int,
    ed_idx: int,
    es_idx: int,
    augment_train_strides: List[int],
) -> Tuple[List[Tuple[int, int, str, str, str]], List[Tuple[int, int, str, str, str]]]:
    """
    Returns:
      canonical_pairs: 4 phase pairs (used in Train, Val, and Test)
      extra_train_pairs: intra-cycle stride pairs (used in Train ONLY)
    Matches prepare_TED.py::build_phase_pairs_for_patient exactly.
    """
    mid_idx = (ed_idx + es_idx) // 2
    canonical_pairs: List[Tuple[int, int, str, str, str]] = [
        (ed_idx, es_idx, "ed_to_es", "ED", "ES"),
        (es_idx, ed_idx, "es_to_ed", "ES", "ED"),
    ]
    if mid_idx != ed_idx and mid_idx != es_idx:
        canonical_pairs.append((ed_idx, mid_idx, "ed_to_mid", "ED", "MID"))
        canonical_pairs.append((mid_idx, es_idx, "mid_to_es", "MID", "ES"))

    seen = {(s, t) for s, t, _, _, _ in canonical_pairs}
    extra_train_pairs: List[Tuple[int, int, str, str, str]] = []
    for stride in augment_train_strides:
        if stride <= 0 or stride >= T:
            continue
        step = max(2, stride // 2)
        for t in range(0, T - stride, step):
            if (t, t + stride) not in seen:
                extra_train_pairs.append((t, t + stride, f"stride_{stride}", f"f{t}", f"f{t + stride}"))
                seen.add((t, t + stride))

    return canonical_pairs, extra_train_pairs


def build_patient_triplets(
    patient_id: str,
    view: str,
    seq_npz_path: str,
    T: int,
    ed_idx: int,
    es_idx: int,
    spacing_hw: Tuple[float, float],
    image_quality: str,
    ef: float,
) -> List[Dict[str, object]]:
    """
    Build strictly same-patient, temporally monotonic cardiac-cycle triplets (A, B, C)
    for unsupervised phase-transitive composition training:
      - Forward systolic/diastolic anchors: (ED, MID, ES), (ED, ES, T-1), (ES, MID_DIAST, T-1)
      - Reverse systolic anchor: (ES, MID, ED)
      - Multi-stride forward/reverse triplets across full cardiac cycle
    """
    mid_sys = (ed_idx + es_idx) // 2
    end_ed = T - 1
    mid_dia = (es_idx + end_ed) // 2

    specs: List[Tuple[int, int, int, str, str, str, str, str]] = []
    seen = set()

    def _add(a: int, b: int, c: int, ttype: str, direction: str, la: str, lb: str, lc: str):
        if not (0 <= a < T and 0 <= b < T and 0 <= c < T):
            return
        if direction == "forward" and not (a < b < c):
            return
        if direction == "reverse" and not (a > b > c):
            return
        key = (a, b, c)
        if key in seen:
            return
        seen.add(key)
        specs.append((a, b, c, ttype, direction, la, lb, lc))

    # Clinical cardiac-phase anchor triplets
    _add(ed_idx, mid_sys, es_idx, "ed_mid_es", "forward", "ED", "MID", "ES")
    _add(es_idx, mid_sys, ed_idx, "es_mid_ed", "reverse", "ES", "MID", "ED")
    _add(ed_idx, es_idx, end_ed, "ed_es_ed2", "forward", "ED", "ES", "ED2")
    _add(es_idx, mid_dia, end_ed, "es_diast_ed2", "forward", "ES", "MID_D", "ED2")

    # Multi-stride dense monotonic triplets covering contraction & relaxation
    for stride, step in [(4, 3), (6, 4), (8, 5)]:
        if 2 * stride < T:
            for t in range(0, T - 2 * stride, step):
                _add(t, t + stride, t + 2 * stride, f"stride_{stride}_{stride}", "forward",
                     f"f{t}", f"f{t + stride}", f"f{t + 2 * stride}")

    # Reverse multi-stride triplets for directional symmetry
    if 12 < T:
        for t in range(0, T - 12, 6):
            _add(t + 12, t + 6, t, "rev_stride_6_6", "reverse", f"f{t + 12}", f"f{t + 6}", f"f{t}")

    records: List[Dict[str, object]] = []
    for a, b, c, ttype, direction, la, lb, lc in specs:
        records.append({
            "patient_id": patient_id,
            "view": view,
            "triplet_name": f"{patient_id}_{view}_{ttype}_{a:03d}_{b:03d}_{c:03d}",
            "triplet_type": ttype,
            "direction": direction,
            "seq_npz_path": seq_npz_path,
            "idx_a": int(a),
            "idx_b": int(b),
            "idx_c": int(c),
            "lbl_a": la,
            "lbl_b": lb,
            "lbl_c": lc,
            "spacing": [float(spacing_hw[0]), float(spacing_hw[1])],
            "image_quality": image_quality,
            "ef": float(ef),
        })
    return records


# =========================================================
# Per-Patient Extraction into Shared Compact Cache
# =========================================================
def process_one_patient_shared(
    patient_dir: Path,
    out_root: Path,
    view: str = "4CH",
    target_hw: Tuple[int, int] = (256, 256),
    augment_train_strides: List[int] = (4, 8, 12),
    overwrite: bool = False,
) -> Dict[str, object]:
    pid = patient_dir.name
    seq_mhd = patient_dir / f"{pid}_{view}_sequence.mhd"
    gt_mhd = patient_dir / f"{pid}_{view}_sequence_gt.mhd"
    cfg_path = patient_dir / f"{pid}_{view}_info.cfg"

    info = parse_info_cfg(cfg_path)
    seq_raw, raw_sp = load_mhd_with_spacing(seq_mhd)
    gt_raw, _ = load_mhd_with_spacing(gt_mhd)
    T = min(int(seq_raw.shape[0]), int(gt_raw.shape[0]))

    ed_idx = int(info["ED"]) - 1
    es_idx = int(info["ES"]) - 1
    mid_idx = (ed_idx + es_idx) // 2
    quality = info.get("ImageQuality", "unknown")
    ef_val = float(info["EF"]) if "EF" in info else float("nan")
    sex = info.get("Sex", "unknown")
    age = info.get("Age", "unknown")

    # Resize every frame identically to prepare_TED.py
    imgs_f32 = np.empty((T, target_hw[0], target_hw[1]), dtype=np.float32)
    imgs_u8 = np.empty((T, target_hw[0], target_hw[1]), dtype=np.uint8)
    segs_u8 = np.empty((T, target_hw[0], target_hw[1]), dtype=np.uint8)
    spacing_hw: Tuple[float, float] = (0.0, 0.0)

    for t in range(T):
        norm = normalize_image(seq_raw[t])
        im_r, sp_r = resize_2d_with_spacing(norm, raw_sp, target_hw=target_hw, isotropic=True, is_label=False)
        gt_r, _ = resize_2d_with_spacing(gt_raw[t], raw_sp, target_hw=target_hw, isotropic=True, is_label=True)
        spacing_hw = sp_r
        imgs_f32[t] = im_r
        imgs_u8[t] = np.clip(np.rint(im_r * 255.0), 0, 255).astype(np.uint8)
        segs_u8[t] = np.clip(gt_r, 0, 2).astype(np.uint8)

    # 1) Save shared full-cycle sequence cache (compact uint8)
    seq_dir = out_root / "sequences"
    seq_dir.mkdir(parents=True, exist_ok=True)
    seq_npz_path = (seq_dir / f"{pid}_{view}_seq.npz").resolve()
    if overwrite or not seq_npz_path.exists():
        np.savez_compressed(
            str(seq_npz_path),
            images=imgs_u8,
            segs=segs_u8,
            spacing=np.array(spacing_hw, dtype=np.float32),
            ed_idx=np.int32(ed_idx),
            es_idx=np.int32(es_idx),
            mid_idx=np.int32(mid_idx),
            num_frames=np.int32(T),
            ef=np.float32(ef_val),
            patient_id=np.array(pid),
            view=np.array(view),
            image_quality=np.array(quality),
            sex=np.array(sex),
            age=np.array(age),
        )

    # 2) Save deduplicated pair pool (float16 [0,1] + uint8 seg -> seamless with tm2d/data.py!)
    canonical_specs, extra_specs = build_patient_pair_specs(T, ed_idx, es_idx, list(augment_train_strides))
    p_pool_dir = out_root / "pair_pool" / pid
    p_pool_dir.mkdir(parents=True, exist_ok=True)

    def _export_specs(specs) -> List[Dict[str, object]]:
        recs: List[Dict[str, object]] = []
        for src_idx, tgt_idx, pair_type, src_lbl, tgt_lbl in specs:
            pair_name = f"{pid}_{view}_{pair_type}_{src_idx:03d}_to_{tgt_idx:03d}"
            npz_path = (p_pool_dir / f"{pair_name}.npz").resolve()
            meta = {
                "patient_id": pid,
                "pair_name": pair_name,
                "pair_type": pair_type,
                "pair_mode": "phases",
                "view": view,
                "src": src_lbl,
                "tgt": tgt_lbl,
                "src_idx": int(src_idx),
                "tgt_idx": int(tgt_idx),
                "image_quality": quality,
                "ef": ef_val,
            }
            if overwrite or not npz_path.exists():
                save_dict = {
                    "moving": imgs_f32[src_idx].astype(np.float16),
                    "fixed": imgs_f32[tgt_idx].astype(np.float16),
                    "moving_seg": segs_u8[src_idx],
                    "fixed_seg": segs_u8[tgt_idx],
                    "spacing": np.array(spacing_hw, dtype=np.float32),
                }
                for k, v in meta.items():
                    save_dict[k] = np.array(v)
                np.savez_compressed(str(npz_path), **save_dict)

            rec = dict(meta)
            rec["npz_path"] = str(npz_path)
            rec["spacing"] = [float(spacing_hw[0]), float(spacing_hw[1])]
            recs.append(rec)
        return recs

    canonical_recs = _export_specs(canonical_specs)
    extra_recs = _export_specs(extra_specs)
    triplets = build_patient_triplets(
        patient_id=pid,
        view=view,
        seq_npz_path=str(seq_npz_path),
        T=T,
        ed_idx=ed_idx,
        es_idx=es_idx,
        spacing_hw=spacing_hw,
        image_quality=quality,
        ef=ef_val,
    )

    cycle_rec = {
        "patient_id": pid,
        "view": view,
        "seq_npz_path": str(seq_npz_path),
        "num_frames": int(T),
        "ed_idx": int(ed_idx),
        "es_idx": int(es_idx),
        "mid_idx": int(mid_idx),
        "end_ed_idx": int(T - 1),
        "spacing": [float(spacing_hw[0]), float(spacing_hw[1])],
        "image_quality": quality,
        "ef_gt_cfg": float(ef_val),
    }

    return {
        "patient_id": pid,
        "image_quality": quality,
        "ef": ef_val,
        "num_frames": T,
        "spacing": list(spacing_hw),
        "canonical_pairs": canonical_recs,
        "extra_train_pairs": extra_recs,
        "triplets": triplets,
        "cycle": cycle_rec,
    }


def write_jsonl(path: Path, records: List[Dict[str, object]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# =========================================================
# Programmatic Integrity & Zero-Leakage Verification
# =========================================================
def verify_5fold_integrity(
    out_root: Path,
    summary: Dict[str, object],
    canonical_phases_root: Path,
) -> Dict[str, object]:
    """Strict audit verifying zero leakage, triplet monotonicity, tm2d/data.py loading, and disk budget."""
    repo_2d = Path(__file__).resolve().parents[1]
    if str(repo_2d) not in sys.path:
        sys.path.insert(0, str(repo_2d))
    from tm2d.data import CAMUSInferDataset

    all_patients = set(summary["all_patients"])
    assert len(all_patients) == 98, f"Expected 98 patients, got {len(all_patients)}"

    # 1) Verify 5-fold patient disjointness & full 98-patient coverage
    union_test = set()
    sum_test_counts = 0
    for k in range(5):
        finfo = summary["folds"][f"fold_{k}"]
        tr = set(finfo["Train"]["patients"])
        va = set(finfo["Val"]["patients"])
        te = set(finfo["Test"]["patients"])
        assert len(tr & va) == 0, f"fold_{k} Train/Val overlap!"
        assert len(tr & te) == 0, f"fold_{k} Train/Test overlap!"
        assert len(va & te) == 0, f"fold_{k} Val/Test overlap!"
        assert (tr | va | te) == all_patients, f"fold_{k} does not partition all 98 patients!"

        # Check ImageQuality stratification (all 3 classes in both Val and Test!)
        for sp_name in ("Val", "Test"):
            qc = finfo[sp_name]["quality_counts"]
            for q in ("Good", "Medium", "Poor"):
                assert qc.get(q, 0) >= 1, f"fold_{k} {sp_name} missing quality={q}: {qc}"

        assert len(union_test & te) == 0, f"fold_{k} Test overlaps earlier fold Test!"
        union_test |= te
        sum_test_counts += len(te)

        # Verify JSONL pair manifests strictly contain only split patients
        for sp_name, pset in [("Train", tr), ("Val", va), ("Test", te)]:
            mpath = Path(finfo[sp_name]["manifest"])
            with open(mpath, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            seen_pids = {r["patient_id"] for r in rows}
            assert seen_pids == pset, f"fold_{k} {sp_name} pair manifest pid mismatch!"

        # Verify triplet manifest strictly belongs to Train patients and is monotonic
        tpath = Path(finfo["Train"]["triplet_manifest"])
        with open(tpath, "r", encoding="utf-8") as f:
            trows = [json.loads(line) for line in f if line.strip()]
        assert len(trows) > 0
        for tr_rec in trows:
            assert tr_rec["patient_id"] in tr, f"fold_{k} triplet leaked non-train patient {tr_rec['patient_id']}!"
            a, b, c = tr_rec["idx_a"], tr_rec["idx_b"], tr_rec["idx_c"]
            if tr_rec["direction"] == "forward":
                assert 0 <= a < b < c, f"Non-monotonic forward triplet: {tr_rec}"
            else:
                assert a > b > c >= 0, f"Non-monotonic reverse triplet: {tr_rec}"
            assert Path(tr_rec["seq_npz_path"]).exists(), f"Missing seq_npz: {tr_rec['seq_npz_path']}"

    assert union_test == all_patients and sum_test_counts == 98, "5-fold Test union != 98 patients!"

    # 2) Verify canonical companion manifests strictly match TED_2D_phases
    canon_info = summary["canonical"]
    c_tr = set(canon_info["Train"]["patients"])
    c_va = set(canon_info["Val"]["patients"])
    c_te = set(canon_info["Test"]["patients"])
    assert len(c_tr & c_va) == 0 and len(c_tr & c_te) == 0 and len(c_va & c_te) == 0
    with open(canon_info["Train"]["triplet_manifest"], "r", encoding="utf-8") as f:
        c_trows = [json.loads(line) for line in f if line.strip()]
    assert {r["patient_id"] for r in c_trows} == c_tr, "Canonical triplets patient set mismatch!"

    # 3) Verify tm2d/data.py CAMUSInferDataset compatibility & numerical fidelity vs TED_2D_phases
    ds_f0 = CAMUSInferDataset(summary["folds"]["fold_0"]["Test"]["manifest"], return_meta=True)
    x, y, xs, ys, meta = ds_f0[0]
    assert x.shape == (1, 256, 256) and y.shape == (1, 256, 256)
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
    assert set(xs.unique().tolist()).issubset({0, 1, 2})
    assert set(ys.unique().tolist()).issubset({0, 1, 2})
    assert meta["has_spacing"] is True

    # Cross-check pixel & spacing fidelity against existing TED_2D_phases Test pair
    ref_test_manifest = canonical_phases_root / "test_pairs.jsonl"
    max_img_diff = float("nan")
    max_sp_diff = float("nan")
    if ref_test_manifest.exists():
        with open(ref_test_manifest, "r", encoding="utf-8") as f:
            ref_item = json.loads(f.readline())
        ref_npz = np.load(ref_item["npz_path"])
        pool_npz_path = out_root / "pair_pool" / ref_item["patient_id"] / f"{ref_item['pair_name']}.npz"
        pool_npz = np.load(str(pool_npz_path))
        max_img_diff = float(np.abs(ref_npz["moving"].astype(np.float32) - pool_npz["moving"].astype(np.float32)).max())
        max_sp_diff = float(np.abs(ref_npz["spacing"].astype(np.float32) - pool_npz["spacing"].astype(np.float32)).max())
        assert max_img_diff < 5e-4, f"float16 image precision drift too high: {max_img_diff}"
        assert max_sp_diff < 1e-6, f"spacing mismatch vs TED_2D_phases: {max_sp_diff}"
        assert np.array_equal(ref_npz["moving_seg"].astype(np.uint8), pool_npz["moving_seg"].astype(np.uint8))

    # 4) Verify disk footprint < 1.5 GB
    total_bytes = sum(p.stat().st_size for p in out_root.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024.0 * 1024.0)
    assert total_mb < 1500.0, f"TED_2D_5fold exceeded 1.5 GB budget: {total_mb:.1f} MB"

    return {
        "zero_leakage_verified": True,
        "all_98_patients_covered": True,
        "all_folds_stratified_good_med_poor": True,
        "triplets_monotonic_verified": True,
        "tm2d_dataset_compatible": True,
        "max_img_diff_vs_canonical": max_img_diff,
        "max_spacing_diff_vs_canonical": max_sp_diff,
        "total_disk_mb": round(total_mb, 2),
    }


# =========================================================
# Optional Open-Access CAMUS Zero-Shot Extractor (CC BY-NC-SA 4.0)
# =========================================================
def prepare_camus_zeroshot(
    out_root: Path,
    views: List[str] = ("2CH", "4CH"),
    patient_start: int = 451,
    patient_end: int = 500,
    target_hw: Tuple[int, int] = (256, 256),
):
    r"""
    Optional unauthenticated open-access downloader for official CAMUS test split
    from HuggingFace (`zeahub/camus`, CC BY-NC-SA 4.0, no login/CAPTCHA).
    Streams one patient HDF5 at a time into F:\tmp, extracts compact 256x256 ED<->ES pairs,
    and deletes the raw HDF5 immediately so disk stays < 25 MB.
    """
    import urllib.request
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "h5py is required only when --prepare_camus_zeroshot is passed. "
            "Install into conda env with PIP_CACHE_DIR=F:\\pip_cache."
        ) from exc

    tmp_dir = Path(os.environ.get("TEMP", r"F:\tmp")) / "camus_stream"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    camus_dir = out_root / "camus_zeroshot"
    camus_dir.mkdir(parents=True, exist_ok=True)

    for view in views:
        records: List[Dict[str, object]] = []
        vdir = camus_dir / view
        vdir.mkdir(parents=True, exist_ok=True)
        for pid_num in range(patient_start, patient_end + 1):
            pid = f"patient{pid_num:04d}"
            url = f"https://huggingface.co/datasets/zeahub/camus/resolve/main/test/{pid}/{pid}_{view}_half_sequence.hdf5"
            local_h5 = tmp_dir / f"{pid}_{view}.hdf5"
            try:
                urllib.request.urlretrieve(url, str(local_h5))
                with h5py.File(str(local_h5), "r") as hf:
                    imgs = hf["data/image/values"][:]  # [T, H, W]
                    coords = hf["data/image/coordinates"][:]  # [H, W, 3] meters
                    segs_bool = hf["data/segmentation/values"][:]  # [T, H, W, 4]
                    ann_lbl = [
                        x.decode("utf-8") if isinstance(x, bytes) else str(x)
                        for x in hf["metadata/annotations/label"][:]
                    ]
                    qual_arr = hf["metadata/annotations/image_quality"][:]
                    qual = qual_arr[0].decode("utf-8") if isinstance(qual_arr[0], bytes) else str(qual_arr[0])

                # Physical spacing in mm from Cartesian coordinates [H, W, 3] (x, 0, z)
                dz_mm = float(np.median(np.abs(np.diff(coords[:, 0, 2])))) * 1000.0
                dx_mm = float(np.median(np.abs(np.diff(coords[0, :, 0])))) * 1000.0
                if dz_mm <= 0 or dx_mm <= 0:
                    dz_mm, dx_mm = 0.308, 0.308

                ed_i = ann_lbl.index("ED") if "ED" in ann_lbl else 0
                es_i = ann_lbl.index("ES") if "ES" in ann_lbl else (len(ann_lbl) - 1)

                def _seg3(frame_bool: np.ndarray) -> np.ndarray:
                    # labels: ["unannotated", "LV_endo", "LV_myo", "LA"] -> map to TED {0: BG, 1: LV, 2: Myo}
                    s = np.zeros(frame_bool.shape[:2], dtype=np.uint8)
                    s[frame_bool[..., 1] > 0] = 1
                    s[frame_bool[..., 2] > 0] = 2
                    return s

                im_ed, sp_hw = resize_2d_with_spacing(normalize_image(imgs[ed_i]), (dz_mm, dx_mm), target_hw, True, False)
                im_es, _ = resize_2d_with_spacing(normalize_image(imgs[es_i]), (dz_mm, dx_mm), target_hw, True, False)
                sg_ed, _ = resize_2d_with_spacing(_seg3(segs_bool[ed_i]), (dz_mm, dx_mm), target_hw, True, True)
                sg_es, _ = resize_2d_with_spacing(_seg3(segs_bool[es_i]), (dz_mm, dx_mm), target_hw, True, True)

                for pair_type, m_im, f_im, m_sg, f_sg, s_i, t_i, sl, tl in [
                    ("ed_to_es", im_ed, im_es, sg_ed, sg_es, ed_i, es_i, "ED", "ES"),
                    ("es_to_ed", im_es, im_ed, sg_es, sg_ed, es_i, ed_i, "ES", "ED"),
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
                        "ef": float("nan"),
                    }
                    np.savez_compressed(
                        str(out_npz),
                        moving=m_im.astype(np.float16),
                        fixed=f_im.astype(np.float16),
                        moving_seg=m_sg.astype(np.uint8),
                        fixed_seg=f_sg.astype(np.uint8),
                        spacing=np.array(sp_hw, dtype=np.float32),
                        **{k: np.array(v) for k, v in meta.items()},
                    )
                    rec = dict(meta)
                    rec["npz_path"] = str(out_npz)
                    rec["spacing"] = [float(sp_hw[0]), float(sp_hw[1])]
                    records.append(rec)
            finally:
                if local_h5.exists():
                    local_h5.unlink()

        write_jsonl(camus_dir / f"camus_{view.lower()}_test_pairs.jsonl", records)
        print(f"[CAMUS {view}] Exported {len(records)} pairs to {camus_dir}")


# =========================================================
# Main Pipeline
# =========================================================
def build_argparser():
    p = argparse.ArgumentParser("Prepare Stratified 5-Fold CV, Triplets & Full-Cycle Cache for TED 4CH")
    p.add_argument("--ted_root", type=str, default=r"F:\Project\TransMorph\data\TED\database")
    p.add_argument("--canonical_root", type=str, default=r"F:\Project\TransMorph\data\TED\TED_2D_phases")
    p.add_argument("--out_root", type=str, default=r"F:\Project\TransMorph\data\TED\TED_2D_5fold")
    p.add_argument("--view", type=str, default="4CH")
    p.add_argument("--target_size", type=int, nargs=2, default=[256, 256])
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--val_patients_per_fold", type=int, default=12)
    p.add_argument("--augment_train_strides", type=int, nargs="*", default=[4, 8, 12])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--prepare_camus_zeroshot", action="store_true")
    return p


def main():
    t0 = time.time()
    args = build_argparser().parse_args()
    ted_root = Path(args.ted_root)
    canonical_root = Path(args.canonical_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Safety guard: NEVER write into TED_2D_phases
    if out_root.resolve() == canonical_root.resolve():
        raise ValueError("Refusing to overwrite canonical TED_2D_phases directory!")

    patient_dirs = sorted(Path(p) for p in glob.glob(str(ted_root / "patient*")) if Path(p).is_dir())
    if len(patient_dirs) != 98:
        print(f"[Warn] Expected 98 patient dirs under {ted_root}, found {len(patient_dirs)}")

    print(f"Processing {len(patient_dirs)} TED patients into shared compact cache under {out_root} ...")
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        results = list(
            ex.map(
                lambda pd: process_one_patient_shared(
                    patient_dir=pd,
                    out_root=out_root,
                    view=args.view,
                    target_hw=tuple(args.target_size),
                    augment_train_strides=args.augment_train_strides,
                    overwrite=args.overwrite,
                ),
                patient_dirs,
            )
        )

    by_pid: Dict[str, Dict[str, object]] = {r["patient_id"]: r for r in results}
    all_pids = sorted(by_pid.keys())
    all_qualities = [str(by_pid[p]["image_quality"]) for p in all_pids]
    print(f"Extracted {len(all_pids)} sequences & deduplicated pair pool in {time.time() - t0:.1f}s")
    print(f"Overall ImageQuality distribution: {dict(Counter(all_qualities))}")

    # 1) Stratified 5-fold patient-level CV (stratified by ImageQuality)
    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    folds_summary: Dict[str, object] = {}
    pid_to_fold: Dict[str, int] = {}

    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(all_pids, all_qualities)):
        test_pids = sorted([all_pids[i] for i in test_idx])
        tv_pids = [all_pids[i] for i in trainval_idx]
        tv_quals = [all_qualities[i] for i in trainval_idx]

        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=args.val_patients_per_fold,
            random_state=args.seed + fold_idx,
        )
        tr_sub, va_sub = next(sss.split(tv_pids, tv_quals))
        train_pids = sorted([tv_pids[i] for i in tr_sub])
        val_pids = sorted([tv_pids[i] for i in va_sub])

        for p in test_pids:
            pid_to_fold[p] = fold_idx

        fold_dir = out_root / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_pairs = [rec for p in train_pids for rec in (by_pid[p]["canonical_pairs"] + by_pid[p]["extra_train_pairs"])]
        val_pairs = [rec for p in val_pids for rec in by_pid[p]["canonical_pairs"]]
        test_pairs = [rec for p in test_pids for rec in by_pid[p]["canonical_pairs"]]
        train_triplets = [rec for p in train_pids for rec in by_pid[p]["triplets"]]
        val_cycles = [{**by_pid[p]["cycle"], "fold": fold_idx} for p in val_pids]
        test_cycles = [{**by_pid[p]["cycle"], "fold": fold_idx} for p in test_pids]

        p_tr_m = fold_dir / "train_pairs.jsonl"
        p_va_m = fold_dir / "val_pairs.jsonl"
        p_te_m = fold_dir / "test_pairs.jsonl"
        p_trip_m = fold_dir / "train_triplets.jsonl"
        p_vc_m = fold_dir / "val_cycles.jsonl"
        p_tc_m = fold_dir / "test_cycles.jsonl"

        write_jsonl(p_tr_m, train_pairs)
        write_jsonl(p_va_m, val_pairs)
        write_jsonl(p_te_m, test_pairs)
        write_jsonl(p_trip_m, train_triplets)
        write_jsonl(p_vc_m, val_cycles)
        write_jsonl(p_tc_m, test_cycles)

        def _split_info(pids, pairs, manifest, extra=None):
            d = {
                "num_patients": len(pids),
                "patients": pids,
                "quality_counts": dict(Counter(by_pid[p]["image_quality"] for p in pids)),
                "num_pairs": len(pairs),
                "pair_type_counts": dict(Counter(r["pair_type"] for r in pairs)),
                "manifest": str(manifest.resolve()),
            }
            if extra:
                d.update(extra)
            return d

        folds_summary[f"fold_{fold_idx}"] = {
            "Train": _split_info(train_pids, train_pairs, p_tr_m, {
                "num_triplets": len(train_triplets),
                "triplet_type_counts": dict(Counter(r["triplet_type"] for r in train_triplets)),
                "triplet_manifest": str(p_trip_m.resolve()),
            }),
            "Val": _split_info(val_pids, val_pairs, p_va_m, {
                "cycle_manifest": str(p_vc_m.resolve()),
            }),
            "Test": _split_info(test_pids, test_pairs, p_te_m, {
                "cycle_manifest": str(p_tc_m.resolve()),
            }),
        }
        print(
            f"[fold_{fold_idx}] Train={len(train_pids)}p ({len(train_pairs)} pairs, {len(train_triplets)} triplets) | "
            f"Val={len(val_pids)}p {dict(Counter(by_pid[p]['image_quality'] for p in val_pids))} | "
            f"Test={len(test_pids)}p {dict(Counter(by_pid[p]['image_quality'] for p in test_pids))}"
        )

    # 2) Canonical companion manifests (exact mirror of TED_2D_phases/dataset_summary.json)
    canon_summary_path = canonical_root / "dataset_summary.json"
    with open(canon_summary_path, "r", encoding="utf-8") as f:
        canon_ds = json.load(f)

    c_train = sorted(canon_ds["splits"]["Train"]["patients"])
    c_val = sorted(canon_ds["splits"]["Val"]["patients"])
    c_test = sorted(canon_ds["splits"]["Test"]["patients"])
    pid_to_canon = {p: "Train" for p in c_train}
    pid_to_canon.update({p: "Val" for p in c_val})
    pid_to_canon.update({p: "Test" for p in c_test})

    canon_dir = out_root / "canonical"
    canon_dir.mkdir(parents=True, exist_ok=True)
    c_train_triplets = [rec for p in c_train for rec in by_pid[p]["triplets"]]
    c_val_cycles = [{**by_pid[p]["cycle"], "canonical_split": "Val", "fold": pid_to_fold[p]} for p in c_val]
    c_test_cycles = [{**by_pid[p]["cycle"], "canonical_split": "Test", "fold": pid_to_fold[p]} for p in c_test]

    c_trip_m = canon_dir / "train_triplets.jsonl"
    c_vc_m = canon_dir / "val_cycles.jsonl"
    c_tc_m = canon_dir / "test_cycles.jsonl"
    write_jsonl(c_trip_m, c_train_triplets)
    write_jsonl(c_vc_m, c_val_cycles)
    write_jsonl(c_tc_m, c_test_cycles)

    # 3) All 98 cycles manifest
    all_cycles = [
        {**by_pid[p]["cycle"], "fold": pid_to_fold[p], "canonical_split": pid_to_canon.get(p, "unknown")}
        for p in all_pids
    ]
    all_cycles_m = out_root / "all_cycles.jsonl"
    write_jsonl(all_cycles_m, all_cycles)

    summary = {
        "ted_root": str(ted_root.resolve()),
        "out_root": str(out_root.resolve()),
        "canonical_phases_root": str(canonical_root.resolve()),
        "view": args.view,
        "target_size": list(args.target_size),
        "isotropic_pre_resample": True,
        "exact_per_axis_spacing_tracked": True,
        "seed": args.seed,
        "n_splits": args.n_splits,
        "num_patients": len(all_pids),
        "all_patients": all_pids,
        "quality_counts": dict(Counter(all_qualities)),
        "all_cycles_manifest": str(all_cycles_m.resolve()),
        "canonical": {
            "Train": {
                "num_patients": len(c_train),
                "patients": c_train,
                "num_triplets": len(c_train_triplets),
                "triplet_type_counts": dict(Counter(r["triplet_type"] for r in c_train_triplets)),
                "triplet_manifest": str(c_trip_m.resolve()),
            },
            "Val": {
                "num_patients": len(c_val),
                "patients": c_val,
                "cycle_manifest": str(c_vc_m.resolve()),
            },
            "Test": {
                "num_patients": len(c_test),
                "patients": c_test,
                "cycle_manifest": str(c_tc_m.resolve()),
            },
        },
        "folds": folds_summary,
    }

    # 4) Programmatic integrity & leakage verification
    audit = verify_5fold_integrity(out_root, summary, canonical_root)
    summary["integrity_audit"] = audit

    with open(out_root / "5fold_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n================ 5-FOLD INTEGRITY AUDIT ================")
    print(json.dumps(audit, indent=2))
    print(f"Canonical train triplets: {len(c_train_triplets)} (strictly from 68 canonical Train patients)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")

    if args.prepare_camus_zeroshot:
        prepare_camus_zeroshot(out_root=out_root, target_hw=tuple(args.target_size))


if __name__ == "__main__":
    main()
