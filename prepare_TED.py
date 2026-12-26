import os
import glob
import json
import random
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk
from PIL import Image


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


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
    """Normalize a single 2D frame to [0, 1] float32."""
    img = img.astype(np.float32)
    mn = float(img.min())
    mx = float(img.max())
    if mx - mn < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - mn) / (mx - mn)).astype(np.float32)


def load_mhd_with_spacing(mhd_path: Path) -> Tuple[np.ndarray, Tuple[float, float]]:
    """
    Read .mhd/.raw via SimpleITK.
    Returns:
      arr: [T, H, W] (or [H, W])
      spacing_hw: (dH_mm, dW_mm) physical pixel spacing along (H, W)
    Note: SimpleITK GetSpacing() returns (dW, dH[, dT]) in (x, y[, z]) order.
    """
    img = sitk.ReadImage(str(mhd_path))
    arr = sitk.GetArrayFromImage(img)
    sp = img.GetSpacing()
    spacing_hw = (float(sp[1]), float(sp[0]))
    return arr, spacing_hw


def resize_2d_with_spacing(
    img: np.ndarray,
    spacing_hw: Tuple[float, float],
    target_hw: Optional[Tuple[int, int]],
    isotropic: bool = True,
    is_label: bool = False,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """
    Resize a 2D array [H, W] while tracking exact physical spacing (dH_mm, dW_mm).

    If isotropic=True:
      First resamples the anisotropic image (e.g. TED 2:1 spacing dW=0.308, dH=0.154)
      to isotropic geometry by downsampling the finer axis (matching official TED script_ted.ipynb),
      then resizes to target_hw (if specified) while recording exact post-resize (sy_mm, sx_mm).
    """
    h, w = img.shape
    dh, dw = float(spacing_hw[0]), float(spacing_hw[1])

    cur = img
    cur_h, cur_w = h, w
    cur_dh, cur_dw = dh, dw

    if isotropic and abs(cur_dh - cur_dw) > 1e-6:
        # Match physical aspect ratio without upsampling beyond native resolution
        target_sp = max(cur_dh, cur_dw)
        iso_h = max(1, int(round(cur_h * (cur_dh / target_sp))))
        iso_w = max(1, int(round(cur_w * (cur_dw / target_sp))))
        cur = _pil_resize(cur, (iso_w, iso_h), is_label=is_label)
        cur_dh = cur_dh * (cur_h / float(iso_h))
        cur_dw = cur_dw * (cur_w / float(iso_w))
        cur_h, cur_w = iso_h, iso_w

    if target_hw is not None:
        th, tw = int(target_hw[0]), int(target_hw[1])
        if (cur_h, cur_w) != (th, tw):
            cur = _pil_resize(cur, (tw, th), is_label=is_label)
            cur_dh = cur_dh * (cur_h / float(th))
            cur_dw = cur_dw * (cur_w / float(tw))

    return cur, (float(cur_dh), float(cur_dw))


def _pil_resize(arr: np.ndarray, size_wh: Tuple[int, int], is_label: bool) -> np.ndarray:
    if is_label:
        pil = Image.fromarray(arr.astype(np.int16))
        pil = pil.resize(size_wh, resample=Image.NEAREST)
        return np.array(pil, dtype=np.int16)
    else:
        pil = Image.fromarray(np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8))
        pil = pil.resize(size_wh, resample=Image.BILINEAR)
        return (np.array(pil, dtype=np.float32) / 255.0).astype(np.float32)


def save_pair_npz(
    out_path: str,
    moving: np.ndarray,
    fixed: np.ndarray,
    moving_seg: Optional[np.ndarray],
    fixed_seg: Optional[np.ndarray],
    spacing_hw: Tuple[float, float],
    meta: Dict[str, object],
):
    save_dict = {
        "moving": moving.astype(np.float32),
        "fixed": fixed.astype(np.float32),
        "spacing": np.array(spacing_hw, dtype=np.float32),
    }
    if moving_seg is not None:
        save_dict["moving_seg"] = moving_seg.astype(np.int16)
    if fixed_seg is not None:
        save_dict["fixed_seg"] = fixed_seg.astype(np.int16)

    for k, v in meta.items():
        if v is not None:
            save_dict[k] = np.array(v)

    np.savez_compressed(out_path, **save_dict)


def split_patients(
    patient_dirs: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """Patient-level split to guarantee zero patient leakage across Train / Val / Test."""
    set_seed(seed)
    dirs = sorted(patient_dirs)
    random.shuffle(dirs)
    n = len(dirs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return dirs[:n_train], dirs[n_train : n_train + n_val], dirs[n_train + n_val :]


def build_phase_pairs_for_patient(
    T: int,
    info: Dict[str, str],
    split_name: str,
    augment_train_strides: List[int],
) -> List[Tuple[int, int, str, str, str]]:
    """
    Build clinically meaningful cardiac phase registration pairs for a patient.
    Returns list of (src_idx, tgt_idx, pair_type, src_label, tgt_label).
    NOTE: TED info.cfg uses 1-indexed ED and ES frame numbers.
    """
    pairs: List[Tuple[int, int, str, str, str]] = []
    if "ED" not in info or "ES" not in info:
        return pairs

    i_ed = int(info["ED"]) - 1
    i_es = int(info["ES"]) - 1
    if not (0 <= i_ed < T and 0 <= i_es < T) or i_ed == i_es:
        return pairs

    i_mid = (i_ed + i_es) // 2

    # Canonical 4-phase pairs for Train / Val / Test
    pairs.append((i_ed, i_es, "ed_to_es", "ED", "ES"))
    pairs.append((i_es, i_ed, "es_to_ed", "ES", "ED"))
    if i_mid != i_ed and i_mid != i_es:
        pairs.append((i_ed, i_mid, "ed_to_mid", "ED", "MID"))
        pairs.append((i_mid, i_es, "mid_to_es", "MID", "ES"))

    # Extra multi-stride cardiac cycle pairs for TRAIN ONLY (always aligned src_idx -> tgt_idx!)
    if split_name == "Train" and len(augment_train_strides) > 0:
        seen = {(s, t) for s, t, _, _, _ in pairs}
        for stride in augment_train_strides:
            if stride <= 0 or stride >= T:
                continue
            step = max(2, stride // 2)
            for t in range(0, T - stride, step):
                if (t, t + stride) not in seen:
                    pairs.append((t, t + stride, f"stride_{stride}", f"f{t}", f"f{t + stride}"))
                    seen.add((t, t + stride))

    return pairs


def build_stride_pairs_for_patient(T: int, stride: int) -> List[Tuple[int, int, str, str, str]]:
    """Fixed-stride pairs t -> t + stride with strictly aligned image and GT indices."""
    pairs = []
    for t in range(T - stride):
        pairs.append((t, t + stride, f"stride_{stride}", f"f{t}", f"f{t + stride}"))
    return pairs


def process_one_patient(
    patient_dir: Path,
    split_name: str,
    out_root: Path,
    view: str,
    target_hw: Optional[Tuple[int, int]],
    isotropic: bool,
    mode: str,
    stride: int,
    augment_train_strides: List[int],
    save_gt: bool,
) -> List[Dict[str, object]]:
    patient_id = patient_dir.name
    seq_mhd = patient_dir / f"{patient_id}_{view}_sequence.mhd"
    gt_mhd = patient_dir / f"{patient_id}_{view}_sequence_gt.mhd"
    cfg_path = patient_dir / f"{patient_id}_{view}_info.cfg"

    if not seq_mhd.exists():
        print(f"[Skip] Missing sequence: {seq_mhd}")
        return []

    seq, raw_spacing_hw = load_mhd_with_spacing(seq_mhd)
    if seq.ndim < 3 or seq.shape[0] < 2:
        print(f"[Skip] {patient_id} has fewer than 2 frames")
        return []

    gt = None
    if save_gt and gt_mhd.exists():
        gt, _ = load_mhd_with_spacing(gt_mhd)
        if gt.shape[0] != seq.shape[0]:
            print(f"[Warn] {patient_id}: seq T={seq.shape[0]} != gt T={gt.shape[0]}, clipping to min")

    info = parse_info_cfg(cfg_path)
    T = min(seq.shape[0], gt.shape[0]) if gt is not None else seq.shape[0]

    if mode == "phases":
        pair_specs = build_phase_pairs_for_patient(
            T=T,
            info=info,
            split_name=split_name,
            augment_train_strides=augment_train_strides,
        )
    elif mode == "stride":
        pair_specs = build_stride_pairs_for_patient(T=T, stride=stride)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    if len(pair_specs) == 0:
        print(f"[Skip] {patient_id} produced 0 pairs")
        return []

    # Cache resized frames per patient to avoid redundant PIL resizes
    frame_cache: Dict[int, Tuple[np.ndarray, Tuple[float, float]]] = {}
    gt_cache: Dict[int, np.ndarray] = {}

    def get_frame(idx: int) -> Tuple[np.ndarray, Tuple[float, float]]:
        if idx not in frame_cache:
            norm = normalize_image(seq[idx])
            frame_cache[idx] = resize_2d_with_spacing(
                norm, raw_spacing_hw, target_hw=target_hw, isotropic=isotropic, is_label=False
            )
        return frame_cache[idx]

    def get_gt(idx: int) -> Optional[np.ndarray]:
        if gt is None:
            return None
        if idx not in gt_cache:
            resized_gt, _ = resize_2d_with_spacing(
                gt[idx], raw_spacing_hw, target_hw=target_hw, isotropic=isotropic, is_label=True
            )
            gt_cache[idx] = resized_gt
        return gt_cache[idx]

    records: List[Dict[str, object]] = []
    split_dir = out_root / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    image_quality = info.get("ImageQuality", "unknown")
    ef_val = float(info["EF"]) if "EF" in info else float("nan")

    for src_idx, tgt_idx, pair_type, src_lbl, tgt_lbl in pair_specs:
        moving, spacing_hw = get_frame(src_idx)
        fixed, _ = get_frame(tgt_idx)
        # Strictly aligned GT indices (fixes original t+8 vs t+1 bug!)
        moving_seg = get_gt(src_idx)
        fixed_seg = get_gt(tgt_idx)

        pair_name = f"{patient_id}_{view}_{pair_type}_{src_idx:03d}_to_{tgt_idx:03d}"
        out_path = split_dir / f"{pair_name}.npz"

        meta = {
            "patient_id": patient_id,
            "pair_name": pair_name,
            "pair_type": pair_type,
            "pair_mode": mode,
            "view": view,
            "src": src_lbl,
            "tgt": tgt_lbl,
            "src_idx": int(src_idx),
            "tgt_idx": int(tgt_idx),
            "image_quality": image_quality,
            "ef": ef_val,
        }

        save_pair_npz(
            out_path=str(out_path),
            moving=moving,
            fixed=fixed,
            moving_seg=moving_seg,
            fixed_seg=fixed_seg,
            spacing_hw=spacing_hw,
            meta=meta,
        )

        rec = dict(meta)
        rec["npz_path"] = str(out_path.resolve())
        rec["spacing"] = [float(spacing_hw[0]), float(spacing_hw[1])]
        records.append(rec)

    return records


def build_argparser():
    p = argparse.ArgumentParser("Prepare TED 2D Cardiac Ultrasound Registration Dataset")
    p.add_argument("--ted_root", type=str, default=r"F:\Project\TransMorph\data\TED\database")
    p.add_argument("--out_root", type=str, default=r"F:\Project\TransMorph\data\TED\TED_2D_phases")
    p.add_argument("--view", type=str, default="4CH")
    p.add_argument("--target_size", type=int, nargs=2, default=[256, 256], help="Target H W")
    p.add_argument("--no_isotropic", action="store_true", help="Disable isotropic resampling before resize")
    p.add_argument("--mode", type=str, default="phases", choices=["phases", "stride"])
    p.add_argument("--stride", type=int, default=8, help="Frame stride when --mode stride")
    p.add_argument(
        "--augment_train_strides",
        type=int,
        nargs="*",
        default=[4, 8, 12],
        help="Extra aligned intra-cycle strides for Train split in phases mode (pass empty to disable)",
    )
    p.add_argument("--train_ratio", type=float, default=0.70)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_gt", action="store_true")
    return p


def main():
    args = build_argparser().parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    patient_dirs = sorted(glob.glob(os.path.join(args.ted_root, "patient*")))
    if len(patient_dirs) == 0:
        raise FileNotFoundError(f"No patient* folders found under: {args.ted_root}")

    train_p, val_p, test_p = split_patients(
        patient_dirs,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(f"Found {len(patient_dirs)} patients -> Train={len(train_p)}, Val={len(val_p)}, Test={len(test_p)}")

    target_hw = (args.target_size[0], args.target_size[1]) if args.target_size is not None else None
    isotropic = not args.no_isotropic

    summary = {
        "ted_root": str(Path(args.ted_root).resolve()),
        "out_root": str(out_root.resolve()),
        "mode": args.mode,
        "view": args.view,
        "target_size": list(target_hw) if target_hw else None,
        "isotropic": isotropic,
        "seed": args.seed,
        "splits": {},
    }

    for split_name, p_list in [("Train", train_p), ("Val", val_p), ("Test", test_p)]:
        split_records: List[Dict[str, object]] = []
        for p in p_list:
            recs = process_one_patient(
                patient_dir=Path(p),
                split_name=split_name,
                out_root=out_root,
                view=args.view,
                target_hw=target_hw,
                isotropic=isotropic,
                mode=args.mode,
                stride=args.stride,
                augment_train_strides=args.augment_train_strides,
                save_gt=not args.no_gt,
            )
            split_records.extend(recs)

        manifest_path = out_root / f"{split_name.lower()}_pairs.jsonl"
        with open(manifest_path, "w", encoding="utf-8") as f:
            for rec in split_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        pair_type_counts: Dict[str, int] = {}
        for r in split_records:
            pt = str(r["pair_type"])
            pair_type_counts[pt] = pair_type_counts.get(pt, 0) + 1

        summary["splits"][split_name] = {
            "num_patients": len(p_list),
            "patients": [Path(p).name for p in p_list],
            "num_pairs": len(split_records),
            "pair_type_counts": pair_type_counts,
            "manifest": str(manifest_path.resolve()),
        }
        print(f"[{split_name}] {len(p_list)} patients, {len(split_records)} pairs -> {pair_type_counts}")

    with open(out_root / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Summary saved to: {out_root / 'dataset_summary.json'}")


if __name__ == "__main__":
    main()
