r"""
True Multi-Center External Zero-Shot Benchmark Preparation: CardiacUDC (Site G & Site R).

Downloads the open Apache-2.0 parquet (`MedOtter/CardiacUDC`, China multi-center Philips/GE A4C)
strictly to `F:\tmp\cardiacudc_dl\`, performs strict `group_id` anti-duplication (resolving the
7 twin videos shared between `Site_R_126` and `label_all_frame` by preferring `site_sparse`),
constructs bidirectional ED <-> ES proxy pairs (max-LV-area vs min-LV-area per video with >=5%
contraction and >=100 px LV area), packs compact 256x256 `.npz` pairs (< 120 MB) under
`F:\Project\TransMorph\data\CardiacUDC_ext\`, writes `cardiacudc_pairs.jsonl` and
`cardiacudc_audit.json`, and deletes raw temporary parquet files.

Label convention (verified from MedOtter/CardiacUDC):
  0 = Background, 1 = LV, 2 = LA, 3 = RA, 4 = RV.
  - `moving_seg` / `fixed_seg`: LV-only binary `{0, 1}` for 3-class-compatible loaders.
  - `moving_seg_5c` / `fixed_seg_5c`: Full 4-chamber `{0=BG, 1=LV, 2=LA, 3=RA, 4=RV}`.
"""

import argparse
import io
import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

# Hard Disk Guard onto F:\ on Windows (zero writes to C:\)
if os.name == "nt":
    for _k, _v in [
        ("TEMP", r"F:\tmp"),
        ("TMP", r"F:\tmp"),
        ("PIP_CACHE_DIR", r"F:\pip_cache"),
        ("HF_HOME", r"F:\tmp\hf_cache"),
    ]:
        os.environ[_k] = _v
        Path(_v).mkdir(parents=True, exist_ok=True)

PARQUET_URL = "https://huggingface.co/datasets/MedOtter/CardiacUDC/resolve/main/annotated/train-00000-of-00001.parquet"
DEFAULT_TMP_DIR = Path(r"F:\tmp\cardiacudc_dl")
DEFAULT_OUT_DIR = Path(r"F:\Project\TransMorph\data\CardiacUDC_ext")


def download_parquet(dst: Path, url: str = PARQUET_URL) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 10_000_000:
        print(f"[Cache] Using existing parquet: {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
        return dst
    print(f"[Download] Streaming Apache-2.0 CardiacUDC parquet -> {dst}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp_p = dst.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=240) as resp, open(tmp_p, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp_p, dst)
    print(f"[Download] Complete: {dst.stat().st_size / 1e6:.2f} MB")
    return dst


def _decode_and_resize(img_bytes: bytes, mask_bytes: bytes, img_size: Tuple[int, int] = (256, 256)) -> Tuple[np.ndarray, np.ndarray]:
    """Decode ultrasound frame (bilinear -> float32 [0,1]) and 5-class mask (nearest -> uint8 {0..4})."""
    im = Image.open(io.BytesIO(img_bytes)).convert("L")
    mk = Image.open(io.BytesIO(mask_bytes))
    if mk.mode not in ("L", "I", "P"):
        mk = mk.convert("L")

    H, W = int(img_size[0]), int(img_size[1])
    im_r = im.resize((W, H), resample=Image.BILINEAR)
    mk_r = mk.resize((W, H), resample=Image.NEAREST)

    im_arr = np.asarray(im_r, dtype=np.float32) / 255.0
    im_arr = np.clip(im_arr, 0.0, 1.0)
    mk_arr = np.asarray(mk_r, dtype=np.uint8)
    # Guard label bounds strictly to {0..4}
    mk_arr = np.where(mk_arr <= 4, mk_arr, 0).astype(np.uint8)
    return im_arr, mk_arr


def prepare_cardiacudc(
    parquet_path: Path,
    out_dir: Path,
    img_size: Tuple[int, int] = (256, 256),
    min_lv_px: int = 100,
    min_contraction_ratio: float = 0.05,
    keep_raw: bool = False,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir = out_dir / "pairs"
    if pairs_dir.exists():
        shutil.rmtree(pairs_dir)
    pairs_dir.mkdir(parents=True, exist_ok=True)

    meta_cols = [
        "video_id", "folder", "site", "subject", "view", "split",
        "frame_index", "n_frames", "height", "width", "has_mask",
        "gt_dense", "gt_source", "group_id",
    ]
    df_meta = pq.read_table(parquet_path, columns=meta_cols).to_pandas()
    total_rows = int(len(df_meta))
    total_videos = int(df_meta["video_id"].nunique())
    total_groups = int(df_meta["group_id"].nunique())

    # Step 1: Strict site filtering (Site G & Site R only) & strict group_id anti-duplication
    # Prefer gt_source == "site_sparse" (Site_G_* / Site_R_*) over "label_all_frame_filled" twins!
    dropped_unknown_site: List[str] = []
    dropped_twins: List[Dict[str, str]] = []
    canonical_videos: Dict[str, str] = {}  # group_id -> selected video_id

    for gid, grp in df_meta.groupby("group_id", sort=True):
        # Gather distinct (video_id, site, folder, gt_source)
        vmeta = grp[["video_id", "site", "folder", "gt_source"]].drop_duplicates().to_dict("records")
        valid_site = [v for v in vmeta if str(v["site"]) in ("G", "R")]
        if not valid_site:
            for v in vmeta:
                dropped_unknown_site.append(str(v["video_id"]))
            continue

        # Sort preference: site_sparse first, then deterministic video_id
        valid_site.sort(key=lambda v: (0 if str(v["gt_source"]) == "site_sparse" else 1, str(v["video_id"])))
        chosen = valid_site[0]
        canonical_videos[str(gid)] = str(chosen["video_id"])
        for dup in valid_site[1:]:
            dropped_twins.append({
                "group_id": str(gid),
                "kept_video_id": str(chosen["video_id"]),
                "kept_gt_source": str(chosen["gt_source"]),
                "dropped_video_id": str(dup["video_id"]),
                "dropped_gt_source": str(dup["gt_source"]),
            })

    keep_vid_set = set(canonical_videos.values())
    assert len(keep_vid_set) == len(canonical_videos), "group_id -> video_id map must be 1-to-1!"

    # Step 2: Stream full table once, collecting decoded frames ONLY for canonical videos
    table = pq.read_table(
        parquet_path,
        columns=["video_id", "folder", "site", "group_id", "gt_source", "frame_index", "has_mask", "image", "mask"],
    )
    vid_frames: Dict[str, List[Dict[str, object]]] = {v: [] for v in keep_vid_set}
    for batch in table.to_batches(max_chunksize=256):
        bdict = batch.to_pydict()
        n_b = len(bdict["video_id"])
        for i in range(n_b):
            vid = str(bdict["video_id"][i])
            if vid not in vid_frames or not bdict["has_mask"][i]:
                continue
            im_obj = bdict["image"][i]
            mk_obj = bdict["mask"][i]
            if not im_obj or not mk_obj or im_obj.get("bytes") is None or mk_obj.get("bytes") is None:
                continue
            im_arr, mk_arr = _decode_and_resize(im_obj["bytes"], mk_obj["bytes"], img_size=img_size)
            lv_area_256 = int((mk_arr == 1).sum())
            vid_frames[vid].append({
                "video_id": vid,
                "folder": str(bdict["folder"][i]),
                "site": str(bdict["site"][i]),
                "group_id": str(bdict["group_id"][i]),
                "gt_source": str(bdict["gt_source"][i]),
                "frame_index": int(bdict["frame_index"][i]),
                "img": im_arr,
                "mask_5c": mk_arr,
                "lv_area": lv_area_256,
            })

    # Step 3: Select ED (max LV area) and ES (min LV area) per canonical video
    manifest_rows: List[Dict[str, object]] = []
    dropped_insufficient_frames: List[str] = []
    dropped_low_contraction: List[Dict[str, object]] = []
    site_stats: Dict[str, Dict[str, object]] = {}
    chamber_present_counts = {c: 0 for c in (1, 2, 3, 4)}
    chamber_present_by_site: Dict[str, Dict[int, int]] = {}
    fac_vals_by_site: Dict[str, List[float]] = {}
    seen_groups_exported = set()

    for vid in sorted(vid_frames.keys()):
        frames = [fr for fr in vid_frames[vid] if int(fr["lv_area"]) >= min_lv_px]
        if len(frames) < 2:
            dropped_insufficient_frames.append(vid)
            continue

        # Deterministic tie-breaking by frame_index
        ed_fr = max(frames, key=lambda fr: (int(fr["lv_area"]), -int(fr["frame_index"])))
        es_fr = min(frames, key=lambda fr: (int(fr["lv_area"]), int(fr["frame_index"])))

        ed_idx = int(ed_fr["frame_index"])
        es_idx = int(es_fr["frame_index"])
        a_ed = int(ed_fr["lv_area"])
        a_es = int(es_fr["lv_area"])

        if ed_idx == es_idx or a_ed <= a_es * (1.0 + min_contraction_ratio):
            dropped_low_contraction.append({
                "video_id": vid,
                "site": str(ed_fr["site"]),
                "ed_idx": ed_idx,
                "es_idx": es_idx,
                "lv_area_ed": a_ed,
                "lv_area_es": a_es,
                "contraction_pct": round(100.0 * (a_ed - a_es) / max(a_ed, 1), 2),
            })
            continue

        gid = str(ed_fr["group_id"])
        site = str(ed_fr["site"])
        folder = str(ed_fr["folder"])
        assert gid not in seen_groups_exported, f"Duplicate group_id exported: {gid}"
        seen_groups_exported.add(gid)

        safe_vid = vid.replace("/", "_").replace("\\", "_")
        fac_gt = 100.0 * (a_ed - a_es) / float(a_ed)
        fac_vals_by_site.setdefault(site, []).append(fac_gt)
        chamber_present_by_site.setdefault(site, {1: 0, 2: 0, 3: 0, 4: 0})

        im_ed = ed_fr["img"].astype(np.float16)
        im_es = es_fr["img"].astype(np.float16)
        mk_ed_5c = ed_fr["mask_5c"].astype(np.uint8)
        mk_es_5c = es_fr["mask_5c"].astype(np.uint8)
        mk_ed_lv = (mk_ed_5c == 1).astype(np.uint8)
        mk_es_lv = (mk_es_5c == 1).astype(np.uint8)

        for c in (1, 2, 3, 4):
            if (mk_ed_5c == c).any() and (mk_es_5c == c).any():
                chamber_present_counts[c] += 1
                chamber_present_by_site[site][c] += 1

        # Verify zero NaNs/Infs before saving
        assert np.isfinite(im_ed).all() and np.isfinite(im_es).all(), f"Non-finite pixels in {vid}"

        for ptype, m_im, f_im, m_lv, f_lv, m_5c, f_5c, f_from, f_to in [
            ("ed_to_es", im_ed, im_es, mk_ed_lv, mk_es_lv, mk_ed_5c, mk_es_5c, ed_idx, es_idx),
            ("es_to_ed", im_es, im_ed, mk_es_lv, mk_ed_lv, mk_es_5c, mk_ed_5c, es_idx, ed_idx),
        ]:
            pname = f"{safe_vid}_{ptype}_{f_from:03d}_to_{f_to:03d}"
            npz_path = pairs_dir / f"{pname}.npz"
            np.savez_compressed(
                npz_path,
                moving=m_im,
                fixed=f_im,
                moving_seg=m_lv,
                fixed_seg=f_lv,
                moving_seg_5c=m_5c,
                fixed_seg_5c=f_5c,
                spacing=np.array([np.nan, np.nan], dtype=np.float32),
            )
            manifest_rows.append({
                "pair_name": pname,
                "patient_id": gid,
                "group_id": gid,
                "video_id": vid,
                "site": site,
                "folder": folder,
                "gt_source": str(ed_fr["gt_source"]),
                "view": "A4C",
                "pair_type": ptype,
                "ed_idx": ed_idx,
                "es_idx": es_idx,
                "lv_area_ed_px": a_ed,
                "lv_area_es_px": a_es,
                "lv_fac_gt_pct": round(fac_gt, 4),
                "npz_path": str(npz_path),
            })

        sinfo = site_stats.setdefault(site, {"videos": 0, "pairs": 0, "folders": {}})
        sinfo["videos"] += 1
        sinfo["pairs"] += 2
        sinfo["folders"][folder] = sinfo["folders"].get(folder, 0) + 1

    # Write JSONL manifests (all + per-site convenience manifests)
    manifest_all = out_dir / "cardiacudc_pairs.jsonl"
    with open(manifest_all, "w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r) + "\n")

    for site in sorted(site_stats.keys()):
        sm_path = out_dir / f"cardiacudc_site_{site}_pairs.jsonl"
        with open(sm_path, "w", encoding="utf-8") as f:
            for r in manifest_rows:
                if r["site"] == site:
                    f.write(json.dumps(r) + "\n")

    # Compute packed footprint
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    total_mb = round(total_bytes / (1024 * 1024), 2)

    n_exp_videos = len(seen_groups_exported)
    chamber_names = {1: "LV", 2: "LA", 3: "RA", 4: "RV"}
    audit = {
        "dataset": "MedOtter/CardiacUDC (Apache-2.0)",
        "source_url": PARQUET_URL,
        "provenance": {
            "cohort_origin": "Multi-center Chinese clinical echocardiography (Site G & Site R; Philips/Hitachi hospitals, GraphEcho/CardiacUDA, ICCV 2023; no per-video vendor tags)",
            "ted_camus_origin": "University Hospital of Saint-Etienne, France (curated by CREATIS, GE Vivid E95)",
            "cross_continent_zero_overlap": True,
            "annotation_labels": {"0": "BG", "1": "LV", "2": "LA", "3": "RA", "4": "RV"},
            "unseen_chambers_relative_to_ted": ["LA", "RA", "RV"],
        },
        "raw_parquet_stats": {
            "total_annotated_rows": total_rows,
            "total_video_ids": total_videos,
            "total_unique_group_ids": total_groups,
        },
        "deduplication_and_filtering": {
            "rule": "Strict unique group_id (Site G & Site R only); twin conflicts resolved preferring gt_source=='site_sparse'; ED=max(LV_area), ES=min(LV_area) requiring >=2 frames with LV>=100px and LV_area(ED) > 1.05*LV_area(ES).",
            "dropped_unknown_site_videos": dropped_unknown_site,
            "dropped_twin_videos_count": len(dropped_twins),
            "dropped_twin_videos": dropped_twins,
            "dropped_insufficient_frames_count": len(dropped_insufficient_frames),
            "dropped_insufficient_frames": dropped_insufficient_frames,
            "dropped_low_contraction_count": len(dropped_low_contraction),
            "dropped_low_contraction": dropped_low_contraction,
        },
        "exported_summary": {
            "img_size": list(img_size),
            "num_unique_group_ids": n_exp_videos,
            "num_unique_videos": n_exp_videos,
            "num_pairs": len(manifest_rows),
            "duplicate_group_ids": 0,
            "disk_footprint_mb": total_mb,
            "by_site": {
                s: {
                    **site_stats[s],
                    "lv_fac_mean_pct": round(float(np.mean(fac_vals_by_site[s])), 2),
                    "lv_fac_median_pct": round(float(np.median(fac_vals_by_site[s])), 2),
                    "chamber_pair_prevalence": {
                        chamber_names[c]: {
                            "videos": chamber_present_by_site[s][c],
                            "pct": round(100.0 * chamber_present_by_site[s][c] / max(site_stats[s]["videos"], 1), 1),
                        }
                        for c in (1, 2, 3, 4)
                    },
                }
                for s in sorted(site_stats.keys())
            },
            "overall_chamber_pair_prevalence": {
                chamber_names[c]: {
                    "videos": chamber_present_counts[c],
                    "pct": round(100.0 * chamber_present_counts[c] / max(n_exp_videos, 1), 1),
                }
                for c in (1, 2, 3, 4)
            },
        },
    }
    audit_path = out_dir / "cardiacudc_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Delete raw parquet temp dir unless --keep_raw
    if not keep_raw and parquet_path.exists():
        try:
            parquet_path.unlink()
            if parquet_path.parent == DEFAULT_TMP_DIR:
                shutil.rmtree(DEFAULT_TMP_DIR, ignore_errors=True)
            print(f"[Cleanup] Deleted raw temp parquet & {DEFAULT_TMP_DIR}")
        except Exception as e:
            print(f"[Warn] Could not clean temp parquet: {e}")

    print(f"[Done] Packed CardiacUDC_ext -> {out_dir}")
    print(json.dumps(audit["exported_summary"], indent=2))
    return audit


def main():
    p = argparse.ArgumentParser("Prepare True Multi-Center External CardiacUDC Benchmark (Site G & Site R)")
    p.add_argument("--parquet_path", type=str, default=str(DEFAULT_TMP_DIR / "train-00000-of-00001.parquet"))
    p.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--img_size", type=int, nargs=2, default=[256, 256])
    p.add_argument("--min_lv_px", type=int, default=100)
    p.add_argument("--min_contraction_ratio", type=float, default=0.05)
    p.add_argument("--keep_raw", action="store_true")
    args = p.parse_args()

    pq_path = download_parquet(Path(args.parquet_path))
    prepare_cardiacudc(
        parquet_path=pq_path,
        out_dir=Path(args.out_dir),
        img_size=(int(args.img_size[0]), int(args.img_size[1])),
        min_lv_px=int(args.min_lv_px),
        min_contraction_ratio=float(args.min_contraction_ratio),
        keep_raw=bool(args.keep_raw),
    )


if __name__ == "__main__":
    main()
