import os
import glob
import random
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image


# =========================
# 配置部分（你主要改这里）
# =========================
TED_ROOT = "/root/autodl-tmp/TransMorph/data/TED/database"   # 原始 TED 数据根目录
OUT_ROOT = "/root/autodl-tmp/TransMorph/data/TED_2D"         # 输出目录
VIEW = "4CH"                                                 # 当前按 4CH 处理
TARGET_SIZE = (256, 256)                                     # 统一尺寸，None 表示不 resize
SEED = 42

# 按病人划分，防止数据泄漏
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# 是否保存标签（建议保存，训练可不用，测试评估要用）
SAVE_GT = True


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def normalize_image(img):
    """
    把单帧图像归一化到 [0,1]
    """
    img = img.astype(np.float32)
    min_val = img.min()
    max_val = img.max()
    if max_val - min_val < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    img = (img - min_val) / (max_val - min_val)
    return img.astype(np.float32)


def resize_image(img, target_size, is_label=False):
    """
    img: 2D numpy array
    target_size: (W, H) or (H, W) 均可，这里按 PIL 的 (W, H) 传
    """
    if target_size is None:
        return img

    pil_img = Image.fromarray(img)
    if is_label:
        pil_img = pil_img.resize(target_size, resample=Image.NEAREST)
        out = np.array(pil_img)
    else:
        # 图像先转 uint8 再 resize，最后再归一化回 float32
        pil_img = Image.fromarray((img * 255).astype(np.uint8))
        pil_img = pil_img.resize(target_size, resample=Image.BILINEAR)
        out = np.array(pil_img).astype(np.float32) / 255.0
    return out


def load_mhd_array(mhd_path):
    """
    读取 .mhd，SimpleITK 会自动找到对应的 .raw
    返回 shape 通常为 [T, H, W] 或 [H, W]
    """
    img = sitk.ReadImage(str(mhd_path))
    arr = sitk.GetArrayFromImage(img)
    return arr


def save_npz(out_path, moving, fixed, moving_gt=None, fixed_gt=None, meta=None):
    save_dict = {
        "moving": moving.astype(np.float32),
        "fixed": fixed.astype(np.float32),
    }

    if moving_gt is not None:
        save_dict["moving_gt"] = moving_gt.astype(np.int16)
    if fixed_gt is not None:
        save_dict["fixed_gt"] = fixed_gt.astype(np.int16)

    if meta is not None:
        # 元信息可选保存
        for k, v in meta.items():
            save_dict[k] = np.array(v)

    np.savez_compressed(out_path, **save_dict)


def split_patients(patient_dirs):
    """
    按病人划分 Train / Val / Test
    """
    patient_dirs = sorted(patient_dirs)
    random.shuffle(patient_dirs)

    n = len(patient_dirs)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_patients = patient_dirs[:n_train]
    val_patients = patient_dirs[n_train:n_train + n_val]
    test_patients = patient_dirs[n_train + n_val:]

    return train_patients, val_patients, test_patients


def ensure_dirs():
    for split in ["Train", "Val", "Test"]:
        os.makedirs(os.path.join(OUT_ROOT, split), exist_ok=True)


def process_one_patient(patient_dir, split_name):
    """
    从一个病人的 sequence 生成相邻帧样本对
    """
    patient_dir = Path(patient_dir)
    patient_id = patient_dir.name

    seq_mhd = patient_dir / f"{patient_id}_{VIEW}_sequence.mhd"
    gt_mhd = patient_dir / f"{patient_id}_{VIEW}_sequence_gt.mhd"

    if not seq_mhd.exists():
        print(f"[跳过] 找不到图像文件: {seq_mhd}")
        return 0

    seq = load_mhd_array(seq_mhd)  # [T,H,W] or [H,W]

    if seq.ndim == 2:
        # 如果极端情况下只有单帧，则无法构造配准对
        print(f"[跳过] {patient_id} 只有单帧，无法构造 moving/fixed")
        return 0

    gt = None
    if SAVE_GT and gt_mhd.exists():
        gt = load_mhd_array(gt_mhd)

    saved = 0
    T = seq.shape[0]

    # 用相邻帧构建配准对：t -> t+1
    for t in range(T - 8):
        moving = seq[t]
        fixed = seq[t + 8]

        moving = normalize_image(moving)
        fixed = normalize_image(fixed)

        if TARGET_SIZE is not None:
            # PIL resize 传 (W,H)
            target_wh = (TARGET_SIZE[1], TARGET_SIZE[0])
            moving = resize_image(moving, target_wh, is_label=False)
            fixed = resize_image(fixed, target_wh, is_label=False)

        moving_gt = None
        fixed_gt = None
        if gt is not None and gt.ndim >= 3:
            moving_gt = gt[t]
            fixed_gt = gt[t + 1]
            if TARGET_SIZE is not None:
                target_wh = (TARGET_SIZE[1], TARGET_SIZE[0])
                moving_gt = resize_image(moving_gt, target_wh, is_label=True)
                fixed_gt = resize_image(fixed_gt, target_wh, is_label=True)

        out_name = f"{patient_id}_{VIEW}_pair_{t:03d}_{t+1:03d}.npz"
        out_path = os.path.join(OUT_ROOT, split_name, out_name)

        meta = {
            "patient_id": patient_id,
            "view": VIEW,
            "moving_index": t,
            "fixed_index": t + 1,
        }

        save_npz(
            out_path=out_path,
            moving=moving,
            fixed=fixed,
            moving_gt=moving_gt,
            fixed_gt=fixed_gt,
            meta=meta
        )
        saved += 1

    print(f"[完成] {patient_id} -> {split_name}, 保存 {saved} 个样本")
    return saved


def main():
    set_seed(SEED)
    ensure_dirs()

    patient_dirs = sorted(glob.glob(os.path.join(TED_ROOT, "patient*")))
    print(f"共找到 {len(patient_dirs)} 个病人目录")

    train_patients, val_patients, test_patients = split_patients(patient_dirs)
    print(f"Train: {len(train_patients)}, Val: {len(val_patients)}, Test: {len(test_patients)}")

    total_saved = 0

    for p in train_patients:
        total_saved += process_one_patient(p, "Train")

    for p in val_patients:
        total_saved += process_one_patient(p, "Val")

    for p in test_patients:
        total_saved += process_one_patient(p, "Test")

    print(f"\n全部完成，共保存 {total_saved} 个 npz 样本")


if __name__ == "__main__":
    main()
