"""Thin CLI entrypoint for 2D TransMorph cardiac ultrasound registration training."""

import os
import json
import time
import argparse

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from tm2d.data import (
    CAMUSInferDataset,
    EchoAugment2D,
    build_balanced_pair_sampler,
    infer_num_classes,
)
from tm2d.engine import TrainStepConfig, evaluate_loader, train_one_epoch
from tm2d.io_utils import (
    TeeLogger,
    append_csv_dict,
    ensure_dir,
    init_csv,
    load_latest_resume,
    save_best_checkpoint,
    save_history_checkpoint,
    set_seed,
    write_json,
)
from tm2d.losses import (
    BendingEnergy2d,
    Grad2d,
    InverseConsistencyLoss2d,
    JacobianDetLoss2d,
    build_similarity_loss,
)
from tm2d.registry import build_registration_system


EPOCH_CSV_FIELDS = [
    "epoch",
    "train_loss", "train_sim_loss", "train_dice_loss", "train_reg_loss",
    "train_ic_loss", "train_jac_loss",
    "train_disp_abs_mean_px", "train_disp_heart_mean_px", "train_disp_bg_mean_px", "train_disp_heart_bg_ratio",
    "val_dice_before", "val_dice_after", "val_delta_dice",
    "val_dice_c1_after", "val_dice_c2_after",
    "val_hd95_mm_before", "val_hd95_mm_after", "val_assd_mm_before", "val_assd_mm_after",
    "val_ssim_before", "val_ssim_after", "val_delta_ssim",
    "val_lncc_before", "val_lncc_after", "val_delta_lncc",
    "val_disp_abs_mean_px", "val_disp_max_px", "val_disp_heart_bg_ratio",
    "val_fold_ratio", "val_fold_ratio_heart", "val_jac_mean", "val_jac_std", "val_log_jac_std",
    "lr", "epoch_sec",
]

PAIR_CSV_FIELDS = [
    "epoch", "pair_type",
    "dice_before", "dice_after", "delta_dice",
    "dice_c1_after", "dice_c2_after",
    "hd95_mm_before", "hd95_mm_after", "assd_mm_before", "assd_mm_after",
    "ssim_before", "ssim_after", "delta_ssim",
    "lncc_before", "lncc_after", "delta_lncc",
    "disp_abs_mean_px", "disp_heart_bg_ratio",
    "fold_ratio", "fold_ratio_heart", "jac_std",
]


def build_argparser():
    p = argparse.ArgumentParser("Train TransMorph 2D on Cardiac Ultrasound (TED / CAMUS)")
    # Data
    p.add_argument("--train_dir", type=str, required=True, help="Training npz folder / glob / jsonl")
    p.add_argument("--val_dir", type=str, required=True, help="Validation npz folder / glob / jsonl")
    p.add_argument("--view", type=str, default="4CH", choices=["2CH", "4CH"])
    p.add_argument("--img_size", type=int, nargs=2, default=[256, 256], help="Input H W")
    p.add_argument("--num_classes", type=int, default=0, help="0 = auto-infer from dataset")
    p.add_argument("--aug", action="store_true", help="Enable spatially-consistent 2D ultrasound augmentation")
    p.add_argument("--cache_ram", action="store_true", help="Preload dataset into compact uint8 RAM cache")
    p.add_argument("--balance_pair_types", action="store_true", help="Balance sampling across pair types")
    # Model
    p.add_argument("--backbone", type=str, default="basic", choices=["basic", "diff"])
    p.add_argument("--model_key", type=str, default="TransMorph-Small")
    p.add_argument("--flow_smooth_sigma", type=float, default=2.5,
                   help="Gaussian low-pass sigma (px) on output flow (0 disables; 2.0-3.0 suppresses ultrasound speckle)")
    # Optimization
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--val_batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr_schedule", type=str, default="cosine", choices=["cosine", "poly"])
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true")
    # Losses
    p.add_argument("--sim_loss", type=str, default="ssim_lncc", choices=["ssim", "lncc", "ssim_lncc", "mse", "ncc"])
    p.add_argument("--lncc_win", type=int, default=9)
    p.add_argument("--reg_type", type=str, default="bending", choices=["grad", "bending"])
    p.add_argument("--grad_penalty", type=str, default="l2", choices=["l1", "l2"])
    p.add_argument("--lambda_img", type=float, default=1.0)
    p.add_argument("--lambda_dice", type=float, default=1.5, help="Set 0.0 for purely unsupervised training")
    p.add_argument("--lambda_reg", type=float, default=1.0)
    p.add_argument("--lambda_ic", type=float, default=0.1)
    p.add_argument("--lambda_jac", type=float, default=10.0)
    p.add_argument("--train_sim_roi", type=str, default="heart_dilate_sector",
                   choices=["none", "sector", "heart", "heart_dilate", "heart_sector", "heart_dilate_sector"])
    p.add_argument("--roi_sim_alpha", type=float, default=0.8)
    p.add_argument("--roi_dilate_kernel", type=int, default=31)
    # Logging & Checkpoints
    p.add_argument("--exp_name", type=str, default="ted_transmorph2d")
    p.add_argument("--save_root", type=str, default="experiments")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save_freq", type=int, default=10)
    p.add_argument("--max_keep_ckpt", type=int, default=4)
    p.add_argument("--val_interval", type=int, default=2)
    p.add_argument("--val_by_pair_type", action="store_true")
    p.add_argument("--pair_type_order", type=str, nargs="*",
                   default=["ed_to_mid", "mid_to_es", "es_to_ed", "ed_to_es"])
    p.add_argument("--save_examples", action="store_true")
    p.add_argument("--tb", action="store_true")
    p.add_argument("--print_freq", type=int, default=50)
    return p


def main():
    args = build_argparser().parse_args()
    save_dir = os.path.join(args.save_root, args.exp_name)
    ckpt_dir = os.path.join(save_dir, "checkpoints")
    vis_dir = os.path.join(save_dir, "vis")
    csv_path = os.path.join(save_dir, "metrics.csv")
    pair_csv_path = os.path.join(save_dir, "metrics_pair_type.csv")
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)

    writer = None
    with TeeLogger(save_dir):
        try:
            set_seed(args.seed, args.deterministic)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Device: {device}")

            t_load = time.time()
            train_set = CAMUSInferDataset(
                args.train_dir, transforms=(EchoAugment2D() if args.aug else None),
                return_meta=False, cache_ram=args.cache_ram,
            )
            val_set = CAMUSInferDataset(args.val_dir, transforms=None, return_meta=True, cache_ram=args.cache_ram)
            if args.cache_ram:
                print(f"Preloaded Train ({len(train_set)}) + Val ({len(val_set)}) into RAM in {time.time() - t_load:.1f}s")

            if args.num_classes <= 0:
                args.num_classes = infer_num_classes(val_set)
                print(f"Auto-inferred num_classes = {args.num_classes}")

            write_json(os.path.join(save_dir, "config.json"), vars(args))
            print(json.dumps(vars(args), indent=2, ensure_ascii=False))

            adapter = build_registration_system(
                backbone=args.backbone,
                model_key=args.model_key,
                img_size=tuple(args.img_size),
                device=device,
                flow_smooth_sigma=args.flow_smooth_sigma,
            )
            n_params = sum(p.numel() for p in adapter.model.parameters())
            print(f"Model={args.backbone}/{args.model_key} (sigma={args.flow_smooth_sigma}) | Params={n_params:,}")

            sampler = None
            if args.balance_pair_types:
                sampler, counts = build_balanced_pair_sampler(train_set)
                print(f"Pair-type balanced sampling: {counts}")

            train_loader = DataLoader(
                train_set, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
                num_workers=args.workers, pin_memory=(device.type == "cuda"),
                drop_last=(len(train_set) >= args.batch_size), persistent_workers=(args.workers > 0),
            )
            val_loader = DataLoader(
                val_set, batch_size=args.val_batch_size, shuffle=False,
                num_workers=args.workers, pin_memory=(device.type == "cuda"),
                drop_last=False, persistent_workers=(args.workers > 0),
            )

            criterion_img = build_similarity_loss(args.sim_loss, device, lncc_win=args.lncc_win)
            criterion_reg = (
                BendingEnergy2d().to(device) if args.reg_type == "bending"
                else Grad2d(penalty=args.grad_penalty).to(device)
            )
            criterion_ic = InverseConsistencyLoss2d().to(device)
            criterion_jac = JacobianDetLoss2d(margin=0.1).to(device)

            optimizer = optim.AdamW(adapter.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            use_fp16_scaler = bool(args.amp and device.type == "cuda" and not torch.cuda.is_bf16_supported())
            scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

            start_epoch, best_ssim, best_dice = (
                load_latest_resume(adapter.model, optimizer, ckpt_dir, device) if args.resume else (0, -1e9, -1e9)
            )

            init_csv(csv_path, EPOCH_CSV_FIELDS)
            init_csv(pair_csv_path, PAIR_CSV_FIELDS)
            if args.tb and SummaryWriter is not None:
                writer = SummaryWriter(log_dir=os.path.join(save_dir, "tb"))

            step_cfg = TrainStepConfig(
                num_classes=args.num_classes,
                lambda_img=args.lambda_img, lambda_dice=args.lambda_dice,
                lambda_reg=args.lambda_reg, lambda_ic=args.lambda_ic, lambda_jac=args.lambda_jac,
                train_sim_roi=args.train_sim_roi, roi_sim_alpha=args.roi_sim_alpha,
                roi_dilate_kernel=args.roi_dilate_kernel, grad_clip=args.grad_clip,
                amp=args.amp, lr_schedule=args.lr_schedule, print_freq=args.print_freq,
            )

            for epoch in range(start_epoch + 1, args.epochs + 1):
                t0 = time.time()
                tr = train_one_epoch(
                    adapter, train_loader, optimizer, scaler,
                    criterion_img, criterion_reg, criterion_ic, criterion_jac,
                    step_cfg, device, epoch, args.epochs, args.lr,
                )
                ep_sec = time.time() - t0
                print(
                    f"\n[Epoch {epoch:04d}/{args.epochs:04d}] ({ep_sec:.1f}s) "
                    f"loss={tr['loss']:.5f} sim={tr['sim_loss']:.5f} dice={tr['dice_loss']:.5f} "
                    f"reg={tr['reg_loss']:.5f} ic={tr['ic_loss']:.5f} jac={tr['jac_loss']:.5f} | "
                    f"|u|={tr['disp_abs_mean_px']:.3f}px H/BG={tr['disp_heart_bg_ratio']:.2f} lr={tr['lr']:.2e}"
                )

                val_overall, val_by_pt = None, {}
                do_val = (epoch % args.val_interval == 0) or (epoch == args.epochs)
                if do_val:
                    ev = evaluate_loader(
                        adapter, val_loader, num_classes=args.num_classes, device=device,
                        save_fig_dir=(os.path.join(vis_dir, f"epoch_{epoch:04d}") if args.save_examples else None),
                        one_fig_per_pair_type=True, epoch=epoch, print_examples=4,
                    )
                    val_overall, val_by_pt = ev["overall"], ev["by_pair_type"]
                    print(
                        f"[Val @ Ep {epoch:04d}] Dice {val_overall['dice_before']:.4f}->{val_overall['dice_after']:.4f} "
                        f"(Δ={val_overall['delta_dice']:+.4f}) [LV={val_overall['dice_c1_after']:.4f}, Myo={val_overall['dice_c2_after']:.4f}] | "
                        f"HD95(mm) {val_overall['hd95_mm_before']:.2f}->{val_overall['hd95_mm_after']:.2f} | "
                        f"SSIM {val_overall['ssim_before']:.4f}->{val_overall['ssim_after']:.4f} | "
                        f"Fold {val_overall['fold_ratio']*100:.3f}% (Heart {val_overall['fold_ratio_heart']*100:.3f}%)"
                    )

                    if args.val_by_pair_type:
                        ordered = [pt for pt in args.pair_type_order if pt in val_by_pt] + [
                            pt for pt in sorted(val_by_pt) if pt not in args.pair_type_order
                        ]
                        for pt in ordered:
                            s = val_by_pt[pt]
                            print(
                                f"  [{pt:10s}] Dice {s['dice_before']:.4f}->{s['dice_after']:.4f} "
                                f"(Δ={s['delta_dice']:+.4f}) | HD95 {s['hd95_mm_before']:.2f}->{s['hd95_mm_after']:.2f}mm | "
                                f"Fold {s['fold_ratio']*100:.3f}%"
                            )

                    ckpt_state = {
                        "epoch": epoch,
                        "state_dict": adapter.model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_ssim_after": best_ssim,
                        "best_dice_after": best_dice,
                        "val_stats": val_overall,
                        "args": vars(args),
                    }
                    if not np.isnan(val_overall["ssim_after"]) and val_overall["ssim_after"] > best_ssim:
                        best_ssim = val_overall["ssim_after"]
                        ckpt_state["best_ssim_after"] = best_ssim
                        save_best_checkpoint(ckpt_state, ckpt_dir, "best_ssim.pth.tar")
                    if not np.isnan(val_overall["dice_after"]) and val_overall["dice_after"] > best_dice:
                        best_dice = val_overall["dice_after"]
                        ckpt_state["best_dice_after"] = best_dice
                        save_best_checkpoint(ckpt_state, ckpt_dir, "best_dice.pth.tar")

                if epoch % args.save_freq == 0 or epoch == args.epochs:
                    save_history_checkpoint(
                        {
                            "epoch": epoch, "state_dict": adapter.model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "best_ssim_after": best_ssim, "best_dice_after": best_dice,
                            "args": vars(args),
                        },
                        ckpt_dir, f"ep{epoch:04d}.pth.tar", max_keep=args.max_keep_ckpt,
                    )

                row = {f"train_{k}": v for k, v in tr.items() if k != "lr"}
                row.update({"epoch": epoch, "lr": tr["lr"], "epoch_sec": ep_sec})
                if val_overall is not None:
                    row.update({f"val_{k}": v for k, v in val_overall.items()})
                append_csv_dict(csv_path, EPOCH_CSV_FIELDS, row)

                if do_val and args.val_by_pair_type:
                    for pt, s in val_by_pt.items():
                        append_csv_dict(pair_csv_path, PAIR_CSV_FIELDS, {**s, "epoch": epoch, "pair_type": pt})

                if writer is not None:
                    for k, v in tr.items():
                        if not np.isnan(v):
                            writer.add_scalar(f"train/{k}", v, epoch)
                    if val_overall is not None:
                        for k, v in val_overall.items():
                            if not np.isnan(v):
                                writer.add_scalar(f"val/{k}", v, epoch)

            print(f"\nFinished! Best Val Dice={best_dice:.4f} | Best Val SSIM={best_ssim:.4f}")
        finally:
            if writer is not None:
                writer.close()


if __name__ == "__main__":
    main()
