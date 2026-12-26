"""Thin CLI entrypoint for unified 2D TransMorph evaluation and inference."""

import os
import argparse

import torch
from torch.utils.data import DataLoader

from tm2d.data import CAMUSInferDataset, infer_num_classes
from tm2d.engine import evaluate_loader, export_eval_report
from tm2d.io_utils import resolve_checkpoint
from tm2d.registry import build_registration_system


def build_argparser():
    p = argparse.ArgumentParser("Unified Evaluation & Inference for TransMorph 2D (TED / CAMUS)")
    p.add_argument("--test_dir", type=str, required=True, help="Test npz folder / glob / jsonl")
    p.add_argument("--exp_dir", type=str, default=None, help="Experiment directory (contains checkpoints/)")
    p.add_argument("--ckpt_name", type=str, default=None, help="Specific checkpoint filename (e.g. best_dice.pth.tar)")
    p.add_argument("--identity", action="store_true", help="Evaluate zero-flow unregistered identity baseline")
    p.add_argument("--backbone", type=str, default=None, choices=["basic", "diff"])
    p.add_argument("--model_key", type=str, default=None)
    p.add_argument("--flow_smooth_sigma", type=float, default=None)
    p.add_argument("--img_size", type=int, nargs=2, default=None, help="Override H W")
    p.add_argument("--num_classes", type=int, default=0, help="0 = auto-infer from ckpt/dataset")
    p.add_argument("--seg_warp", type=str, default="bilinear_onehot", choices=["bilinear_onehot", "nearest"])
    p.add_argument("--no_ice", action="store_true", help="Disable bidirectional Inverse Consistency Error eval")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--save_fig", action="store_true")
    p.add_argument("--max_fig", type=int, default=16)
    p.add_argument("--out_dir", type=str, default="Quantitative_Results_TED")
    return p


def main():
    args = build_argparser().parse_args()
    if not args.identity and args.exp_dir is None:
        raise ValueError("Either --exp_dir or --identity must be specified.")

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    test_set = CAMUSInferDataset(args.test_dir, transforms=None, return_meta=True)
    test_loader = DataLoader(
        test_set, batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"), drop_last=False,
    )

    ckpt_path, ckpt_args, ckpt = None, {}, None
    if not args.identity:
        ckpt_path = resolve_checkpoint(args.exp_dir, args.ckpt_name)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

    backbone = args.backbone or ckpt_args.get("backbone", "basic")
    model_key = args.model_key or ckpt_args.get("model_key", "TransMorph")
    sigma = float(args.flow_smooth_sigma) if args.flow_smooth_sigma is not None else float(ckpt_args.get("flow_smooth_sigma", 0.0))
    img_size = tuple(args.img_size) if args.img_size is not None else tuple(ckpt_args.get("img_size", [256, 256]))
    num_classes = args.num_classes if args.num_classes > 0 else int(ckpt_args.get("num_classes", 0))
    if num_classes <= 0:
        num_classes = infer_num_classes(test_set)

    adapter = None
    if not args.identity:
        adapter = build_registration_system(
            backbone=backbone, model_key=model_key, img_size=img_size, device=device, flow_smooth_sigma=sigma,
        )
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        adapter.model.load_state_dict(state_dict)

    print("=" * 70)
    print(f"Eval Mode  : {'IDENTITY BASELINE' if args.identity else f'{backbone}/{model_key} (sigma={sigma})'}")
    print(f"Checkpoint : {ckpt_path or 'N/A (Identity)'}")
    print(f"Test Dir   : {args.test_dir} ({len(test_set)} pairs)")
    print(f"Device     : {device} | img_size={img_size} | num_classes={num_classes} | seg_warp={args.seg_warp}")
    print("=" * 70)

    eval_res = evaluate_loader(
        adapter=adapter,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        identity=args.identity,
        seg_warp=args.seg_warp,
        eval_ice=(not args.no_ice),
        save_fig_dir=(os.path.join(args.out_dir, "figures") if args.save_fig else None),
        max_figs=args.max_fig,
        one_fig_per_pair_type=False,
        print_examples=0,
    )

    export_eval_report(
        out_dir=args.out_dir,
        eval_res=eval_res,
        meta={
            "mode": "identity" if args.identity else f"{backbone}/{model_key}",
            "flow_smooth_sigma": sigma,
            "checkpoint": ckpt_path,
            "test_dir": args.test_dir,
            "num_cases": len(test_set),
            "num_classes": num_classes,
            "seg_warp": args.seg_warp,
        },
    )

    ov = eval_res["bundles"]["overall"]
    by_pt = eval_res["bundles"]["by_pair_type"]
    print("\n================ OVERALL TEST SUMMARY ================")
    print(f"Dice      : {ov['dice_before'].avg:.4f} +- {ov['dice_before'].std:.4f}  ->  "
          f"{ov['dice_after'].avg:.4f} +- {ov['dice_after'].std:.4f}  (Δ={ov['delta_dice'].avg:+.4f})")
    print(f"  LV (c1) : {ov['dice_c1_before'].avg:.4f} -> {ov['dice_c1_after'].avg:.4f} | "
          f"Myo (c2): {ov['dice_c2_before'].avg:.4f} -> {ov['dice_c2_after'].avg:.4f}")
    print(f"HD95 (mm) : {ov['hd95_mm_before'].avg:.2f} -> {ov['hd95_mm_after'].avg:.2f} "
          f"(Δ={ov['delta_hd95_mm'].avg:+.2f} mm) | "
          f"ASSD (mm): {ov['assd_mm_before'].avg:.2f} -> {ov['assd_mm_after'].avg:.2f}")
    print(f"SSIM      : {ov['ssim_before'].avg:.4f} -> {ov['ssim_after'].avg:.4f} "
          f"| LNCC: {ov['lncc_before'].avg:.4f} -> {ov['lncc_after'].avg:.4f}")
    print(f"Disp (px) : mean={ov['disp_abs_mean_px'].avg:.3f}, max={ov['disp_max_px'].avg:.2f}, "
          f"H/BG={ov['disp_heart_bg_ratio'].avg:.2f}")
    print(f"Topology  : Fold={ov['fold_ratio'].avg*100:.4f}% (Heart={ov['fold_ratio_heart'].avg*100:.4f}%), "
          f"JacMean={ov['jac_mean'].avg:.4f}, logJacStd={ov['log_jac_std'].avg:.4f}")
    print(f"ICE (px)  : all={ov['ice_px'].avg:.3f}, heart={ov['ice_heart_px'].avg:.3f}")
    print("---------------- BY PAIR TYPE ------------------------")
    for pt in sorted(by_pt.keys()):
        b = by_pt[pt]
        print(
            f"  [{pt:10s}] (n={b['dice_after'].count:2d}) "
            f"Dice {b['dice_before'].avg:.4f}->{b['dice_after'].avg:.4f} (Δ={b['delta_dice'].avg:+.4f}) | "
            f"HD95 {b['hd95_mm_before'].avg:.2f}->{b['hd95_mm_after'].avg:.2f}mm | "
            f"SSIM {b['ssim_before'].avg:.4f}->{b['ssim_after'].avg:.4f} | "
            f"Fold {b['fold_ratio'].avg*100:.3f}%"
        )
    print(f"\nSaved outputs to: {args.out_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
