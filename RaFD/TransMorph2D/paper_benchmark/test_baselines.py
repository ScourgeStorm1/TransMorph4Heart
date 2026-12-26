"""Comprehensive unit & contract verification tests for `tm2d/baselines/`.

Verifies:
  1. Exact `(dH, dW)` backward-warping sign convention on synthetic shifted shapes
     (Dice > 0.99 on analytic flow; Dice > 0.90 and exact sign match on ALL classical baselines).
  2. Exact pull-warp displacement composition (`compose_pixel_flow_2d`) on non-trivial affine + shift.
  3. Exact SVF scaling-and-squaring (`VecInt2d`) invertibility (`compose(exp(+v), exp(-v)) ~ 0`)
     and positive Jacobian determinant (`fold_ratio == 0.0`).
  4. Exact cubic B-spline partition of unity & constant-field reproduction (`CubicBSplineInterpolator2d`).
  5. Every deep baseline (`VoxelMorph2D`, `VoxelMorphDiff2D`, `LapIRN2D`, `TransMorphBSpl2D`):
     - Forward + backward shapes `[2, 1, 256, 256]` and `[2, 2, 256, 256]`
     - BF16 autocast safety with FP32 STN / displacement output and zero NaN/Inf gradients
     - `RegistrationAdapter` contract + end-to-end 1-step `tm2d.engine.train_one_epoch` and
       `evaluate_loader` compatibility (both deep & classical adapters!).
  6. Factory API (`list_baselines`, `build_baseline_system`, `run_classical_baseline`,
     `count_parameters`, `summarize_baselines`) and `MASTER_PROTOCOL.md` canonical key aliases.
"""

import os
import sys
import time
import tempfile

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

TM2D_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if TM2D_DIR not in sys.path:
    sys.path.insert(0, TM2D_DIR)

from tm2d import coords, data as tm_data, engine, losses as tm_losses, metrics as tm_metrics
from tm2d.baselines import (
    CubicBSplineInterpolator2d,
    LapIRN2D,
    TransMorphBSpl2D,
    VecInt2d,
    VoxelMorph2D,
    VoxelMorphDiff2D,
    build_baseline_system,
    canonical_baseline_name,
    compose_pixel_flow_2d,
    compute_lapirn_pyramid_sim_loss,
    count_parameters,
    list_baselines,
    list_classical_baselines,
    run_classical_baseline,
    summarize_baselines,
    train_baseline_one_epoch,
)
from tm2d.registry import RegistrationAdapter


def _make_synthetic_shifted_square(
    size: int = 128,
    dy: float = 6.0,
    dx: float = -4.0,
):
    """Create a synthetic shifted textured square with exact known pull displacement (dy, dx).

    Constructs `fixed = warp_with_pixel_flow(moving, true_disp)` where `true_disp` has
    `ch0 = dy, ch1 = dx`, so registering `moving -> fixed` recovers `disp_px ≈ (dy, dx)`.
    """
    h = w = int(size)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Smooth-edged square with rich internal multi-frequency intensity texture
    # (so intensity-, gradient-, and MI-based classical methods all have well-posed gradients)
    cy, cx = h * 0.5, w * 0.5
    half = h * 0.22
    dist_y = np.maximum(np.abs(yy - cy) - half, 0.0)
    dist_x = np.maximum(np.abs(xx - cx) - half, 0.0)
    dist = np.sqrt(dist_y ** 2 + dist_x ** 2)
    envelope = np.exp(-(dist ** 2) / (2.0 * 3.0 ** 2))

    texture = (
        0.55
        + 0.22 * np.sin(2.0 * np.pi * (yy - cy) / 18.0) * np.cos(2.0 * np.pi * (xx - cx) / 18.0)
        + 0.15 * np.exp(-((yy - (cy - 8.0)) ** 2 + (xx - (cx + 6.0)) ** 2) / (2.0 * 10.0 ** 2))
    )
    moving_np = np.clip(envelope * texture, 0.0, 1.0).astype(np.float32)
    moving_mask = ((np.abs(yy - cy) <= half) & (np.abs(xx - cx) <= half)).astype(np.int64)

    true_disp = torch.zeros((1, 2, h, w), dtype=torch.float32)
    true_disp[:, 0] = float(dy)
    true_disp[:, 1] = float(dx)

    moving_t = torch.from_numpy(moving_np)[None, None]
    fixed_t = coords.warp_with_pixel_flow(moving_t, true_disp, mode="bilinear", padding_mode="border")
    fixed_np = fixed_t[0, 0].numpy().astype(np.float32)

    moving_mask_t = torch.from_numpy(moving_mask.astype(np.float32))[None, None]
    fixed_mask_t = coords.warp_with_pixel_flow(moving_mask_t, true_disp, mode="nearest", padding_mode="border")
    fixed_mask = fixed_mask_t[0, 0].numpy().astype(np.int64)
    return moving_np, fixed_np, moving_mask, fixed_mask, true_disp


def test_analytic_shift_convention_dice_gt_099():
    """Sanity check: warping moving with exact true_disp (dy=+6, dx=-4) yields Dice > 0.99."""
    moving_np, fixed_np, moving_mask, fixed_mask, true_disp = _make_synthetic_shifted_square(
        size=128, dy=6.0, dx=-4.0
    )
    warped_mask = coords.warp_with_pixel_flow(
        torch.from_numpy(moving_mask.astype(np.float32))[None, None],
        true_disp,
        mode="nearest",
        padding_mode="border",
    ).round().long()

    dice_before = tm_metrics.seg_metrics_multiclass(
        torch.from_numpy(moving_mask)[None, None],
        torch.from_numpy(fixed_mask)[None, None],
        num_classes=2,
        compute_surface=False,
    )["dice"]
    dice_after = tm_metrics.seg_metrics_multiclass(
        warped_mask,
        torch.from_numpy(fixed_mask)[None, None],
        num_classes=2,
        compute_surface=False,
    )["dice"]
    assert dice_before < 0.85
    assert dice_after > 0.99, f"Expected analytic warp Dice > 0.99, got {dice_after:.4f}"


@pytest.mark.parametrize("method_name", list_classical_baselines())
def test_classical_baseline_synthetic_translation_sign_and_dice(method_name):
    """Every classical baseline must recover (dy=+6, dx=-4) sign & achieve warped Dice > 0.90."""
    dy_true, dx_true = 6.0, -4.0
    moving_np, fixed_np, moving_mask, fixed_mask, _ = _make_synthetic_shifted_square(
        size=128, dy=dy_true, dx=dx_true
    )

    t0 = time.perf_counter()
    disp_px = run_classical_baseline(method_name, moving_np, fixed_np)
    elapsed = time.perf_counter() - t0

    assert isinstance(disp_px, np.ndarray)
    assert disp_px.shape == (2, 128, 128), f"{method_name}: unexpected shape {disp_px.shape}"
    assert disp_px.dtype == np.float32
    assert np.isfinite(disp_px).all(), f"{method_name}: NaN/Inf in displacement field!"
    assert elapsed < 5.0, f"{method_name} too slow on 128x128: {elapsed:.2f}s"

    disp_t = torch.from_numpy(disp_px)[None]
    warped_mask = coords.warp_with_pixel_flow(
        torch.from_numpy(moving_mask.astype(np.float32))[None, None],
        disp_t,
        mode="nearest",
        padding_mode="border",
    ).round().long()

    dice_before = tm_metrics.seg_metrics_multiclass(
        torch.from_numpy(moving_mask)[None, None],
        torch.from_numpy(fixed_mask)[None, None],
        num_classes=2,
        compute_surface=False,
    )["dice"]
    dice_after = tm_metrics.seg_metrics_multiclass(
        warped_mask,
        torch.from_numpy(fixed_mask)[None, None],
        num_classes=2,
        compute_surface=False,
    )["dice"]

    roi = fixed_mask > 0
    mean_dy = float(disp_px[0][roi].mean())
    mean_dx = float(disp_px[1][roi].mean())

    assert dice_after > 0.90, (
        f"{method_name}: warped Dice={dice_after:.4f} (before={dice_before:.4f}), "
        f"mean_dy={mean_dy:.2f}, mean_dx={mean_dx:.2f}"
    )
    assert mean_dy > 2.5 and np.sign(mean_dy) == np.sign(dy_true), (
        f"{method_name}: wrong dy sign/magnitude: {mean_dy:.2f} vs +{dy_true}"
    )
    assert mean_dx < -1.5 and np.sign(mean_dx) == np.sign(dx_true), (
        f"{method_name}: wrong dx sign/magnitude: {mean_dx:.2f} vs {dx_true}"
    )

    # Diffeomorphic Demons must maintain zero folding on smooth translation
    if method_name == "sitk_diff_demons":
        jstats = tm_metrics.jacobian_stats(disp_t)
        assert jstats["fold_ratio"] == 0.0, f"DiffDemons produced folding: {jstats['fold_ratio']}"


def test_compose_pixel_flow_2d_exact_affine_and_shift():
    """Verify compose_pixel_flow_2d(u1, u2) matches exact closed-form composition AND sequential warp."""
    h, w = 64, 64
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5

    # Non-trivial affine first flow u1(y, x) and sub-pixel shift second flow u2 = (+2.5, -3.0)
    def eval_u1(y_grid, x_grid):
        return torch.stack(
            [
                0.08 * (y_grid - cy) + 0.05 * (x_grid - cx) + 1.5,
                -0.04 * (y_grid - cy) + 0.06 * (x_grid - cx) - 1.0,
            ],
            dim=0,
        )[None]

    u1 = eval_u1(yy, xx)
    u2_sub = torch.stack([torch.full_like(yy, 2.5), torch.full_like(xx, -3.0)], dim=0)[None]
    u_comp_sub = compose_pixel_flow_2d(u1, u2_sub)

    # Exact closed-form pull composition: u_exact(y, x) = u2(y, x) + u1(y + u2_y, x + u2_x)
    u_exact_sub = u2_sub + eval_u1(yy + 2.5, xx - 3.0)
    disp_err = (u_comp_sub[:, :, 8:-8, 8:-8] - u_exact_sub[:, :, 8:-8, 8:-8]).abs().max().item()
    assert disp_err < 1e-4, f"Analytic composition mismatch: max_err={disp_err:.6f} px"

    # Guard against wrong order (u1 + warp(u2, u1)) which misses the affine cross term A * u2
    wrong_order = u1 + coords.warp_with_pixel_flow(u2_sub, u1, mode="bilinear", padding_mode="border")
    wrong_err = (wrong_order[:, :, 8:-8, 8:-8] - u_exact_sub[:, :, 8:-8, 8:-8]).abs().max().item()
    assert wrong_err > 0.1, f"Expected wrong order error > 0.1 px, got {wrong_err:.4f}"

    # Verify sequential image warp matches direct composed warp to < 1e-4 (zero double-interp blur on integer u2)
    img = (torch.sin(2.0 * np.pi * yy / 24.0) * torch.cos(2.0 * np.pi * xx / 20.0))[None, None]
    u2_int = torch.stack([torch.full_like(yy, 2.0), torch.full_like(xx, -3.0)], dim=0)[None]
    seq_warp = coords.warp_with_pixel_flow(
        coords.warp_with_pixel_flow(img, u1, mode="bilinear", padding_mode="border"),
        u2_int,
        mode="bilinear",
        padding_mode="border",
    )
    direct_warp = coords.warp_with_pixel_flow(
        img, compose_pixel_flow_2d(u1, u2_int), mode="bilinear", padding_mode="border"
    )
    img_diff = (seq_warp[:, :, 8:-8, 8:-8] - direct_warp[:, :, 8:-8, 8:-8]).abs().max().item()
    assert img_diff < 1e-4, f"Sequential vs composed image warp mismatch: {img_diff:.6f}"


def test_vec_int_diffeomorphic_invertibility_and_zero_folding():
    """Verify VecInt2d produces zero folding and exp(+v) o exp(-v) ≈ 0."""
    h, w = 64, 64
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h),
        torch.linspace(-1.0, 1.0, w),
        indexing="ij",
    )
    # Smooth vortex-like velocity field vanishing near boundaries
    env = torch.exp(-(yy ** 2 + xx ** 2) / 0.25)
    vel = torch.stack([4.0 * env * xx, -4.0 * env * yy], dim=0)[None]

    integrator = VecInt2d((h, w), nsteps=7)
    phi_pos = integrator(vel)
    phi_neg = integrator(-vel)

    assert tm_metrics.jacobian_stats(phi_pos)["fold_ratio"] == 0.0
    assert tm_metrics.jacobian_stats(phi_neg)["fold_ratio"] == 0.0

    round_trip = compose_pixel_flow_2d(phi_pos, phi_neg)
    max_err = round_trip[:, :, 8:-8, 8:-8].abs().max().item()
    assert max_err < 0.05, f"SVF invertibility error too high: {max_err:.4f} px"


def test_cubic_bspline_partition_of_unity_and_constant_reproduction():
    """Verify CubicBSplineInterpolator2d preserves exact constant fields and C^2 smoothness."""
    interp = CubicBSplineInterpolator2d(img_size=(256, 256), cps=(4, 4))
    assert torch.allclose(interp.basis_h.sum(dim=1), torch.ones(256), atol=1e-6)
    assert torch.allclose(interp.basis_w_t.sum(dim=0), torch.ones(256), atol=1e-6)

    ctrl = torch.zeros((2, 2, 64, 64), dtype=torch.float32)
    ctrl[:, 0] = 5.25
    ctrl[:, 1] = -3.75
    dense = interp(ctrl)
    assert dense.shape == (2, 2, 256, 256)
    assert torch.allclose(dense[:, 0], torch.full((2, 256, 256), 5.25), atol=1e-5)
    assert torch.allclose(dense[:, 1], torch.full((2, 256, 256), -3.75), atol=1e-5)


@pytest.mark.parametrize("model_name", list_baselines("deep"))
def test_deep_baseline_shapes_backward_and_bf16_autocast(model_name):
    """Test every deep baseline on [2, 1, 256, 256] forward + backward + BF16 autocast + FP32 STN."""
    use_cuda_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    device = torch.device("cuda" if use_cuda_bf16 else "cpu")

    adapter = build_baseline_system(model_name, img_size=(256, 256), device=device)
    assert isinstance(adapter, RegistrationAdapter)
    n_params = count_parameters(adapter)
    assert n_params > 100_000, f"{model_name} has unexpectedly tiny param count: {n_params}"

    moving = torch.rand((2, 1, 256, 256), device=device, dtype=torch.float32)
    fixed = torch.rand((2, 1, 256, 256), device=device, dtype=torch.float32)

    adapter.model.train()
    adapter.model.zero_grad(set_to_none=True)

    autocast_device = "cuda" if device.type == "cuda" else "cpu"
    with torch.amp.autocast(device_type=autocast_device, enabled=True, dtype=torch.bfloat16):
        out = adapter.forward(moving, fixed)
        loss = (out.warped - fixed).pow(2).mean() + 0.01 * out.disp_px.pow(2).mean()
        if adapter.backbone == "diff":
            assert "reg_loss" in out.aux and out.aux["reg_loss"] is not None
            assert torch.isfinite(out.aux["reg_loss"])
            loss = loss + 0.01 * out.aux["reg_loss"]

    assert out.warped.shape == (2, 1, 256, 256)
    assert out.disp_px.shape == (2, 2, 256, 256)
    assert out.warped.dtype == torch.float32, f"{model_name}: warped must be FP32 (STN safe)"
    assert out.disp_px.dtype == torch.float32, f"{model_name}: disp_px must be FP32"
    assert torch.isfinite(out.warped).all()
    assert torch.isfinite(out.disp_px).all()

    # Check warp_with_pixel_flow agrees identically with adapter.forward warped output
    ref_warped = coords.warp_with_pixel_flow(moving, out.disp_px, mode="bilinear", padding_mode="border")
    assert torch.allclose(out.warped, ref_warped, atol=1e-5, rtol=1e-5)

    loss.backward()
    grad_norms = [p.grad.norm().item() for p in adapter.model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0, f"{model_name}: no gradients flowed!"
    assert all(np.isfinite(g) for g in grad_norms), f"{model_name}: non-finite gradients!"
    assert sum(grad_norms) > 0.0, f"{model_name}: all gradients are zero!"

    # Verify deterministic eval mode (especially probabilistic VoxelMorphDiff2D)
    adapter.model.eval()
    with torch.no_grad():
        out1 = adapter.forward(moving, fixed)
        out2 = adapter.forward(moving, fixed)
    assert torch.allclose(out1.disp_px, out2.disp_px, atol=1e-6)


def test_factory_aliases_and_engine_end_to_end_compatibility():
    """Verify factory aliases, summarize_baselines, and 1-step train/eval in `tm2d.engine`."""
    assert canonical_baseline_name("voxelmorph2d") == "VoxelMorph2D"
    assert canonical_baseline_name("VoxelMorph-Diff-2D") == "VoxelMorphDiff2D"
    assert canonical_baseline_name("lapirn_2d") == "LapIRN2D"
    assert canonical_baseline_name("transmorph-bspl") == "TransMorphBSpl2D"
    assert canonical_baseline_name("diffeo_demons") == "sitk_diff_demons"
    assert canonical_baseline_name("bspline_ffd") == "sitk_bspline"

    summary = summarize_baselines(img_size=(256, 256))
    for name in list_baselines("all"):
        assert name in summary

    with tempfile.TemporaryDirectory() as tmp:
        img = np.random.RandomState(42).rand(64, 64).astype(np.float32)
        seg = np.zeros((64, 64), dtype=np.int16)
        seg[16:48, 16:48] = 1
        seg[24:40, 24:40] = 2

        paths = []
        for idx in range(2):
            p = os.path.join(tmp, f"pair_{idx}.npz")
            np.savez_compressed(
                p,
                moving=img,
                fixed=img,
                moving_seg=seg,
                fixed_seg=seg,
                spacing=np.array([0.5, 0.5], dtype=np.float32),
                pair_type="ed_to_es",
                image_quality="Good",
            )
            paths.append(p)

        tr_loader = DataLoader(tm_data.CAMUSInferDataset(paths, return_meta=False), batch_size=2, shuffle=False)
        ev_loader = DataLoader(tm_data.CAMUSInferDataset(paths, return_meta=True), batch_size=1, shuffle=False)
        device = torch.device("cpu")

        # 1) Deep baseline (VoxelMorphDiff2D uses backbone="diff" KL loss inside engine.py)
        diff_adapter = build_baseline_system(
            "VoxelMorphDiff2D",
            img_size=(64, 64),
            device=device,
            enc_channels=(8, 16, 32),
            dec_channels=(32, 16, 8),
        )
        opt = torch.optim.AdamW(diff_adapter.model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        step_cfg = engine.TrainStepConfig(
            num_classes=3, lambda_dice=0.0, lambda_reg=0.01, train_sim_roi="sector", amp=False, print_freq=10
        )
        tr_stats = engine.train_one_epoch(
            diff_adapter,
            tr_loader,
            opt,
            scaler,
            tm_losses.build_similarity_loss("ssim_lncc", device),
            tm_losses.BendingEnergy2d(),
            tm_losses.InverseConsistencyLoss2d(),
            tm_losses.JacobianDetLoss2d(),
            step_cfg,
            device,
            epoch=1,
            max_epochs=2,
            init_lr=1e-4,
        )
        assert np.isfinite(tr_stats["loss"])
        ev_deep = engine.evaluate_loader(diff_adapter, ev_loader, num_classes=3, device=device, eval_ice=True, print_examples=0)
        assert np.isfinite(ev_deep["overall"]["dice_after"])

        # 2) Classical baseline adapter inside the exact same evaluate_loader
        classical_adapter = build_baseline_system("sitk_diff_demons", img_size=(64, 64), device=device)
        ev_cls = engine.evaluate_loader(classical_adapter, ev_loader, num_classes=3, device=device, eval_ice=True, print_examples=0)
        assert np.isfinite(ev_cls["overall"]["dice_after"])
        assert count_parameters(classical_adapter) == 0


def test_lapirn_pyramid_deep_supervision_and_zero_gt_mask_leak():
    """Verify LapIRN2D exposes multi-scale warps, trains via pyramid loss, and has 0 GT leak in sector mode."""
    device = torch.device("cpu")
    adapter = build_baseline_system("LapIRN2D", img_size=(64, 64), device=device, base_channels=8, num_res_blocks=1)
    moving = torch.rand((2, 1, 64, 64), dtype=torch.float32)
    fixed = torch.rand((2, 1, 64, 64), dtype=torch.float32)
    out = adapter.forward(moving, fixed)

    for k, shape in [
        ("warped_lv1", (2, 1, 16, 16)),
        ("warped_lv2", (2, 1, 32, 32)),
        ("fixed_lv1", (2, 1, 16, 16)),
        ("fixed_lv2", (2, 1, 32, 32)),
        ("disp_lv1", (2, 2, 16, 16)),
        ("disp_lv2", (2, 2, 32, 32)),
    ]:
        assert k in out.aux, f"Missing {k} in LapIRN2D aux!"
        assert tuple(out.aux[k].shape) == shape
        assert out.aux[k].dtype == torch.float32

    crit = tm_losses.build_similarity_loss("ssim_lncc", device)
    seg_a = torch.zeros((2, 1, 64, 64), dtype=torch.long)
    seg_a[:, :, 16:48, 16:48] = 1
    seg_b = torch.randint(0, 3, (2, 1, 64, 64), dtype=torch.long)

    loss_a = compute_lapirn_pyramid_sim_loss(out, fixed, seg_a, crit, roi_mode="sector")
    loss_b = compute_lapirn_pyramid_sim_loss(out, fixed, seg_b, crit, roi_mode="sector")
    loss_none = compute_lapirn_pyramid_sim_loss(out, fixed, None, crit, roi_mode="sector")
    assert torch.isfinite(loss_a)
    assert torch.allclose(loss_a, loss_b, atol=0.0, rtol=0.0), "GT mask leak detected in sector mode!"
    assert torch.allclose(loss_a, loss_none, atol=0.0, rtol=0.0)

    # Verify all 3 pyramid stages receive non-zero gradients under train_baseline_one_epoch
    with tempfile.TemporaryDirectory() as tmp:
        img = np.random.RandomState(7).rand(64, 64).astype(np.float32)
        seg = np.zeros((64, 64), dtype=np.int16)
        seg[16:48, 16:48] = 1
        paths = []
        for idx in range(2):
            p = os.path.join(tmp, f"p_{idx}.npz")
            np.savez_compressed(p, moving=img, fixed=np.roll(img, 3, axis=0), moving_seg=seg, fixed_seg=seg)
            paths.append(p)
        tr_loader = DataLoader(tm_data.CAMUSInferDataset(paths, return_meta=False), batch_size=2, shuffle=False)
        opt = torch.optim.AdamW(adapter.model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        cfg = engine.TrainStepConfig(num_classes=3, lambda_dice=0.0, train_sim_roi="sector", amp=False, print_freq=10)
        stats = train_baseline_one_epoch(
            adapter, tr_loader, opt, scaler, crit,
            tm_losses.BendingEnergy2d(), tm_losses.InverseConsistencyLoss2d(), tm_losses.JacobianDetLoss2d(),
            cfg, device, epoch=1, max_epochs=2, init_lr=1e-4, use_lapirn_pyramid_loss=True,
        )
        assert np.isfinite(stats["loss"])
        for stage_name in ("stage1", "stage2", "stage3"):
            stage = getattr(adapter.model, stage_name)
            gnorm = sum(p.grad.abs().sum().item() for p in stage.parameters() if p.grad is not None)
            assert gnorm > 0.0, f"LapIRN2D.{stage_name} received zero gradient!"
