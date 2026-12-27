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
    BaselineRegistrationAdapter,
    CorrMLP2D,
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
from tm2d.baselines.corrmlp import _MultiWindowCorr2d
from tm2d.baselines.factory import _compute_corrmlp_pyramid_sim_loss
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
    assert canonical_baseline_name("corrmlp") == "CorrMLP2D"
    assert canonical_baseline_name("corrmlp2d") == "CorrMLP2D"
    assert canonical_baseline_name("corrmlp_2d") == "CorrMLP2D"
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


def test_corrmlp2d_pull_warp_corr_siamese_and_exact_inverse():
    """Verify CorrMLP2D param budget, multi-window pull-warp corr, Siamese parity, and 4-level SVF inverse."""
    # 1) Parameter budget at 256x256 (~3-5M params)
    full_adapter = build_baseline_system("CorrMLP2D", img_size=(256, 256), device="cpu")
    n_params = count_parameters(full_adapter)
    assert 3_000_000 <= n_params <= 5_000_000, f"CorrMLP2D params out of 3-5M target: {n_params:,}"

    # 2) Fused multi-window local correlation exact pull-warp offset & gain invariance
    corr = _MultiWindowCorr2d(windows=((2, 1), (2, 2)))
    fm = torch.randn((1, 16, 32, 32))
    ff = torch.zeros_like(fm)
    ff[:, :, 4:28, 4:28] = fm[:, :, 6:30, 0:24]  # ff(h, w) = fm(h + 2, w - 4)
    vol = corr(ff, fm)
    peak_idx = int(vol[0, :, 16, 16].argmax().item())
    assert corr.offsets[peak_idx] == (2, -4), f"Wrong pull-warp peak offset: {corr.offsets[peak_idx]}"
    assert abs(vol[0, peak_idx, 16, 16].item() - 1.0) < 1e-5
    # Multiplicative brightness scaling must leave L2-normalized correlation invariant
    vol_scaled = corr(ff * 0.35, fm * 2.75)
    assert torch.allclose(vol, vol_scaled, atol=1e-5)
    # Training shift-dot path must match inference F.unfold path identically
    ff_g = ff.clone().requires_grad_(True)
    fm_g = fm.clone().requires_grad_(True)
    vol_train = corr(ff_g, fm_g)
    assert torch.allclose(vol_train, vol, atol=1e-6)
    vol_train.sum().backward()
    assert ff_g.grad is not None and torch.isfinite(ff_g.grad).all()

    # Checkpointed training mode must match non-checkpointed forward and gradients exactly
    m_ckpt = CorrMLP2D(
        img_size=(64, 64), enc_channels=(8, 16, 32, 48), dec_channels=(8, 16, 32, 48),
        num_mlp_blocks=(1, 1, 1, 1), use_svf=True, use_checkpoint=True,
    )
    m_nockpt = CorrMLP2D(
        img_size=(64, 64), enc_channels=(8, 16, 32, 48), dec_channels=(8, 16, 32, 48),
        num_mlp_blocks=(1, 1, 1, 1), use_svf=True, use_checkpoint=False,
    )
    m_nockpt.load_state_dict(m_ckpt.state_dict())
    m_ckpt.train()
    m_nockpt.train()
    xm = torch.rand((2, 1, 64, 64))
    xf = torch.rand((2, 1, 64, 64))
    wc, dc, _ = m_ckpt.forward_with_aux(xm, xf)
    wn, dn, _ = m_nockpt.forward_with_aux(xm, xf)
    assert torch.allclose(wc, wn, atol=1e-5) and torch.allclose(dc, dn, atol=1e-5)
    ((wc - xf).pow(2).mean() + 0.05 * dc.pow(2).mean()).backward()
    ((wn - xf).pow(2).mean() + 0.05 * dn.pow(2).mean()).backward()
    for (n1, p1), (_, p2) in zip(m_ckpt.named_parameters(), m_nockpt.named_parameters()):
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None, f"Grad presence mismatch on {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-3), f"Grad mismatch on {n1}"

    # 3) Siamese encode_image + decode_pair exact equivalence with batched forward_with_aux
    model = CorrMLP2D(
        img_size=(64, 64),
        enc_channels=(8, 16, 32, 48),
        dec_channels=(8, 16, 32, 48),
        num_mlp_blocks=(1, 1, 1, 1),
        use_svf=True,
    )
    model.eval()
    moving = torch.rand((2, 1, 64, 64))
    fixed = torch.rand((2, 1, 64, 64))
    with torch.no_grad():
        w_batched, d_batched, aux_b = model.forward_with_aux(moving, fixed, return_inverse=True, return_pyramid_warps=True)
        enc_m = model.encode_image(moving)
        enc_f = model.encode_image(fixed)
        w_siam, d_siam, aux_s = model.decode_pair(enc_m, enc_f, return_inverse=True, return_pyramid_warps=True)

    assert torch.allclose(w_batched, w_siam, atol=1e-5)
    assert torch.allclose(d_batched, d_siam, atol=1e-5)
    assert "disp_inv_px" in aux_b and aux_b["disp_inv_px"].shape == (2, 2, 64, 64)
    assert torch.allclose(aux_b["disp_inv_px"], aux_s["disp_inv_px"], atol=1e-5)

    # 4) 4-level pyramid loss bitwise zero GT-mask leakage in sector mode
    crit = tm_losses.build_similarity_loss("ssim_lncc", torch.device("cpu"))
    out_obj = type("TmpOut", (), {"warped": w_batched, "aux": aux_b})()
    seg_a = torch.zeros((2, 1, 64, 64), dtype=torch.long)
    seg_a[:, :, 16:48, 16:48] = 1
    seg_b = torch.randint(0, 3, (2, 1, 64, 64), dtype=torch.long)
    la = _compute_corrmlp_pyramid_sim_loss(out_obj, fixed, seg_a, crit, roi_mode="sector")
    lb = _compute_corrmlp_pyramid_sim_loss(out_obj, fixed, seg_b, crit, roi_mode="sector")
    assert torch.isfinite(la) and torch.allclose(la, lb, atol=0.0, rtol=0.0)

    # 5) 4-level Lie-group analytical inverse exactness on smooth multi-scale velocities (256x256)
    m256 = CorrMLP2D(
        img_size=(256, 256),
        enc_channels=(8, 16, 32, 48),
        dec_channels=(8, 16, 32, 48),
        num_mlp_blocks=(1, 1, 1, 1),
        use_svf=True,
        int_steps=7,
    ).eval()

    def _smooth_vel(h: int, w: int, amp: float) -> torch.Tensor:
        yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, h), torch.linspace(-1.0, 1.0, w), indexing="ij")
        env = torch.exp(-(yy ** 2 + xx ** 2) / 0.25)
        return torch.stack([amp * env * (0.7 * yy + 0.4 * xx), amp * env * (-0.4 * yy + 0.7 * xx)], dim=0)[None]

    with torch.no_grad():
        v3, v2, v1, v0 = _smooth_vel(32, 32, 2.0), _smooth_vel(64, 64, 1.0), _smooth_vel(128, 128, 0.5), _smooth_vel(256, 256, 0.5)
        from tm2d.baselines import resize_disp_2d
        u3, u3_inv = m256.vec_lv3(v3), m256.vec_lv3(-v3)
        du2, du2_inv = m256.vec_lv2(v2), m256.vec_lv2(-v2)
        u2 = m256._compose_cached(m256.stn_lv2, resize_disp_2d(u3, (64, 64)), du2)
        u2_inv = m256._compose_cached(m256.stn_lv2, du2_inv, resize_disp_2d(u3_inv, (64, 64)))
        du1, du1_inv = m256.vec_lv1(v1), m256.vec_lv1(-v1)
        u1 = m256._compose_cached(m256.stn_lv1, resize_disp_2d(u2, (128, 128)), du1)
        u1_inv = m256._compose_cached(m256.stn_lv1, du1_inv, resize_disp_2d(u2_inv, (128, 128)))
        du0, du0_inv = m256.vec_lv0(v0), m256.vec_lv0(-v0)
        u0 = m256._compose_cached(m256.stn_lv0, resize_disp_2d(u1, (256, 256)), du0)
        u0_inv = m256._compose_cached(m256.stn_lv0, du0_inv, resize_disp_2d(u1_inv, (256, 256)))

    assert u0.abs().max().item() > 3.0
    assert tm_metrics.jacobian_stats(u0)["fold_ratio"] == 0.0
    assert tm_metrics.jacobian_stats(u0_inv)["fold_ratio"] == 0.0
    assert compose_pixel_flow_2d(u0, u0_inv)[:, :, 16:-16, 16:-16].abs().max().item() < 0.02
    assert compose_pixel_flow_2d(u0_inv, u0)[:, :, 16:-16, 16:-16].abs().max().item() < 0.02

    # Also verify live CorrMLP2D forward_with_aux(..., return_inverse=True) on smooth 128x128 inputs
    m128 = CorrMLP2D(
        img_size=(128, 128),
        enc_channels=(8, 16, 32, 48),
        dec_channels=(8, 16, 32, 48),
        num_mlp_blocks=(1, 1, 1, 1),
        use_svf=True,
        int_steps=7,
    ).eval()
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, 128), torch.linspace(-1.0, 1.0, 128), indexing="ij")
    sm_m = torch.exp(-((yy - 0.05) ** 2 + (xx + 0.05) ** 2) / 0.18)[None, None]
    sm_f = torch.exp(-((yy + 0.05) ** 2 + (xx - 0.05) ** 2) / 0.14)[None, None]
    torch.manual_seed(42)
    with torch.no_grad():
        for dec, std in ((m128.dec3, 0.005), (m128.dec2, 0.008), (m128.dec1, 0.01), (m128.dec0, 0.01)):
            dec.flow_head.weight.normal_(0.0, std)
        _, disp_fwd, aux_inv = m128.forward_with_aux(sm_m, sm_f, return_inverse=True)
        disp_inv = aux_inv["disp_inv_px"]
    assert disp_fwd.abs().max().item() > 1.0
    assert tm_metrics.jacobian_stats(disp_fwd)["fold_ratio"] == 0.0
    assert tm_metrics.jacobian_stats(disp_inv)["fold_ratio"] == 0.0
    assert compose_pixel_flow_2d(disp_fwd, disp_inv)[:, :, 16:-16, 16:-16].abs().mean().item() < 0.05
    assert compose_pixel_flow_2d(disp_inv, disp_fwd)[:, :, 16:-16, 16:-16].abs().mean().item() < 0.05


@pytest.mark.parametrize("model_name", ["LapIRN2D", "CorrMLP2D"])
def test_plugin_triplet_training_for_lapirn_and_corrmlp(model_name):
    """Verify plug-in split-backward Phase-Transitive Triplets work cleanly for LapIRN2D and CorrMLP2D."""
    device = torch.device("cpu")
    kwargs = (
        {"base_channels": 8, "num_res_blocks": 1}
        if model_name == "LapIRN2D"
        else {"enc_channels": (8, 16, 32, 48), "dec_channels": (8, 16, 32, 48), "num_mlp_blocks": (1, 1, 1, 1)}
    )
    adapter = build_baseline_system(model_name, img_size=(64, 64), device=device, **kwargs)

    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.RandomState(11)
        img_a = rng.rand(64, 64).astype(np.float32)
        img_b = np.roll(img_a, 2, axis=0)
        img_c = np.roll(img_a, 4, axis=0)
        seg = np.zeros((64, 64), dtype=np.int16)
        seg[16:48, 16:48] = 1
        paths = []
        for idx in range(2):
            p = os.path.join(tmp, f"p_{idx}.npz")
            np.savez_compressed(p, moving=img_a, fixed=img_c, moving_seg=seg, fixed_seg=seg)
            paths.append(p)

        tr_loader = DataLoader(tm_data.CAMUSInferDataset(paths, return_meta=False), batch_size=2, shuffle=False)
        triplet_tensors = [
            (
                torch.from_numpy(img_a[None]),
                torch.from_numpy(img_b[None]),
                torch.from_numpy(img_c[None]),
            )
            for _ in range(2)
        ]
        triplet_loader = DataLoader(triplet_tensors, batch_size=2, shuffle=False)

        opt = torch.optim.AdamW(adapter.model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        cfg = engine.TrainStepConfig(
            num_classes=3, lambda_dice=0.0, lambda_reg=0.5, lambda_ic=0.05, lambda_jac=5.0,
            train_sim_roi="sector", amp=False, print_freq=10,
        )
        crit_img = tm_losses.build_similarity_loss("ssim_lncc", device)

        # Backward compatibility: without triplet_loader, returns dict
        res_pair_only = train_baseline_one_epoch(
            adapter, tr_loader, opt, scaler, crit_img,
            tm_losses.BendingEnergy2d(), tm_losses.InverseConsistencyLoss2d(), tm_losses.JacobianDetLoss2d(),
            cfg, device, epoch=1, max_epochs=2, init_lr=1e-4,
        )
        assert isinstance(res_pair_only, dict) and np.isfinite(res_pair_only["loss"])

        # Plug-in triplet mode: returns (stats, triplet_iter) with finite positive trans terms
        stats, t_iter = train_baseline_one_epoch(
            adapter, tr_loader, opt, scaler, crit_img,
            tm_losses.BendingEnergy2d(), tm_losses.InverseConsistencyLoss2d(), tm_losses.JacobianDetLoss2d(),
            cfg, device, epoch=1, max_epochs=2, init_lr=1e-4,
            triplet_loader=triplet_loader, triplet_iter=None, lambda_trans=0.5, triplet_freq=1,
        )
        assert isinstance(stats, dict) and t_iter is not None
        assert np.isfinite(stats["loss"])
        assert stats["trans_loss"] > 0.0 and np.isfinite(stats["trans_loss"])
        assert stats["trans_img"] > 0.0 and np.isfinite(stats["trans_img"])
        grad_norms = [p.grad.norm().item() for p in adapter.model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms) and sum(grad_norms) > 0.0


def test_unet_seg_baseline_smoke_train_and_eval():
    """Verify UNetSeg2D (~2M params) trains and evaluates TED, CAMUS, and CardiacUDC cleanly."""
    from paper_benchmark.run_unet_seg_baseline import (
        UNetSeg2D,
        evaluate_camus_direct_seg,
        evaluate_cardiacudc_direct_seg,
        evaluate_ted_direct_seg,
        train_unet_seg,
    )

    model = UNetSeg2D(in_channels=1, num_classes=3)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 1_500_000 <= n_params <= 2_600_000, f"UNetSeg2D params unexpected: {n_params:,}"
    out = model(torch.rand((2, 1, 256, 256)))
    assert out.shape == (2, 3, 256, 256) and torch.isfinite(out).all()

    # Tiny 1-epoch CPU end-to-end smoke test on synthetic 64x64 manifests
    import json
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        yy, xx = np.mgrid[0:64, 0:64]
        seg_ed = np.zeros((64, 64), dtype=np.uint8)
        seg_ed[(yy - 32) ** 2 + (xx - 32) ** 2 <= 16 ** 2] = 2
        seg_ed[(yy - 32) ** 2 + (xx - 32) ** 2 <= 11 ** 2] = 1
        seg_es = np.zeros((64, 64), dtype=np.uint8)
        seg_es[(yy - 32) ** 2 + (xx - 32) ** 2 <= 13 ** 2] = 2
        seg_es[(yy - 32) ** 2 + (xx - 32) ** 2 <= 8 ** 2] = 1
        img_ed = (0.1 + 0.4 * (seg_ed == 2) + 0.15 * (seg_ed == 1)).astype(np.float32)
        img_es = (0.1 + 0.4 * (seg_es == 2) + 0.15 * (seg_es == 1)).astype(np.float32)

        def _write_pair_manifest(name: str, pid: str):
            npz_p = tmp_p / f"{name}.npz"
            np.savez_compressed(
                npz_p, moving=img_ed, fixed=img_es, moving_seg=seg_ed, fixed_seg=seg_es,
                spacing=np.array([0.5, 0.5], dtype=np.float32), patient_id=pid,
                src_idx=0, tgt_idx=5, src="ED", tgt="ES", pair_type="ed_to_es", image_quality="Good",
            )
            jl_p = tmp_p / f"{name}.jsonl"
            with open(jl_p, "w", encoding="utf-8") as f:
                f.write(json.dumps({
                    "patient_id": pid, "npz_path": str(npz_p), "src_idx": 0, "tgt_idx": 5,
                    "src": "ED", "tgt": "ES", "pair_type": "ed_to_es", "image_quality": "Good",
                    "spacing": [0.5, 0.5], "video_id": pid, "group_id": pid, "site": "G",
                }) + "\n")
            return jl_p

        tr_jl = _write_pair_manifest("tr", "p01")
        va_jl = _write_pair_manifest("va", "p02")
        te_jl = _write_pair_manifest("te", "p03")

        # Synthetic 6-frame cycle for TED eval
        seq_p = tmp_p / "p03_seq.npz"
        imgs_u8 = np.stack([np.rint(img_ed * 255).astype(np.uint8)] * 3 + [np.rint(img_es * 255).astype(np.uint8)] * 3)
        segs_u8 = np.stack([seg_ed] * 3 + [seg_es] * 3)
        np.savez_compressed(seq_p, images=imgs_u8, segs=segs_u8, spacing=np.array([0.5, 0.5], np.float32), ed_idx=0, es_idx=4, mid_idx=2)
        cyc_jl = tmp_p / "cyc.jsonl"
        with open(cyc_jl, "w", encoding="utf-8") as f:
            f.write(json.dumps({"patient_id": "p03", "seq_npz_path": str(seq_p), "image_quality": "Good", "ef_gt_cfg": 55.0}) + "\n")

        out_dir = tmp_p / "unet_out"
        ckpt_p, meta = train_unet_seg(
            str(tr_jl), str(va_jl), str(te_jl), out_dir,
            epochs=1, batch_size=2, lr=1e-3, seed=42, aug=False, amp=False,
            device=torch.device("cpu"), channels=(8, 16, 24, 32, 48),
        )
        assert ckpt_p.exists() and meta["n_train_patients"] == 1

        ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        small_m = UNetSeg2D(channels=ck["channels"])
        small_m.load_state_dict(ck["state_dict"])
        ted_res = evaluate_ted_direct_seg(small_m, cyc_jl, torch.device("cpu"), out_dir)
        assert np.isfinite(ted_res["es"]["dice"]["mean"])
        cam_res = evaluate_camus_direct_seg(small_m, te_jl, torch.device("cpu"), out_dir, "camus_4ch")
        assert cam_res["dice_la"] is None and "N/A" in cam_res["la_status"]
        cudc_res = evaluate_cardiacudc_direct_seg(small_m, te_jl, torch.device("cpu"), out_dir)
        assert "G" in cudc_res["by_site"] and cudc_res["overall"]["la_dice"] is None
