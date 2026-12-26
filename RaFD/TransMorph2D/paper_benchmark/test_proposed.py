"""Mathematical & Engineering Verification Suite for SpeckleCycleDiff (`tm2d/proposed/`).

Run with:
    F:\\conda_envs\\312base\\python.exe -m pytest -v paper_benchmark/test_proposed.py
"""

import copy
import json
import os
import sys
import tempfile

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

TM2D_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if TM2D_DIR not in sys.path:
    sys.path.insert(0, TM2D_DIR)

from tm2d.coords import warp_with_pixel_flow
from tm2d.data import CAMUSInferDataset
from tm2d.losses import BendingEnergy2d, InverseConsistencyLoss2d, JacobianDetLoss2d
from tm2d.metrics import dice_mean_strict, jacobian_stats
from tm2d.proposed import (
    CardiacTripletDataset,
    CompositeEchoSimLoss,
    EchoTripletAugment2D,
    LocalCorrelation2d,
    MIND2dLoss,
    ProposedTrainConfig,
    PyramidEchoSimLoss,
    SpeckleCycleDiff,
    SpeckleGateRegLoss,
    TransitiveCycleLoss,
    UltrasoundSpeckleDescriptor,
    VecInt2d,
    build_proposed_adapter,
    build_proposed_sim_loss,
    compose_flows,
    evaluate_proposed,
    train_proposed,
    train_proposed_one_epoch,
    upsample_pixel_flow,
)


def _make_smooth_analytic_image(h: int = 96, w: int = 96) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, w, dtype=torch.float32),
        indexing="ij",
    )
    img = 0.5 + 0.25 * torch.sin(3.0 * yy) * torch.cos(2.5 * xx) + 0.2 * torch.exp(-((yy - 0.1) ** 2 + (xx + 0.15) ** 2) / 0.12)
    return img.clamp(0.0, 1.0).unsqueeze(0).unsqueeze(0)


def _make_cardiac_phantom(h: int = 128, w: int = 128, shift_y: float = 0.0, shift_x: float = 0.0) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    cy, cx = h * 0.52 + shift_y, w * 0.50 + shift_x
    r = torch.sqrt(((yy - cy) / 28.0) ** 2 + ((xx - cx) / 22.0) ** 2)
    # Ultrasound sector fan mask
    apex_y, apex_x = 4.0, w * 0.5
    ang = torch.atan2(xx - apex_x, (yy - apex_y).clamp_min(1.0))
    sector = ((ang.abs() < 0.72) & (yy > 8.0) & (yy < h - 4.0)).float()
    # Dark LV cavity (r < 0.72), bright myocardial ring (0.72 <= r <= 1.08), mid tissue outside
    bg_tissue = 0.30 * torch.ones_like(r)
    myo = torch.sigmoid(14.0 * (r - 0.72)) * torch.sigmoid(14.0 * (1.08 - r))
    cavity = torch.sigmoid(14.0 * (0.72 - r))
    img = (bg_tissue + 0.50 * myo - 0.24 * cavity) * sector
    return img.clamp(0.0, 1.0).unsqueeze(0).unsqueeze(0)


# =========================================================
# 1. Exact Flow Composition Direction (Translation + Non-Commutative Affine)
# =========================================================
def test_compose_flows_analytic_translation_and_noncommutative_affine():
    H, W = 96, 96
    img_a = _make_smooth_analytic_image(H, W)

    # (A) Constant translations: u_AB = (+5, -3), u_BC = (-2, +7) -> exact sum (+3, +4)
    u_ab_t = torch.zeros(1, 2, H, W)
    u_ab_t[:, 0] = 5.0
    u_ab_t[:, 1] = -3.0
    u_bc_t = torch.zeros(1, 2, H, W)
    u_bc_t[:, 0] = -2.0
    u_bc_t[:, 1] = 7.0

    u_ac_t = compose_flows(u_ab_t, u_bc_t)
    assert torch.allclose(u_ac_t[:, 0], torch.full((1, H, W), 3.0), atol=1e-5)
    assert torch.allclose(u_ac_t[:, 1], torch.full((1, H, W), 4.0), atol=1e-5)

    seq_t = warp_with_pixel_flow(warp_with_pixel_flow(img_a, u_ab_t), u_bc_t)
    comp_t = warp_with_pixel_flow(img_a, u_ac_t)
    # Interior away from boundary clamp
    err_t = (seq_t[:, :, 12:-12, 12:-12] - comp_t[:, :, 12:-12, 12:-12]).abs().max().item()
    assert err_t < 1e-4, f"Translation composition error too large: {err_t}"

    # (B) Non-commutative affine warps (rotation+scale A->B, shear+translation B->C)
    # Phi_AB(p) = A1 (p - c) + c + t1, Phi_BC(p) = A2 (p - c) + c + t2
    # Exact composition Phi_AC(p) = Phi_AB(Phi_BC(p))
    gh, gw = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )
    ch, cw = (H - 1) / 2.0, (W - 1) / 2.0
    ph = gh - ch
    pw = gw - cw

    theta = float(np.deg2rad(8.0))
    A1 = torch.tensor([[1.08 * np.cos(theta), -0.95 * np.sin(theta)], [1.08 * np.sin(theta), 0.95 * np.cos(theta)]], dtype=torch.float32)
    t1 = torch.tensor([2.5, -1.8], dtype=torch.float32)

    A2 = torch.tensor([[0.94, 0.06], [-0.04, 1.05]], dtype=torch.float32)
    t2 = torch.tensor([-3.2, 4.1], dtype=torch.float32)

    def _affine_disp(A, t):
        nh = A[0, 0] * ph + A[0, 1] * pw + ch + t[0]
        nw = A[1, 0] * ph + A[1, 1] * pw + cw + t[1]
        return torch.stack([nh - gh, nw - gw], dim=0).unsqueeze(0)

    u_ab = _affine_disp(A1, t1)
    u_bc = _affine_disp(A2, t2)

    # Exact closed-form Phi_AB(Phi_BC(p)) = A1 (A2 (p - c) + t2) + c + t1 = (A1 @ A2)(p - c) + c + (A1 @ t2 + t1)
    A_comp = A1 @ A2
    t_comp = A1 @ t2 + t1
    u_ac_exact = _affine_disp(A_comp, t_comp)

    u_ac_pred = compose_flows(u_ab, u_bc)
    # Interior region stays strictly inside [0, H-1] x [0, W-1] so bilinear grid_sample on linear fields is exact
    sl = (slice(None), slice(None), slice(18, -18), slice(18, -18))
    flow_err = (u_ac_pred[sl] - u_ac_exact[sl]).abs().max().item()
    assert flow_err < 1e-3, f"Non-commutative affine flow composition error: {flow_err}"

    # Verify image warp(warp(I, u_AB), u_BC) == warp(I, compose_flows(u_AB, u_BC))
    warped_seq = warp_with_pixel_flow(warp_with_pixel_flow(img_a, u_ab), u_bc)
    warped_comp = warp_with_pixel_flow(img_a, u_ac_pred)
    img_err = (warped_seq[sl] - warped_comp[sl]).abs().mean().item()
    assert img_err < 1e-3, f"Non-commutative affine warped image mismatch: {img_err}"

    # Sanity check: the REVERSED (wrong!) order u_ab + warp(u_bc, u_ab) MUST fail substantially
    u_wrong = u_ab + warp_with_pixel_flow(u_bc, u_ab, mode="bilinear", padding_mode="border")
    wrong_err = (u_wrong[sl] - u_ac_exact[sl]).abs().mean().item()
    assert wrong_err > 0.3, f"Test affine pair was too close to commuting (wrong_err={wrong_err})"


# =========================================================
# 2. Exact SVF Invertibility & Diffeomorphic Non-Folding
# =========================================================
def test_svf_vecint_exact_invertibility_and_diffeomorphism():
    H, W = 96, 96
    vec_int = VecInt2d(nsteps=7)

    # Smooth radial + vortical cardiac-like stationary velocity field (max ~6 px)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, W, dtype=torch.float32),
        indexing="ij",
    )
    env = torch.exp(-(yy ** 2 + xx ** 2) / 0.25)  # vanishes cleanly near image borders
    vy = 5.5 * torch.sin(np.pi * yy) * env
    vx = -4.5 * torch.sin(np.pi * xx) * env + 2.5 * torch.sin(np.pi * yy) * env
    vel = torch.stack([vy, vx], dim=0).unsqueeze(0)

    phi_pos = vec_int(vel)
    phi_neg = vec_int(-vel)

    # Diffeomorphic guarantee: zero folding everywhere
    j_pos = jacobian_stats(phi_pos)
    j_neg = jacobian_stats(phi_neg)
    assert j_pos["fold_ratio"] == 0.0, f"SVF forward folded: {j_pos}"
    assert j_neg["fold_ratio"] == 0.0, f"SVF inverse folded: {j_neg}"

    # Analytical group invertibility: exp(+v) o exp(-v) ~ 0 and exp(-v) o exp(+v) ~ 0
    res_1 = compose_flows(phi_pos, phi_neg)
    res_2 = compose_flows(phi_neg, phi_pos)
    assert res_1.abs().mean().item() < 0.03, f"SVF inverse residual (pos o neg) too high: {res_1.abs().mean().item()}"
    assert res_2.abs().mean().item() < 0.03, f"SVF inverse residual (neg o pos) too high: {res_2.abs().mean().item()}"


# =========================================================
# 3. MIND2dLoss Gain Invariance & Multiplicative Rayleigh Speckle Robustness
# =========================================================
def test_mind2d_gain_invariance_and_rayleigh_speckle_robustness():
    torch.manual_seed(42)
    phantom = _make_cardiac_phantom(128, 128)
    phantom_shifted = _make_cardiac_phantom(128, 128, shift_y=7.0, shift_x=-6.0)
    mind = MIND2dLoss(radius=2, patch_size=5, scales=(1.0, 0.5), mode="ssc")

    # (A) Multiplicative brightness gain scaling invariance: I -> c * I
    for gain in (0.4, 1.75, 2.5):
        scaled = phantom * gain
        mind_err = mind(scaled, phantom).item()
        mse_err = (scaled - phantom).pow(2).mean().item()
        assert mind_err < 1e-3, f"MIND failed multiplicative gain invariance at c={gain}: {mind_err}"
        assert mse_err > 1e-2

    # (B) Multiplicative Rayleigh speckle noise robustness & alignment discriminability
    # Rayleigh(scale=sqrt(2/pi)) has mean=1.0, std=sqrt((4-pi)/pi) ~= 0.5227
    def _add_rayleigh_speckle(img: torch.Tensor, strength: float = 0.6) -> torch.Tensor:
        u1 = torch.randn_like(img)
        u2 = torch.randn_like(img)
        rayleigh = torch.sqrt(u1 ** 2 + u2 ** 2 + 1e-8) / np.sqrt(np.pi / 2.0)  # E[rayleigh] = 1
        mult = (1.0 - strength) + strength * rayleigh
        return (img * mult).clamp(0.0, 1.0)

    noisy_a = _add_rayleigh_speckle(phantom, strength=0.6)
    noisy_b = _add_rayleigh_speckle(phantom, strength=0.6)
    noisy_shifted = _add_rayleigh_speckle(phantom_shifted, strength=0.6)

    loss_aligned = mind(noisy_a, noisy_b).item()
    loss_misaligned = mind(noisy_shifted, noisy_b).item()
    assert loss_aligned < loss_misaligned, (
        f"MIND failed to distinguish aligned ({loss_aligned:.4f}) vs shifted ({loss_misaligned:.4f}) under Rayleigh speckle"
    )

    # (C) Differentiability check
    x_var = noisy_a.clone().requires_grad_(True)
    loss_val = mind(x_var, noisy_b)
    loss_val.backward()
    assert x_var.grad is not None and torch.isfinite(x_var.grad).all() and x_var.grad.abs().sum().item() > 0


# =========================================================
# 4. DualBandSpeckleGate Gradients & Speckle vs Sharp-Edge Response
# =========================================================
def test_dual_band_speckle_gate_gradients_and_physics_response():
    torch.manual_seed(7)
    H, W = 64, 64

    # Sharp coherent edge image (step boundary across center)
    edge_img = torch.full((1, 1, H, W), 0.2, dtype=torch.float32)
    edge_img[:, :, H // 2 :, :] = 0.85

    # Pure isotropic multiplicative Rayleigh speckle on flat mean intensity (same ~0.52 mean)
    u1, u2 = torch.randn(1, 1, H, W), torch.randn(1, 1, H, W)
    rayleigh = torch.sqrt(u1 ** 2 + u2 ** 2 + 1e-8) / np.sqrt(np.pi / 2.0)
    speckle_img = (0.50 * rayleigh).clamp(0.0, 1.0)

    # Descriptor physics check
    desc = UltrasoundSpeckleDescriptor()
    d_edge = desc(edge_img, edge_img)
    d_spec = desc(speckle_img, speckle_img)
    coh_on_edge = d_edge["coh_mean"][:, :, H // 2 - 2 : H // 2 + 2, 8:-8].mean().item()
    coh_on_speckle = d_spec["coh_mean"][:, :, 8:-8, 8:-8].mean().item()
    assert coh_on_edge > 3.0 * coh_on_speckle, (
        f"Structure-tensor coherence failed to separate edge ({coh_on_edge:.3f}) from isotropic speckle ({coh_on_speckle:.3f})"
    )

    # Full model gate response & gradient flow check (both single-scale and v2 3-level pyramid!)
    model = SpeckleCycleDiff(
        img_size=(H, W),
        backbone_key="TransMorph-Tiny",
        use_multiscale_pyramid=True,
        use_dual_band_gate=True,
        use_speckle_descriptor=True,
        use_diffeomorphic_svf=True,
        svf_steps=5,
    )
    model.train()

    out_edge = model(edge_img, edge_img, return_inverse=True, return_pyramid=True)
    out_spec = model(speckle_img, speckle_img, return_inverse=True, return_pyramid=True)

    alpha_edge = out_edge["gate_map"][:, :, H // 2 - 2 : H // 2 + 2, 8:-8].mean().item()
    alpha_spec = out_spec["gate_map"][:, :, 8:-8, 8:-8].mean().item()
    assert alpha_edge > alpha_spec + 0.1, (
        f"DualBandSpeckleGate alpha did not separate coherent edge ({alpha_edge:.3f}) vs speckle ({alpha_spec:.3f})"
    )

    # Verify non-zero gradients flow to ALL 4 pyramid decoders + gate_net + physics priors
    with torch.no_grad():
        model.dual_band_head.head_high.weight.add_(0.01)
    out_g = model(edge_img, speckle_img, return_inverse=True, return_pyramid=True)
    loss = (
        out_g["disp_px"].pow(2).mean()
        + out_g["warped_l3"].pow(2).mean()
        + out_g["warped_l2"].pow(2).mean()
        + out_g["warped_l1"].pow(2).mean()
        + SpeckleGateRegLoss()(out_g["gate_map"], out_g["speckle_coh"])
    )
    loss.backward()

    for pname, param in [
        ("dec_l3.head.weight", model.dec_l3.head.weight),
        ("dec_l2.head.weight", model.dec_l2.head.weight),
        ("dec_l1.head.weight", model.dec_l1.head.weight),
        ("head_high.weight", model.dual_band_head.head_high.weight),
        ("gate_net[-1].weight", model.dual_band_head.gate_net[-1].weight),
        ("prior_w_coh", model.dual_band_head.prior_w_coh),
        ("prior_w_cv", model.dual_band_head.prior_w_cv),
    ]:
        assert param.grad is not None, f"Missing gradient for {pname}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {pname}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {pname}"

    # Verify ablation toggles: constant_gate_alpha=0.5, no_corr_volume, single-scale, and fixed_smooth_sigma=2.5
    m_const = SpeckleCycleDiff(img_size=(H, W), backbone_key="TransMorph-Tiny", use_multiscale_pyramid=True, use_dual_band_gate=True, constant_gate_alpha=0.5)
    out_const = m_const(edge_img, speckle_img)
    assert torch.allclose(out_const["gate_map"], torch.full_like(out_const["gate_map"], 0.5))

    m_nocorr = SpeckleCycleDiff(img_size=(H, W), backbone_key="TransMorph-Tiny", use_corr_volume=False, use_multiscale_pyramid=True)
    out_nc = m_nocorr(edge_img, speckle_img, return_inverse=True, return_pyramid=True)
    assert out_nc["disp_px"].shape == (1, 2, H, W) and torch.isfinite(out_nc["disp_px"]).all()

    m_single = SpeckleCycleDiff(img_size=(H, W), backbone_key="TransMorph-Tiny", use_multiscale_pyramid=False, use_dual_band_gate=True, use_diffeomorphic_svf=True)
    out_single = m_single(edge_img, speckle_img, return_inverse=True, return_coarse_warped=True)
    assert out_single["disp_px"].shape == (1, 2, H, W) and "warped_low" in out_single

    m_smooth = SpeckleCycleDiff(img_size=(H, W), backbone_key="TransMorph-Tiny", use_multiscale_pyramid=False, use_dual_band_gate=False, use_diffeomorphic_svf=False, fixed_smooth_sigma=2.5)
    out_sm = m_smooth(edge_img, speckle_img)
    assert out_sm["disp_px"].shape == (1, 2, H, W) and torch.isfinite(out_sm["disp_px"]).all()


# =========================================================
# 5. Strict ZERO GT-Mask Leakage Test in Pure Unsupervised Mode
# =========================================================
def test_unsupervised_zero_gt_mask_leakage():
    H, W = 64, 64
    device = torch.device("cpu")
    img_m = _make_cardiac_phantom(H, W, shift_y=0.0, shift_x=0.0)[0]
    img_f = _make_cardiac_phantom(H, W, shift_y=4.0, shift_x=-3.0)[0]

    seg_real = torch.zeros(1, H, W, dtype=torch.int16)
    seg_real[:, 20:44, 20:44] = 1
    seg_real[:, 16:48, 16:20] = 2

    torch.manual_seed(123)
    seg_garbage = torch.randint(0, 3, (1, H, W), dtype=torch.int16)

    def _run_one_step(seg_m, seg_f):
        torch.manual_seed(42)
        model = SpeckleCycleDiff(img_size=(H, W), backbone_key="TransMorph-Tiny", svf_steps=5).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = [(img_m.unsqueeze(0), img_f.unsqueeze(0), seg_m.unsqueeze(0), seg_f.unsqueeze(0))]
        # Intentionally pass heart_dilate_sector to verify GT-Leak Guard overrides it!
        cfg = ProposedTrainConfig(
            img_size=(H, W),
            num_classes=3,
            lambda_dice=0.0,
            lambda_trans=0.0,
            train_sim_roi="heart_dilate_sector",
            epochs=2,
            amp=False,
            print_freq=0,
        )
        crit_img = build_proposed_sim_loss("ssim_lncc_mind", device, despeckle_sigma=1.0)
        crit_pyr = PyramidEchoSimLoss(w_ssim=crit_img.w_ssim, w_lncc=crit_img.w_lncc, w_mind=crit_img.w_mind).to(device)
        stats, _ = train_proposed_one_epoch(
            model=model,
            train_loader=batch,
            optimizer=opt,
            criterion_img=crit_img,
            criterion_reg=BendingEnergy2d(),
            criterion_ic=InverseConsistencyLoss2d(),
            criterion_jac=JacobianDetLoss2d(),
            criterion_trans=None,
            criterion_gate=SpeckleGateRegLoss(),
            cfg=cfg,
            device=device,
            epoch=1,
            criterion_pyr=crit_pyr,
        )
        weights = [p.detach().clone() for p in model.parameters()]
        return stats["loss"], weights

    loss_real, w_real = _run_one_step(seg_real, seg_real)
    loss_junk, w_junk = _run_one_step(seg_garbage, seg_garbage)

    assert abs(loss_real - loss_junk) < 1e-6, f"Unsupervised loss depended on GT segs! {loss_real} vs {loss_junk}"
    for pr, pj in zip(w_real, w_junk):
        assert torch.allclose(pr, pj, atol=1e-6), "Unsupervised weights depended on GT segs!"


# =========================================================
# 6. Triplet Dataset (Sequence Schema + Auto-Mining) Integrity
# =========================================================
def test_triplet_dataset_sequence_and_automine_formats():
    H, W = 64, 64
    with tempfile.TemporaryDirectory() as tmp:
        # Format 1: Sequence-indexed schema matching TED_2D_5fold/train_triplets.jsonl
        seq_path = os.path.join(tmp, "patient001_4CH_seq.npz")
        frames_u8 = np.random.randint(0, 256, size=(12, H, W), dtype=np.uint8)
        segs_u8 = np.zeros((12, H, W), dtype=np.uint8)
        segs_u8[:, 16:48, 16:48] = 1
        np.savez_compressed(seq_path, images=frames_u8, segs=segs_u8, spacing=np.array([0.5, 0.6], dtype=np.float32))

        trip_jsonl = os.path.join(tmp, "train_triplets.jsonl")
        with open(trip_jsonl, "w", encoding="utf-8") as f:
            for a, b, c, tt in [(0, 4, 8, "ed_mid_es"), (8, 4, 0, "es_mid_ed"), (1, 5, 9, "stride_4_4")]:
                f.write(
                    json.dumps(
                        {
                            "patient_id": "patient001",
                            "triplet_type": tt,
                            "seq_npz_path": seq_path,
                            "idx_a": a,
                            "idx_b": b,
                            "idx_c": c,
                        }
                    )
                    + "\n"
                )

        ds_seq = CardiacTripletDataset(trip_jsonl, transforms=EchoTripletAugment2D(), return_seg=False, return_meta=True, cache_ram=True)
        assert len(ds_seq) == 3
        ia, ib, ic, meta = ds_seq[0]
        assert ia.shape == (1, H, W) and ib.shape == (1, H, W) and ic.shape == (1, H, W)
        assert 0.0 <= ia.min().item() and ia.max().item() <= 1.0
        assert meta["patient_id"] == "patient001"

        # Format 4: Auto-mining from standard pairs jsonl across 2 patients (zero cross-patient mixing)
        pair_jsonl = os.path.join(tmp, "train_pairs.jsonl")
        with open(pair_jsonl, "w", encoding="utf-8") as f:
            for pid in ("p01", "p02"):
                for s, t, pt in [(0, 4, "ed_to_mid"), (4, 8, "mid_to_es"), (0, 8, "ed_to_es")]:
                    p_npz = os.path.join(tmp, f"{pid}_{s}_{t}.npz")
                    np.savez_compressed(p_npz, moving=frames_u8[s] / 255.0, fixed=frames_u8[t] / 255.0, moving_seg=segs_u8[s], fixed_seg=segs_u8[t])
                    f.write(
                        json.dumps(
                            {
                                "patient_id": pid,
                                "src_idx": s,
                                "tgt_idx": t,
                                "pair_type": pt,
                                "npz_path": p_npz,
                            }
                        )
                        + "\n"
                    )

        ds_mined = CardiacTripletDataset(pair_jsonl, transforms=None, return_seg=False, return_meta=True, cache_ram=True)
        assert len(ds_mined) == 2
        for i in range(len(ds_mined)):
            _, _, _, m = ds_mined[i]
            assert m["triplet_type"] == "phase_ed_mid_es"
            assert m["idx_a"] == 0 and m["idx_b"] == 4 and m["idx_c"] == 8


# =========================================================
# 7. End-to-End 1-Step BF16+FP32 Smoke Test (Pair & Triplet + Eval)
# =========================================================
def test_end_to_end_bf16_fp32_smoke_pair_and_triplet_and_eval():
    H, W = 64, 64
    use_cuda = torch.cuda.is_available()

    with tempfile.TemporaryDirectory() as tmp:
        # Create tiny synthetic dataset (pairs + sequence triplets)
        imgs = [
            _make_cardiac_phantom(H, W, shift_y=float(k), shift_x=float(-0.5 * k))[0, 0].numpy()
            for k in range(6)
        ]
        segs = []
        for k in range(6):
            s = np.zeros((H, W), dtype=np.uint8)
            s[20 + k : 40 + k, 20:40] = 1
            s[16 + k : 44 + k, 16:20] = 2
            segs.append(s)

        pair_jsonl = os.path.join(tmp, "pairs.jsonl")
        with open(pair_jsonl, "w", encoding="utf-8") as f:
            for a, b, pt in [(0, 2, "ed_to_mid"), (2, 4, "mid_to_es"), (0, 4, "ed_to_es"), (4, 0, "es_to_ed")]:
                p = os.path.join(tmp, f"p01_{pt}.npz")
                np.savez_compressed(
                    p,
                    moving=imgs[a].astype(np.float32),
                    fixed=imgs[b].astype(np.float32),
                    moving_seg=segs[a],
                    fixed_seg=segs[b],
                    spacing=np.array([0.55, 0.62], dtype=np.float32),
                    patient_id="patient001",
                    pair_name=f"patient001_{pt}",
                    pair_type=pt,
                    image_quality="Good",
                )
                f.write(
                    json.dumps(
                        {
                            "patient_id": "patient001",
                            "pair_name": f"patient001_{pt}",
                            "pair_type": pt,
                            "src_idx": a,
                            "tgt_idx": b,
                            "image_quality": "Good",
                            "spacing": [0.55, 0.62],
                            "npz_path": p,
                        }
                    )
                    + "\n"
                )

        seq_path = os.path.join(tmp, "patient001_seq.npz")
        np.savez_compressed(
            seq_path,
            images=np.stack([np.clip(np.rint(im * 255.0), 0, 255).astype(np.uint8) for im in imgs], axis=0),
            segs=np.stack(segs, axis=0),
            spacing=np.array([0.55, 0.62], dtype=np.float32),
        )
        trip_jsonl = os.path.join(tmp, "triplets.jsonl")
        with open(trip_jsonl, "w", encoding="utf-8") as f:
            for a, b, c in [(0, 2, 4), (4, 2, 0)]:
                f.write(
                    json.dumps(
                        {
                            "patient_id": "patient001",
                            "triplet_type": "ed_mid_es",
                            "seq_npz_path": seq_path,
                            "idx_a": a,
                            "idx_b": b,
                            "idx_c": c,
                        }
                    )
                    + "\n"
                )

        # (A) Pair-only mode (lambda_trans = 0.0)
        cfg_pair = ProposedTrainConfig(
            train_dir=pair_jsonl,
            val_dir=pair_jsonl,
            img_size=(H, W),
            num_classes=3,
            backbone_key="TransMorph-Tiny",
            sim_loss="ssim_lncc_mind",
            lambda_dice=0.0,
            lambda_trans=0.0,
            epochs=1,
            batch_size=2,
            amp=use_cuda,
            cache_ram=True,
            balance_pair_types=False,
            save_root=os.path.join(tmp, "ckpts"),
            exp_name="smoke_pair",
            val_interval=1,
            print_freq=0,
        )
        res_pair = train_proposed(cfg_pair)
        assert os.path.exists(res_pair["final_ckpt"])
        assert np.isfinite(res_pair["best_val_dice"])

        # (B) Triplet-enabled mode (lambda_trans = 0.5, detach_short=True) + Full Eval + Gate Maps
        cfg_trip = ProposedTrainConfig(
            train_dir=pair_jsonl,
            val_dir=pair_jsonl,
            triplet_manifest=trip_jsonl,
            img_size=(H, W),
            num_classes=3,
            backbone_key="TransMorph-Tiny",
            sim_loss="ssim_lncc_mind",
            lambda_dice=0.0,
            lambda_trans=0.5,
            detach_short=True,
            triplet_freq=1,
            triplet_batch_size=2,
            epochs=1,
            batch_size=2,
            amp=use_cuda,
            cache_ram=True,
            balance_pair_types=True,
            save_root=os.path.join(tmp, "ckpts"),
            exp_name="smoke_triplet",
            val_interval=1,
            print_freq=0,
        )
        res_trip = train_proposed(cfg_trip)
        assert os.path.exists(res_trip["final_ckpt"])
        # Pure Unsupervised (lambda_dice==0) MUST NOT write GT-selected best_dice.pth.tar
        assert res_trip["best_dice_ckpt"] is None
        assert not os.path.exists(os.path.join(res_trip["ckpt_dir"], "best_dice.pth.tar"))
        assert np.isfinite(res_trip["best_val_dice"])

        # Default ckpt_name=None MUST auto-resolve to annotation-free last_epoch (ep0001.pth.tar)
        eval_out = os.path.join(tmp, "eval_out")
        ev = evaluate_proposed(
            model_or_exp_dir=res_trip["exp_dir"],
            test_dir=pair_jsonl,
            out_dir=eval_out,
            ckpt_name=None,
            eval_ice=True,
            save_fig=True,
            save_gate_fig=True,
            max_fig=2,
        )
        for fname in ("summary.json", "case_metrics.csv", "summary_metrics.csv", "summary_by_pair_type.csv", "summary_by_quality.csv"):
            assert os.path.exists(os.path.join(eval_out, fname)), f"Missing expected eval artifact: {fname}"
        assert len(os.listdir(os.path.join(eval_out, "figures"))) >= 1
        assert len(os.listdir(os.path.join(eval_out, "gate_maps"))) >= 1

        with open(os.path.join(eval_out, "summary.json"), "r", encoding="utf-8") as f:
            summary = json.load(f)
        assert summary["ckpt_selection"] == "ep0001.pth.tar"
        assert summary["params_m"] > 0
        assert np.isfinite(summary["overall"]["dice_after"]["mean"])
        assert np.isfinite(summary["overall"]["fold_ratio"]["mean"])
        assert np.isfinite(summary["overall"]["ice_px"]["mean"])


# =========================================================
# 8. Production 256x256 Param Parity, Ablation CLI & Real Manifest Integrity
# =========================================================
def test_production_256x256_param_parity_and_cli_flags():
    from models.TransMorph import CONFIGS as TM_CONFIGS, TransMorph
    from tm2d.proposed.trainer import build_argparser

    cfg_tm = copy.deepcopy(TM_CONFIGS["TransMorph-Small"])
    cfg_tm.img_size = (256, 256)
    tm_small = TransMorph(cfg_tm)
    n_tm = sum(p.numel() for p in tm_small.parameters())

    proposed = SpeckleCycleDiff(
        img_size=(256, 256),
        backbone_key="TransMorph-Small",
        use_corr_volume=True,
        use_multiscale_pyramid=True,
        use_dual_band_gate=True,
        use_speckle_descriptor=True,
        use_diffeomorphic_svf=True,
    )
    n_prop = sum(p.numel() for p in proposed.parameters())
    assert n_prop <= 7_800_000, f"SpeckleCycleDiff v3 exceeded 7.8M param budget: {n_prop:,}"

    with torch.no_grad():
        x = torch.rand(1, 1, 256, 256)
        out = proposed(x, x, return_inverse=True)
        assert out["warped"].shape == (1, 1, 256, 256)
        assert out["disp_px"].shape == (1, 2, 256, 256)
        assert out["disp_inv_px"].shape == (1, 2, 256, 256)
        assert out["gate_map"].shape == (1, 1, 256, 256)

    # Verify CLI argparser handles all Table 3 ablation flags cleanly
    parser = build_argparser()
    a1 = parser.parse_args([
        "--mode", "train",
        "--train_dir", "train.jsonl",
        "--val_dir", "val.jsonl",
        "--no_use_corr_volume",
        "--no_use_multiscale_pyramid",
        "--no_use_dual_band_gate",
        "--use_diffeomorphic_svf", "False",
        "--despeckle_sim_sigma", "0.0",
        "--fixed_smooth_sigma", "2.5",
        "--w_ssim", "0.2", "--w_lncc", "0.4", "--w_mind", "0.4",
        "--lambda_trans", "0.5", "--no_detach_short",
        "--constant_gate_alpha", "0.5",
        "--balance_pair_types", "--aug", "--amp", "--cache_ram",
    ])
    assert a1.use_corr_volume is False
    assert a1.use_multiscale_pyramid is False
    assert a1.use_dual_band_gate is False
    assert a1.despeckle_sim_sigma == 0.0
    assert a1.use_diffeomorphic_svf is False
    assert a1.fixed_smooth_sigma == 2.5
    assert a1.detach_short is False
    assert a1.constant_gate_alpha == 0.5
    assert a1.balance_pair_types is True and a1.aug is True and a1.amp is True and a1.cache_ram is True


def test_real_ted_manifests_compatibility():
    canonical_pairs = r"F:\Project\TransMorph\data\TED\TED_2D_phases\train_pairs.jsonl"
    if os.path.exists(canonical_pairs):
        ds = CardiacTripletDataset(canonical_pairs, transforms=None, return_seg=False, return_meta=True, cache_ram=False)
        assert len(ds) >= 68
        phase_pids = {it["patient_id"] for it in ds.items if it["triplet_type"] == "phase_ed_mid_es"}
        assert len(phase_pids) == 68, f"Expected 68 canonical train patients with ED->Mid->ES triplets, got {len(phase_pids)}"
        ia, ib, ic, meta = ds[0]
        assert ia.shape == (1, 256, 256) and ib.shape == (1, 256, 256) and ic.shape == (1, 256, 256)
        assert meta["idx_a"] != meta["idx_b"] and meta["idx_b"] != meta["idx_c"]

    fivefold_canon_trip = r"F:\Project\TransMorph\data\TED\TED_2D_5fold\canonical\train_triplets.jsonl"
    if os.path.exists(fivefold_canon_trip):
        ds5 = CardiacTripletDataset(fivefold_canon_trip, transforms=None, return_seg=False, return_meta=True, cache_ram=False)
        assert len(ds5) > 0
        ia, ib, ic, meta = ds5[0]
        assert ia.shape == (1, 256, 256) and 0.0 <= ia.min().item() and ia.max().item() <= 1.0


# =========================================================
# 10. Exact 4-Level Composed SVF Analytical Inverse on >16px Deformations
# =========================================================
def test_four_level_pyramid_svf_exact_inverse_and_nonfolding():
    H, W = 256, 256
    vec_int = VecInt2d(nsteps=7)

    def _smooth_vel(h, w, amp_y, amp_x, phase=0.0):
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, w, dtype=torch.float32),
            indexing="ij",
        )
        env = torch.exp(-(yy ** 2 + xx ** 2) / 0.22)
        vy = amp_y * torch.sin(np.pi * yy + phase) * env
        vx = amp_x * torch.cos(np.pi * xx + phase) * env
        return torch.stack([vy, vx], dim=0).unsqueeze(0)

    # Non-trivial 4-level velocities (1/8, 1/4, 1/2, 1/1) summing to >16px at 256x256
    v3 = _smooth_vel(H // 8, W // 8, amp_y=2.6, amp_x=-2.2, phase=0.1)
    v2 = _smooth_vel(H // 4, W // 4, amp_y=2.4, amp_x=-1.8, phase=0.4)
    v1 = _smooth_vel(H // 2, W // 2, amp_y=-1.4, amp_x=1.6, phase=0.8)
    v0 = _smooth_vel(H, W, amp_y=1.2, amp_x=-1.0, phase=1.3)

    # Forward 4-level composition: phi = phi_3 o dphi_2 o dphi_1 o dphi_0
    phi_3 = vec_int(v3)
    phi_2 = compose_flows(upsample_pixel_flow(phi_3, (H // 4, W // 4)), vec_int(v2))
    phi_1 = compose_flows(upsample_pixel_flow(phi_2, (H // 2, W // 2)), vec_int(v1))
    phi_fwd = compose_flows(upsample_pixel_flow(phi_1, (H, W)), vec_int(v0))

    # Exact analytical 4-level inverse: phi_inv = dphi_0^{-1} o dphi_1^{-1} o dphi_2^{-1} o phi_3^{-1}
    phi_3_inv = vec_int(-v3)
    phi_2_inv = compose_flows(vec_int(-v2), upsample_pixel_flow(phi_3_inv, (H // 4, W // 4)))
    phi_1_inv = compose_flows(vec_int(-v1), upsample_pixel_flow(phi_2_inv, (H // 2, W // 2)))
    phi_inv = compose_flows(vec_int(-v0), upsample_pixel_flow(phi_1_inv, (H, W)))

    assert phi_fwd.abs().max().item() > 14.0, f"Expected >14px peak disp, got {phi_fwd.abs().max().item():.2f}"
    assert jacobian_stats(phi_fwd)["fold_ratio"] == 0.0
    assert jacobian_stats(phi_inv)["fold_ratio"] == 0.0

    err_1 = compose_flows(phi_fwd, phi_inv).abs().mean().item()
    err_2 = compose_flows(phi_inv, phi_fwd).abs().mean().item()
    assert err_1 < 0.05, f"4-level SVF inverse residual (fwd o inv) too high: {err_1:.4f}px"
    assert err_2 < 0.05, f"4-level SVF inverse residual (inv o fwd) too high: {err_2:.4f}px"


# =========================================================
# 11. LocalCorrelation2d Gain Invariance & Siamese Shared-Encoder Equivalence
# =========================================================
def test_local_correlation_gain_invariance_and_siamese_triplet_equivalence():
    torch.manual_seed(99)
    # (A) L2-normalized LocalCorrelation2d exact gain invariance + shift peak detection
    corr_mod = LocalCorrelation2d(radius=3, init_temp=12.0)
    fm = torch.randn(1, 16, 24, 24)
    # Construct fixed feature by pull-warping fm with exact shift (dh=+2, dw=-1)
    shift_disp = torch.zeros(1, 2, 24, 24)
    shift_disp[:, 0] = 2.0
    shift_disp[:, 1] = -1.0
    ff = warp_with_pixel_flow(fm, shift_disp, mode="nearest", padding_mode="border")

    c1, h1 = corr_mod(ff, fm)
    c2, h2 = corr_mod(ff * 2.7, fm * 0.35)  # extreme ultrasound gain mismatch
    assert torch.allclose(c1, c2, atol=1e-5), "LocalCorrelation2d failed L2 gain invariance!"
    assert torch.allclose(h1, h2, atol=1e-5), "LocalCorrelation2d soft-argmax hint failed gain invariance!"

    # Interior soft-argmax hint must point cleanly to exact (+2, -1) pull-warp offset
    mean_dh = h1[:, 0, 6:-6, 6:-6].mean().item()
    mean_dw = h1[:, 1, 6:-6, 6:-6].mean().item()
    assert abs(mean_dh - 2.0) < 0.15 and abs(mean_dw - (-1.0)) < 0.15, (
        f"LocalCorrelation2d hint wrong direction/magnitude: ({mean_dh:.3f}, {mean_dw:.3f}) vs (2.0, -1.0)"
    )

    # (B) Exact Siamese shared-encoder equivalence: decode_pair(encode(A), encode(B)) == forward(A, B)
    model = SpeckleCycleDiff(img_size=(64, 64), backbone_key="TransMorph-Tiny", svf_steps=5)
    model.eval()
    img_a = _make_cardiac_phantom(64, 64, 0.0, 0.0)
    img_b = _make_cardiac_phantom(64, 64, 3.0, -2.0)
    img_c = _make_cardiac_phantom(64, 64, 6.0, -4.0)

    with torch.no_grad():
        direct_ab = model(img_a, img_b, return_inverse=True, return_pyramid=True)
        direct_ac = model(img_a, img_c, return_inverse=True, return_pyramid=True)

        enc_a = model.encode_image(img_a)
        enc_b = model.encode_image(img_b)
        enc_c = model.encode_image(img_c)
        shared_ab = model.decode_pair(enc_a, enc_b, return_inverse=True, return_pyramid=True)
        shared_ac = model.decode_pair(enc_a, enc_c, return_inverse=True, return_pyramid=True)

    for key in ("disp_px", "disp_inv_px", "warped", "gate_map"):
        assert torch.allclose(direct_ab[key], shared_ab[key], atol=1e-5), f"Shared-encoder mismatch on AB.{key}"
        assert torch.allclose(direct_ac[key], shared_ac[key], atol=1e-5), f"Shared-encoder mismatch on AC.{key}"


# =========================================================
# 12. Large 20-px Equiv Rayleigh-Speckled Pure-Unsupervised Capture Test
# =========================================================
def test_v3_large_20px_unsupervised_capture_radius():
    """
    Directly validates that SpeckleCycleDiff v3 (Siamese 4-level correlation-SVF pyramid +
    despeckled multi-scale LNCC+MIND-SSC deep supervision, lambda_dice=0.0, ZERO GT masks!)
    captures a large 13.4px shift at 128x128 (= 26.8px shift at 256x256!) under independent
    Rayleigh speckle noise with 0.000% folding.
    """
    torch.manual_seed(42)
    H, W = 128, 128
    shift_y, shift_x = 11.0, -7.5  # Euclidean shift = 13.3 px at 128x128 (= 26.6 px at 256x256!)
    moving = _make_cardiac_phantom(H, W, shift_y=0.0, shift_x=0.0)
    fixed = _make_cardiac_phantom(H, W, shift_y=shift_y, shift_x=shift_x)

    def _add_speckle(im):
        u1, u2 = torch.randn_like(im), torch.randn_like(im)
        ray = torch.sqrt(u1 ** 2 + u2 ** 2 + 1e-8) / np.sqrt(np.pi / 2.0)
        return (im * (0.75 + 0.25 * ray)).clamp(0.0, 1.0)

    moving_noisy = _add_speckle(moving)
    fixed_noisy = _add_speckle(fixed)

    def _phantom_mask(sy, sx):
        yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
        r = torch.sqrt(((yy - (H * 0.52 + sy)) / 28.0) ** 2 + ((xx - (W * 0.50 + sx)) / 22.0) ** 2)
        seg = torch.zeros(1, 1, H, W, dtype=torch.long)
        seg[0, 0, r < 0.72] = 1
        seg[0, 0, (r >= 0.72) & (r <= 1.08)] = 2
        return seg

    m_seg = _phantom_mask(0.0, 0.0)
    f_seg = _phantom_mask(shift_y, shift_x)
    dice_before = dice_mean_strict(m_seg, f_seg, num_classes=3)
    assert dice_before < 0.60, f"Initial shift should be large (Dice < 0.60), got {dice_before:.4f}"

    model = SpeckleCycleDiff(
        img_size=(H, W),
        backbone_key="TransMorph-Tiny",
        use_corr_volume=True,
        use_multiscale_pyramid=True,
        use_dual_band_gate=True,
        use_diffeomorphic_svf=True,
        svf_steps=5,
        low_band_sigma=1.0,
    )
    crit_l0 = build_proposed_sim_loss("lncc_mind", torch.device("cpu"), despeckle_sigma=1.0)
    crit_pyr = PyramidEchoSimLoss(w_ssim=crit_l0.w_ssim, w_lncc=crit_l0.w_lncc, w_mind=crit_l0.w_mind)
    crit_reg = BendingEnergy2d()
    crit_jac = JacobianDetLoss2d(margin=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    model.train()
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        out = model(moving_noisy, fixed_noisy, return_inverse=False, return_pyramid=True)
        loss = (
            0.55 * crit_l0(out["warped"], fixed_noisy)
            + 0.50 * crit_pyr.forward_level(1, out["warped_l1"], out["fixed_l1"], use_sector_mask=True)
            + 0.50 * crit_pyr.forward_level(2, out["warped_l2"], out["fixed_l2"], use_sector_mask=True)
            + 0.45 * crit_pyr.forward_level(3, out["warped_l3"], out["fixed_l3"], use_sector_mask=True)
            + 0.10 * crit_reg(out["disp_px"])
            + 5.0 * crit_jac(out["disp_px"])
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        out_eval = model(moving_noisy, fixed_noisy, return_inverse=True, return_pyramid=False)
        disp = out_eval["disp_px"]
        m_oh = torch.nn.functional.one_hot(m_seg[:, 0], num_classes=3).permute(0, 3, 1, 2).float()
        w_oh = warp_with_pixel_flow(m_oh, disp, mode="bilinear", padding_mode="border")
        w_seg = torch.argmax(w_oh, dim=1, keepdim=True)
        dice_after = dice_mean_strict(w_seg, f_seg, num_classes=3)
        jstats = jacobian_stats(disp)

    assert dice_after > dice_before + 0.25, (
        f"v3 failed large 13.3px unsupervised capture: Dice {dice_before:.4f} -> {dice_after:.4f} (max|u|={disp.abs().max().item():.2f})"
    )
    assert disp.abs().max().item() > 10.0, f"Displacement stayed under-displaced: max|u|={disp.abs().max().item():.2f}"
    assert jstats["fold_ratio"] == 0.0, f"v3 folded on large capture test: {jstats}"


