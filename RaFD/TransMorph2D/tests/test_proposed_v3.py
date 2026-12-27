"""Route B unit & mathematical verification tests for PhaseCycleDiff / SpeckleCycleDiff v3.1+.

Covers:
  1. Exact Lie-group diffeomorphic inverse (`post_smooth_disp=False` / vel-only vs `post_smooth_disp=True`)
     plus `ProposedRegistrationAdapter.forward_with_inverse` & `last_disp_inv_px`.
  2. Zero fallback speckle-descriptor overhead when `use_dual_band_gate=False`, graceful
     `save_gate_map_figure` with `speckle_coh=None`, and strict backward-compatible loading
     of archived v3 / v3.1 checkpoints.
  3. EMA shadow teacher (Xiao et al., ECCV 2026 comparison): exact `lerp_(p, 1 - decay)` math,
     frozen teacher params, verified EMA supervision of student `disp_ac`, and end-to-end training.
  4. Matched video-frame budget control (`triplet_mode="extra_pairs_only"`): pairwise-only
     unsupervised similarity (`trans_flow=trans_svf_ic=trans_loop=0.0`), zero GT-mask leakage,
     and causal gradient distinction vs `triplet_mode="transitive"`.
  5. Route B CLI flags (`--no_post_smooth_disp`, `--ema_teacher_decay`, `--triplet_mode`).
"""

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

# Ensure Disk Guard temp vars stay on F:\
for _k, _v in [
    ("TEMP", r"F:\tmp"),
    ("TMP", r"F:\tmp"),
    ("MPLCONFIGDIR", r"F:\tmp\mpl"),
    ("TORCH_HOME", r"F:\torch_cache"),
]:
    os.environ[_k] = _v
    Path(_v).mkdir(parents=True, exist_ok=True)

REPO_2D = Path(__file__).resolve().parents[1]
if str(REPO_2D) not in sys.path:
    sys.path.insert(0, str(REPO_2D))

from tm2d.data import CAMUSInferDataset
from tm2d.losses import BendingEnergy2d, InverseConsistencyLoss2d, JacobianDetLoss2d
from tm2d.metrics import jacobian_stats
from tm2d.proposed import (
    ProposedTrainConfig,
    PyramidEchoSimLoss,
    SpeckleCycleDiff,
    SpeckleGateRegLoss,
    TransitiveCycleLoss,
    build_proposed_adapter,
    build_proposed_sim_loss,
    compose_flows,
    train_proposed,
)
from tm2d.proposed.trainer import (
    _update_ema_model,
    build_argparser,
    save_gate_map_figure,
    train_proposed_one_epoch,
)
from tm2d.proposed.triplet_data import CardiacTripletDataset


def _make_synthetic_echo_frame(H: int, W: int, shift_y: float, shift_x: float, radius: float, seed: int):
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    cy = shift_y / (H / 2.0)
    cx = shift_x / (W / 2.0)
    r = np.sqrt(((yy - cy) / radius) ** 2 + ((xx - cx) / (radius * 0.78)) ** 2)
    sector = ((yy > -0.88) & (np.abs(xx) < 0.42 + 0.50 * (yy + 0.88))).astype(np.float32)

    img = np.full((H, W), 0.14, dtype=np.float32)
    myo = (r >= 0.65) & (r <= 1.0)
    lv = r < 0.65
    img[myo] = 0.72
    img[lv] = 0.09
    speckle = rng.gamma(shape=14.0, scale=1.0 / 14.0, size=(H, W)).astype(np.float32)
    img = np.clip(img * speckle * sector, 0.0, 1.0).astype(np.float32)

    seg = np.zeros((H, W), dtype=np.uint8)
    seg[lv] = 1
    seg[myo] = 2
    return img, seg


def _create_tiny_dataset(root: Path, H: int = 64, W: int = 64):
    """Create minimal synthetic TED-like pair + triplet manifests on F:\\tmp."""
    seq_dir = root / "seqs"
    seq_dir.mkdir(parents=True, exist_ok=True)
    pair_rows = []
    trip_rows = []

    for pid_idx in range(2):
        pid = f"patient{pid_idx + 1:03d}"
        frames, segs = [], []
        radii = [0.42, 0.36, 0.30, 0.35, 0.41]
        for fi, rad in enumerate(radii):
            im, sg = _make_synthetic_echo_frame(H, W, shift_y=fi * 0.8, shift_x=fi * 0.5, radius=rad, seed=100 * pid_idx + fi)
            frames.append((im * 255.0).round().astype(np.uint8))
            segs.append(sg)
        seq_npz = seq_dir / f"{pid}.npz"
        np.savez_compressed(seq_npz, images=np.stack(frames, axis=0), segs=np.stack(segs, axis=0))

        # Write 2 pairs per patient (ed_to_es, ed_to_mid)
        for ptype, i0, i1 in [("ed_to_es", 0, 2), ("ed_to_mid", 0, 1)]:
            pair_npz = root / f"{pid}_{ptype}.npz"
            np.savez_compressed(
                pair_npz,
                moving=frames[i0].astype(np.float32) / 255.0,
                fixed=frames[i1].astype(np.float32) / 255.0,
                moving_seg=segs[i0],
                fixed_seg=segs[i1],
                spacing=np.array([0.5, 0.5], dtype=np.float32),
            )
            pair_rows.append({
                "patient_id": pid,
                "pair_name": f"{pid}_{ptype}",
                "pair_type": ptype,
                "npz_path": str(pair_npz),
            })

        trip_rows.append({
            "patient_id": pid,
            "triplet_type": "ed_mid_es",
            "seq_npz_path": str(seq_npz),
            "idx_a": 0,
            "idx_b": 1,
            "idx_c": 2,
        })

    pairs_jsonl = root / "pairs.jsonl"
    trips_jsonl = root / "triplets.jsonl"
    with open(pairs_jsonl, "w", encoding="utf-8") as f:
        for r in pair_rows:
            f.write(json.dumps(r) + "\n")
    with open(trips_jsonl, "w", encoding="utf-8") as f:
        for r in trip_rows:
            f.write(json.dumps(r) + "\n")
    return str(pairs_jsonl), str(trips_jsonl)


def test_vel_only_post_smooth_disp_false_exact_lie_group_inverse():
    """
    Verify `post_smooth_disp=False` applies `fixed_smooth_sigma` ONLY to `v0_eff` prior to
    SVF integration (never post-smoothing `disp_px`), dramatically reducing the analytical
    Lie-group inverse residual ||phi o phi_inv||_2 vs `post_smooth_disp=True`.
    """
    torch.manual_seed(7)
    H, W = 64, 64
    common_kwargs = dict(
        img_size=(H, W),
        backbone_key="TransMorph-Tiny",
        use_corr_volume=True,
        use_multiscale_pyramid=True,
        use_dual_band_gate=False,
        use_diffeomorphic_svf=True,
        svf_steps=7,
        fixed_smooth_sigma=2.5,
    )
    m_post = SpeckleCycleDiff(post_smooth_disp=True, **common_kwargs).eval()
    m_vel = SpeckleCycleDiff(post_smooth_disp=False, **common_kwargs).eval()

    # Give decoder heads realistic smooth non-trivial displacements (~3-5 px on 64x64)
    with torch.no_grad():
        for name, p in m_post.named_parameters():
            if any(k in name for k in ("dec_l2.head", "dec_l1.head", "single_head")):
                if "weight" in name:
                    p.normal_(0.0, 0.03)
                elif "bias" in name:
                    p.zero_()
        m_vel.load_state_dict(m_post.state_dict())

    im0, _ = _make_synthetic_echo_frame(H, W, shift_y=0.0, shift_x=0.0, radius=0.42, seed=1)
    im1, _ = _make_synthetic_echo_frame(H, W, shift_y=3.5, shift_x=-2.5, radius=0.31, seed=2)
    moving = torch.from_numpy(im0)[None, None]
    fixed = torch.from_numpy(im1)[None, None]

    with torch.no_grad():
        out_post = m_post(moving, fixed, return_inverse=True)
        out_vel = m_vel(moving, fixed, return_inverse=True)

    # Exact algebraic identities:
    # 1) post_smooth_disp=True post-smooths the composed field: disp_post == G_2.5(disp_vel)
    # 2) Both share identical velocity-smoothed analytical inverse: disp_inv_post == disp_inv_vel
    # 3) vel_only satisfies exact Lie-group composition: disp_vel == phi_1_up0 o VecInt(v0_eff)
    assert torch.allclose(out_post["disp_px"], m_post.fixed_smoother(out_vel["disp_px"]), atol=1e-6)
    assert torch.allclose(out_post["disp_inv_px"], out_vel["disp_inv_px"], atol=1e-6)
    expected_vel_disp = compose_flows(out_vel["v_low"], m_vel._integrate(out_vel["v_l0"]))
    assert torch.allclose(out_vel["disp_px"], expected_vel_disp, atol=1e-6)

    # Confirm non-trivial deformation amplitude and zero folding
    peak_disp = float(out_vel["disp_px"].norm(dim=1).max().item())
    assert peak_disp > 1.5, f"Expected non-trivial displacement (>1.5px), got {peak_disp:.4f}px"
    jstats_vel = jacobian_stats(out_vel["disp_px"])
    assert jstats_vel["fold_ratio"] == 0.0, f"Expected 0% fold for vel-only SVF, got {jstats_vel['fold_ratio']}"

    # Measure analytical Lie-group inverse residuals in interior [8:-8, 8:-8] (avoiding border clamp)
    def _inv_l2(disp, disp_inv):
        c_fwd = compose_flows(disp, disp_inv)[:, :, 8:-8, 8:-8].norm(dim=1).mean().item()
        c_bwd = compose_flows(disp_inv, disp)[:, :, 8:-8, 8:-8].norm(dim=1).mean().item()
        return 0.5 * (c_fwd + c_bwd)

    err_post = _inv_l2(out_post["disp_px"], out_post["disp_inv_px"])
    err_vel = _inv_l2(out_vel["disp_px"], out_vel["disp_inv_px"])

    assert err_vel < 0.08, f"vel_only exact Lie-group inverse residual too large: {err_vel:.5f}px"
    assert err_vel < 0.45 * err_post, (
        f"Expected vel_only inverse residual ({err_vel:.5f}px) << post_smooth residual ({err_post:.5f}px)"
    )

    # Verify build_proposed_adapter(post_smooth_disp=False) & ProposedRegistrationAdapter.forward_with_inverse
    adapter = build_proposed_adapter(
        img_size=(H, W),
        device=torch.device("cpu"),
        return_inverse=False,
        post_smooth_disp=False,
        **{k: v for k, v in common_kwargs.items() if k != "img_size"},
    )
    adapter.model.load_state_dict(m_vel.state_dict())
    adapter.model.eval()
    assert adapter.model.post_smooth_disp is False

    with torch.no_grad():
        res_no_inv = adapter.forward(moving, fixed)
        assert adapter.last_disp_inv_px is None
        res_with_inv = adapter.forward_with_inverse(moving, fixed)
        assert adapter.last_disp_inv_px is not None
        assert res_with_inv.aux["disp_inv_px"] is not None
        assert adapter.last_disp_inv_px.dtype == torch.float32
        assert adapter.last_disp_inv_px.shape == (1, 2, H, W)
        assert torch.allclose(adapter.last_disp_inv_px, out_vel["disp_inv_px"], atol=1e-6)
        assert torch.allclose(res_with_inv.disp_px, out_vel["disp_px"], atol=1e-6)


def test_ungated_v31_skips_fallback_descriptor_and_loads_existing_checkpoints():
    """
    Verify ungated v3.1 (`use_dual_band_gate=False`) skips `fallback_descriptor` by default,
    `save_gate_map_figure` handles `speckle_coh=None`, and archived v3/v3.1 checkpoints load strictly.
    """
    H, W = 64, 64
    m = SpeckleCycleDiff(
        img_size=(H, W),
        backbone_key="TransMorph-Tiny",
        use_dual_band_gate=False,
        fixed_smooth_sigma=2.5,
        post_smooth_disp=False,
    )
    assert m.compute_fallback_descriptor is False

    def _boom(*args, **kwargs):
        raise AssertionError("fallback_descriptor must NOT be called when compute_fallback_descriptor=False")

    m.fallback_descriptor.forward = _boom  # type: ignore[method-assign]

    x = torch.rand(1, 1, H, W)
    y = torch.rand(1, 1, H, W)

    # Both train and eval modes must skip fallback_descriptor
    m.train()
    out_tr = m(x, y, return_inverse=False)
    assert out_tr["speckle_coh"] is None and out_tr["speckle_cv"] is None
    assert torch.all(out_tr["gate_map"] == 1.0)

    m.eval()
    with torch.no_grad():
        out_ev = m(x, y, return_inverse=True)
    assert out_ev["speckle_coh"] is None and out_ev["speckle_cv"] is None

    # save_gate_map_figure must handle speckle_coh=None gracefully
    with tempfile.TemporaryDirectory(dir=r"F:\tmp") as td:
        fig_path = os.path.join(td, "ungated_gate.png")
        save_gate_map_figure(
            save_path=fig_path,
            moving=x,
            fixed=y,
            out_aux=out_ev,
            warped=out_ev["warped"],
            case_name="ungated_smoke",
        )
        assert os.path.isfile(fig_path) and os.path.getsize(fig_path) > 1000

    # Opt-in compute_fallback_descriptor=True still works
    m_opt = SpeckleCycleDiff(
        img_size=(H, W),
        backbone_key="TransMorph-Tiny",
        use_dual_band_gate=False,
        compute_fallback_descriptor=True,
    ).eval()
    with torch.no_grad():
        out_opt = m_opt(x, y, return_inverse=False)
    assert out_opt["speckle_coh"] is not None and out_opt["speckle_coh"].shape == (1, 1, H, W)

    # Backward compatibility with archived real flagship checkpoints on disk (if present)
    ckpt_candidates = [
        REPO_2D / "paper_benchmark/results_registry/s1_proposed_v3_unsup/checkpoints/ep0020.pth.tar",
        REPO_2D / "paper_benchmark/results_registry/t2_w07_proposed_v31_weak/checkpoints/best_dice.pth.tar",
    ]
    for ckpt_p in ckpt_candidates:
        if ckpt_p.is_file():
            ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            mkw = dict(ck.get("model_kwargs", {}))
            img_sz = tuple(ck.get("img_size", [256, 256]))
            ad = build_proposed_adapter(img_size=img_sz, device=torch.device("cpu"), return_inverse=False, **mkw)
            ad.model.load_state_dict(ck["state_dict"], strict=True)
            assert ad.model.post_smooth_disp is True  # legacy default preserved!
            ad.model.eval()
            with torch.no_grad():
                r = ad.forward_with_inverse(
                    torch.rand(1, 1, img_sz[0], img_sz[1]),
                    torch.rand(1, 1, img_sz[0], img_sz[1]),
                )
            assert r.disp_px.dtype == torch.float32 and torch.isfinite(r.disp_px).all()
            assert ad.last_disp_inv_px is not None and torch.isfinite(ad.last_disp_inv_px).all()


def test_ema_teacher_update_and_distillation_step():
    """
    Verify EMA teacher:
      (a) Exact `p_ema.lerp_(p_stu, 1 - decay)` update arithmetic.
      (b) Frozen EMA teacher (`requires_grad=False`, `grad=None`) genuinely supervises
          student `disp_ac` via `phi_AB^ema o phi_BC^ema`.
      (c) End-to-end 1-epoch `train_proposed` with `ema_teacher_decay=0.99` and `post_smooth_disp=False`.
    """
    torch.manual_seed(11)
    H, W = 64, 64
    stu = SpeckleCycleDiff(
        img_size=(H, W),
        backbone_key="TransMorph-Tiny",
        use_dual_band_gate=False,
        fixed_smooth_sigma=2.5,
        post_smooth_disp=False,
    )
    ema = copy.deepcopy(stu)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    # (a) Exact lerp test
    with torch.no_grad():
        p0_ema = [p.clone() for p in ema.parameters()]
        for p in stu.parameters():
            p.add_(1.0)
        p0_stu = [p.clone() for p in stu.parameters()]
    _update_ema_model(ema, stu, decay=0.99)
    for pe, pe0, ps in zip(ema.parameters(), p0_ema, p0_stu):
        expected = 0.99 * pe0 + 0.01 * ps
        assert torch.allclose(pe, expected, atol=1e-6), "EMA lerp mismatch"

    # (b) Verify EMA teacher outputs directly affect student gradients in triplet step
    with tempfile.TemporaryDirectory(dir=r"F:\tmp") as td:
        root = Path(td)
        pairs_jsonl, trips_jsonl = _create_tiny_dataset(root, H=H, W=W)

        ds_pair = CAMUSInferDataset(pairs_jsonl, transforms=None, return_meta=False, cache_ram=True)
        ds_trip = CardiacTripletDataset(trips_jsonl, transforms=None, return_seg=False, return_meta=False, cache_ram=True)
        pair_loader = DataLoader(ds_pair, batch_size=2, shuffle=False)
        trip_loader = DataLoader(ds_trip, batch_size=2, shuffle=False)

        device = torch.device("cpu")
        cfg = ProposedTrainConfig(
            train_dir=pairs_jsonl,
            val_dir=pairs_jsonl,
            triplet_manifest=trips_jsonl,
            img_size=(H, W),
            num_classes=3,
            aug=False,
            backbone_key="TransMorph-Tiny",
            use_dual_band_gate=False,
            fixed_smooth_sigma=2.5,
            post_smooth_disp=False,
            lambda_dice=0.0,
            lambda_trans=0.5,
            triplet_mode="transitive",
            ema_teacher_decay=0.99,
            triplet_freq=1,
            epochs=1,
            batch_size=2,
            triplet_batch_size=2,
            amp=False,
            print_freq=0,
        )

        # Build two identical students with two distinct EMA teachers -> student weights after 1 epoch must differ!
        def _run_one_step(perturb_ema: float):
            torch.manual_seed(42)
            s = SpeckleCycleDiff(img_size=(H, W), **cfg.model_kwargs()).to(device)
            t = copy.deepcopy(s).to(device)
            t.eval()
            for p in t.parameters():
                p.requires_grad_(False)
            if perturb_ema != 0.0:
                with torch.no_grad():
                    for n, p in t.named_parameters():
                        if "head" in n:
                            p.add_(perturb_ema)
            opt = torch.optim.AdamW(s.parameters(), lr=1e-3)
            c_img = build_proposed_sim_loss(cfg.sim_loss, device=device, despeckle_sigma=cfg.despeckle_sim_sigma)
            c_pyr = PyramidEchoSimLoss(c_img.w_ssim, c_img.w_lncc, c_img.w_mind).to(device)
            c_reg = BendingEnergy2d().to(device)
            c_ic = InverseConsistencyLoss2d().to(device)
            c_jac = JacobianDetLoss2d(margin=0.1).to(device)
            c_trans = TransitiveCycleLoss(
                w_flow=cfg.w_trans_flow, w_img=cfg.w_trans_img,
                w_svf_cycle=cfg.w_trans_svf_ic, w_loop=cfg.w_trans_loop,
                detach_short=True, use_sector_mask=True,
            ).to(device)
            t_before = [p.clone() for p in t.parameters()]
            s_before = [p.clone() for p in s.parameters()]
            stats, _ = train_proposed_one_epoch(
                model=s, train_loader=pair_loader, optimizer=opt,
                criterion_img=c_img, criterion_reg=c_reg, criterion_ic=c_ic, criterion_jac=c_jac,
                criterion_trans=c_trans, criterion_gate=SpeckleGateRegLoss().to(device),
                cfg=cfg, device=device, epoch=1,
                triplet_loader=trip_loader, criterion_pyr=c_pyr, ema_model=t,
            )
            # EMA teacher must stay frozen with no grad and smoothly lag student updates
            assert all(p.grad is None for p in t.parameters())
            ema_delta = sum((p - p0).abs().sum().item() for p, p0 in zip(t.parameters(), t_before))
            stu_delta = sum((p - p0).abs().sum().item() for p, p0 in zip(s.parameters(), s_before))
            assert ema_delta > 0.0 and stu_delta > 0.0
            assert ema_delta < stu_delta, f"EMA delta ({ema_delta}) should lag student delta ({stu_delta})"
            return s, stats

        stu_a, stats_a = _run_one_step(0.0)
        stu_b, stats_b = _run_one_step(0.25)
        assert stats_a["trans_flow"] >= 0.0 and stats_b["trans_flow"] > stats_a["trans_flow"]
        weight_diff = sum((pa - pb).abs().sum().item() for pa, pb in zip(stu_a.parameters(), stu_b.parameters()))
        assert weight_diff > 1e-4, "Different EMA teacher must produce different student updates!"

        # (c) End-to-end train_proposed smoke with EMA + vel_only
        cfg_e2e = ProposedTrainConfig(
            train_dir=pairs_jsonl,
            val_dir=pairs_jsonl,
            triplet_manifest=trips_jsonl,
            img_size=(H, W),
            num_classes=3,
            aug=False,
            balance_pair_types=False,
            balance_triplet_types=False,
            backbone_key="TransMorph-Tiny",
            use_dual_band_gate=False,
            fixed_smooth_sigma=2.5,
            post_smooth_disp=False,
            lambda_dice=0.0,
            lambda_trans=0.5,
            triplet_mode="transitive",
            ema_teacher_decay=0.99,
            triplet_freq=1,
            epochs=1,
            batch_size=2,
            triplet_batch_size=2,
            amp=False,
            val_interval=1,
            print_freq=0,
            exp_name="smoke_ema_vel_only",
            save_root=str(root / "ckpts"),
        )
        res = train_proposed(cfg_e2e)
        ckpt = torch.load(res["final_ckpt"], map_location="cpu", weights_only=False)
        assert ckpt["model_kwargs"]["post_smooth_disp"] is False
        assert ckpt["args"]["ema_teacher_decay"] == pytest.approx(0.99)
        assert not np.isnan(res["best_val_dice"])


def test_matched_frame_budget_extra_pairs_only_control():
    """
    Verify `triplet_mode="extra_pairs_only"` control:
      1. Consumes exact same triplet batches with pairwise-only unsupervised image similarity
         (`trans_flow == 0.0`, `trans_svf_ic == 0.0`, `trans_loop == 0.0`, `trans_img > 0.0`).
      2. Works with `criterion_trans=None` (zero flow distillation / composed-path / loop terms).
      3. Bitwise zero GT-mask leakage when `lambda_dice == 0.0`.
      4. Distinct student update from `triplet_mode="transitive"` on identical seed & data.
    """
    H, W = 64, 64
    with tempfile.TemporaryDirectory(dir=r"F:\tmp") as td:
        root = Path(td)
        pairs_jsonl, trips_jsonl = _create_tiny_dataset(root, H=H, W=W)

        # Create second pair manifest with corrupted GT masks to test bitwise zero GT leakage
        corrupt_rows = []
        with open(pairs_jsonl, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                d = dict(np.load(row["npz_path"]))
                rng = np.random.default_rng(999 + i)
                d["moving_seg"] = rng.integers(0, 3, size=d["moving_seg"].shape, dtype=np.uint8)
                d["fixed_seg"] = rng.integers(0, 3, size=d["fixed_seg"].shape, dtype=np.uint8)
                cp = root / f"corrupt_{i}.npz"
                np.savez_compressed(cp, **d)
                row["npz_path"] = str(cp)
                corrupt_rows.append(row)
        corrupt_jsonl = str(root / "pairs_corrupt.jsonl")
        with open(corrupt_jsonl, "w", encoding="utf-8") as f:
            for r in corrupt_rows:
                f.write(json.dumps(r) + "\n")

        device = torch.device("cpu")

        def _run_mode(p_jsonl: str, t_mode: str, pass_crit_trans: bool = True):
            torch.manual_seed(123)
            ds_p = CAMUSInferDataset(p_jsonl, transforms=None, return_meta=False, cache_ram=True)
            ds_t = CardiacTripletDataset(trips_jsonl, transforms=None, return_seg=False, return_meta=False, cache_ram=True)
            p_loader = DataLoader(ds_p, batch_size=2, shuffle=False)
            t_loader = DataLoader(ds_t, batch_size=2, shuffle=False)

            cfg = ProposedTrainConfig(
                train_dir=p_jsonl,
                val_dir=p_jsonl,
                triplet_manifest=trips_jsonl,
                img_size=(H, W),
                num_classes=3,
                aug=False,
                backbone_key="TransMorph-Tiny",
                use_dual_band_gate=False,
                fixed_smooth_sigma=2.5,
                post_smooth_disp=False,
                lambda_dice=0.0,
                train_sim_roi="heart_dilate_sector",  # must be coerced to 'sector' by GT-Leak Guard!
                lambda_trans=0.5,
                triplet_mode=t_mode,
                triplet_freq=1,
                epochs=1,
                batch_size=2,
                triplet_batch_size=2,
                amp=False,
                print_freq=0,
            )
            model = SpeckleCycleDiff(img_size=(H, W), **cfg.model_kwargs()).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
            c_img = build_proposed_sim_loss(cfg.sim_loss, device=device, despeckle_sigma=cfg.despeckle_sim_sigma)
            c_pyr = PyramidEchoSimLoss(c_img.w_ssim, c_img.w_lncc, c_img.w_mind).to(device)
            c_trans = (
                TransitiveCycleLoss(
                    w_flow=cfg.w_trans_flow, w_img=cfg.w_trans_img,
                    w_svf_cycle=cfg.w_trans_svf_ic, w_loop=cfg.w_trans_loop,
                    detach_short=True, use_sector_mask=True,
                ).to(device)
                if pass_crit_trans
                else None
            )
            stats, _ = train_proposed_one_epoch(
                model=model, train_loader=p_loader, optimizer=opt,
                criterion_img=c_img, criterion_reg=BendingEnergy2d().to(device),
                criterion_ic=InverseConsistencyLoss2d().to(device),
                criterion_jac=JacobianDetLoss2d(margin=0.1).to(device),
                criterion_trans=c_trans, criterion_gate=SpeckleGateRegLoss().to(device),
                cfg=cfg, device=device, epoch=1,
                triplet_loader=t_loader, criterion_pyr=c_pyr,
            )
            return model, stats

        m_ep_clean, st_ep_clean = _run_mode(pairs_jsonl, "extra_pairs_only", pass_crit_trans=False)
        m_ep_corrupt, st_ep_corrupt = _run_mode(corrupt_jsonl, "extra_pairs_only", pass_crit_trans=False)
        m_trans, st_trans = _run_mode(pairs_jsonl, "transitive", pass_crit_trans=True)

        # Pairwise-only control invariants (w_trans_img=0.50 parity with TransitiveCycleLoss)
        assert st_ep_clean["trans_flow"] == 0.0
        assert st_ep_clean["trans_svf_ic"] == 0.0
        assert st_ep_clean["trans_loop"] == 0.0
        assert st_ep_clean["trans_img"] > 0.0
        assert st_ep_clean["trans_loss"] == pytest.approx(0.50 * st_ep_clean["trans_img"], abs=1e-7)

        # Bitwise zero GT-mask leakage
        assert st_ep_clean["loss"] == pytest.approx(st_ep_corrupt["loss"], abs=0.0)
        for p1, p2 in zip(m_ep_clean.parameters(), m_ep_corrupt.parameters()):
            assert torch.equal(p1, p2), "GT mask leaked into extra_pairs_only unsupervised training!"

        # Causal distinction from transitive mode
        diff_vs_trans = sum((p1 - p2).abs().sum().item() for p1, p2 in zip(m_ep_clean.parameters(), m_trans.parameters()))
        assert diff_vs_trans > 1e-4, "extra_pairs_only must differ causally from transitive mode"


def test_route_b_cli_flags_parsing():
    """Verify Route B CLI flags (`--no_post_smooth_disp`, `--ema_teacher_decay`, `--triplet_mode`)."""
    parser = build_argparser()

    defaults = parser.parse_args([])
    assert defaults.post_smooth_disp is True
    assert defaults.ema_teacher_decay == 0.0
    assert defaults.triplet_mode == "transitive"

    parsed = parser.parse_args([
        "--no_use_dual_band_gate",
        "--fixed_smooth_sigma", "2.5",
        "--no_post_smooth_disp",
        "--ema_teacher_decay", "0.99",
        "--triplet_mode", "extra_pairs_only",
    ])
    assert parsed.use_dual_band_gate is False
    assert parsed.fixed_smooth_sigma == pytest.approx(2.5)
    assert parsed.post_smooth_disp is False
    assert parsed.ema_teacher_decay == pytest.approx(0.99)
    assert parsed.triplet_mode == "extra_pairs_only"

    with pytest.raises(SystemExit):
        parser.parse_args(["--triplet_mode", "invalid_mode"])


def test_no_svf_triplet_uses_real_reverse_ca_and_disables_svf_cycle():
    """
    Verify Fix 2 (#100): when `use_diffeomorphic_svf=False`:
      1. `decode_pair` is NEVER invoked with `return_inverse=True` (never uses `-v` as fake inverse).
      2. A real reverse forward pass `C -> A` is decoded for `w_loop > 0`, producing real `trans_loop`.
      3. `w_svf_cycle` is strictly disabled (`trans_svf_ic == 0.0`) even if `criterion_trans` was
         constructed with `w_svf_cycle=0.10`.
      4. Full `train_proposed` with `use_diffeomorphic_svf=False` runs cleanly with zero NaNs.
    """
    H, W = 64, 64
    with tempfile.TemporaryDirectory(dir=r"F:\tmp") as td:
        root = Path(td)
        pairs_jsonl, trips_jsonl = _create_tiny_dataset(root, H=H, W=W)

        ds_p = CAMUSInferDataset(pairs_jsonl, transforms=None, return_meta=False, cache_ram=True)
        ds_t = CardiacTripletDataset(trips_jsonl, transforms=None, return_seg=False, return_meta=False, cache_ram=True)
        p_loader = DataLoader(ds_p, batch_size=2, shuffle=False)
        t_loader = DataLoader(ds_t, batch_size=2, shuffle=False)

        device = torch.device("cpu")
        cfg = ProposedTrainConfig(
            train_dir=pairs_jsonl,
            val_dir=pairs_jsonl,
            triplet_manifest=trips_jsonl,
            img_size=(H, W),
            num_classes=3,
            aug=False,
            backbone_key="TransMorph-Tiny",
            use_dual_band_gate=False,
            use_diffeomorphic_svf=False,
            fixed_smooth_sigma=2.5,
            post_smooth_disp=True,
            lambda_dice=0.0,
            lambda_trans=0.5,
            w_trans_svf_ic=0.10,
            w_trans_loop=0.10,
            triplet_mode="transitive",
            triplet_freq=1,
            epochs=1,
            batch_size=2,
            triplet_batch_size=2,
            amp=False,
            print_freq=0,
        )
        torch.manual_seed(9)
        model = SpeckleCycleDiff(img_size=(H, W), **cfg.model_kwargs()).to(device)
        # Non-trivial head weights so real C->A loop residual is strictly positive
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "head" in n and "weight" in n:
                    p.normal_(0.0, 0.02)

        # Spy on decode_pair to verify zero `return_inverse=True` calls AND real 4th C->A pass
        call_log = []
        orig_decode = model.decode_pair

        def _spy_decode(enc_m, enc_f, return_inverse=True, return_coarse_warped=False, return_pyramid=False):
            call_log.append({
                "return_inverse": bool(return_inverse),
                "return_pyramid": bool(return_pyramid),
                "m_id": id(enc_m),
                "f_id": id(enc_f),
            })
            return orig_decode(
                enc_m, enc_f,
                return_inverse=return_inverse,
                return_coarse_warped=return_coarse_warped,
                return_pyramid=return_pyramid,
            )

        model.decode_pair = _spy_decode  # type: ignore[method-assign]

        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        c_img = build_proposed_sim_loss(cfg.sim_loss, device=device, despeckle_sigma=cfg.despeckle_sim_sigma)
        c_pyr = PyramidEchoSimLoss(c_img.w_ssim, c_img.w_lncc, c_img.w_mind).to(device)
        # Deliberately pass w_svf_cycle=0.10 to verify trainer strictly overrides it to 0.0 for No-SVF!
        c_trans = TransitiveCycleLoss(
            w_flow=cfg.w_trans_flow, w_img=cfg.w_trans_img,
            w_svf_cycle=0.10, w_loop=0.10, detach_short=True, use_sector_mask=True,
        ).to(device)

        stats, _ = train_proposed_one_epoch(
            model=model, train_loader=p_loader, optimizer=opt,
            criterion_img=c_img, criterion_reg=BendingEnergy2d().to(device),
            criterion_ic=InverseConsistencyLoss2d().to(device),
            criterion_jac=JacobianDetLoss2d(margin=0.1).to(device),
            criterion_trans=c_trans, criterion_gate=SpeckleGateRegLoss().to(device),
            cfg=cfg, device=device, epoch=1,
            triplet_loader=t_loader, criterion_pyr=c_pyr,
        )

        # 1) Never invoked with return_inverse=True
        assert len(call_log) == 12, f"Expected 2 batches * (2 pair + 4 triplet) = 12 decode calls, got {len(call_log)}"
        assert all(not c["return_inverse"] for c in call_log), "No-SVF must NEVER request return_inverse=True!"
        # Verify 4th triplet call in batch 1 is exact reverse (enc_c, enc_a) matching 3rd call (enc_a, enc_c)
        trip_calls_b1 = call_log[2:6]
        assert trip_calls_b1[3]["m_id"] == trip_calls_b1[2]["f_id"]
        assert trip_calls_b1[3]["f_id"] == trip_calls_b1[2]["m_id"]

        # 2) w_svf_cycle disabled (trans_svf_ic == 0.0) & original criterion attribute restored cleanly
        assert stats["trans_svf_ic"] == 0.0
        assert stats["trans_loop"] > 0.0
        assert c_trans.w_svf_cycle == pytest.approx(0.10)

        # 3) End-to-end train_proposed smoke with use_diffeomorphic_svf=False
        cfg_e2e = ProposedTrainConfig(
            train_dir=pairs_jsonl,
            val_dir=pairs_jsonl,
            triplet_manifest=trips_jsonl,
            img_size=(H, W),
            num_classes=3,
            aug=False,
            balance_pair_types=False,
            balance_triplet_types=False,
            backbone_key="TransMorph-Tiny",
            use_dual_band_gate=False,
            use_diffeomorphic_svf=False,
            fixed_smooth_sigma=2.5,
            post_smooth_disp=True,
            lambda_dice=0.0,
            lambda_trans=0.5,
            triplet_mode="transitive",
            triplet_freq=1,
            epochs=1,
            batch_size=2,
            triplet_batch_size=2,
            amp=False,
            val_interval=1,
            print_freq=0,
            exp_name="smoke_nosvf_loop",
            save_root=str(root / "ckpts"),
        )
        res = train_proposed(cfg_e2e)
        assert not np.isnan(res["best_val_dice"])

