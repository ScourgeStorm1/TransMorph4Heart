import ast
import os
import sys
import copy
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader

TM2D_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(TM2D_DIR, "..", ".."))
if TM2D_DIR not in sys.path:
    sys.path.insert(0, TM2D_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import utils
import losses
import metrics
from data.datasets import CAMUSInferDataset, EchoAugment2D
from models import TransMorph as TM
from models import TransMorph_diff as TMD
from tm2d import coords, data as tm_data, engine, io_utils, losses as tm_losses, metrics as tm_metrics, registry, viz
import prepare_TED


def test_infer_decoupled_from_train():
    """Verify infer_TransMorph.py has zero import dependency on train_TransMorph.py."""
    infer_path = os.path.join(TM2D_DIR, "infer_TransMorph.py")
    tree = ast.parse(open(infer_path, "r", encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "train_TransMorph", "infer_TransMorph must not import train_TransMorph!"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "train_TransMorph", "infer_TransMorph must not import from train_TransMorph!"


def test_spatial_transformer_exact_pixel_shift_orientation():
    """Verify ch0 = dH (vertical row shift) and ch1 = dW (horizontal col shift)."""
    H, W = 64, 64
    stn = coords.SpatialTransformer2d((H, W), mode="nearest")
    src = torch.zeros(1, 1, H, W)
    src[0, 0, 20:30, 25:35] = 1.0

    flow = torch.zeros(1, 2, H, W)
    flow[:, 0] = 5.0   # dH
    flow[:, 1] = -3.0  # dW
    warped = stn(src, flow)

    expected = torch.zeros(1, 1, H, W)
    expected[0, 0, 15:25, 28:38] = 1.0
    assert torch.allclose(warped, expected), "SpatialTransformer2d axis convention mismatch!"
    assert torch.allclose(utils.register_model((H, W), mode="nearest")([src, flow]), expected)


def test_jacobian_determinant_analytic_cases():
    """Verify Jacobian determinant on identity (1.0), scaling (s^2), and fold (< 0)."""
    H, W = 32, 32
    zero_flow = torch.zeros(1, 2, H, W)
    j0 = tm_metrics.jacobian_determinant_2d(zero_flow)
    assert torch.allclose(j0, torch.ones_like(j0))
    assert tm_metrics.jacobian_stats(zero_flow)["fold_ratio"] == 0.0

    hh, ww = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    scale_flow = torch.stack([0.5 * hh, 1.0 * ww], dim=0).unsqueeze(0)
    j_scale = tm_metrics.jacobian_determinant_2d(scale_flow)
    assert torch.allclose(j_scale, torch.full_like(j_scale, 3.0), atol=1e-5)

    fold_flow = torch.stack([-2.5 * hh, torch.zeros_like(ww)], dim=0).unsqueeze(0)
    assert tm_metrics.jacobian_stats(fold_flow)["fold_ratio"] == 1.0


def test_metrics_absent_class_not_inflated_and_spacing_scaling():
    """Verify absent class c=3 NEVER inflates Dice to 1.0 or HD95 to 0.0, and mm spacing scales linearly."""
    H, W = 64, 64
    pred = torch.zeros(1, 1, H, W, dtype=torch.long)
    targ = torch.zeros(1, 1, H, W, dtype=torch.long)
    pred[0, 0, 16:40, 16:40] = 1
    targ[0, 0, 20:44, 16:40] = 1
    pred[0, 0, 42:52, 20:40] = 2
    targ[0, 0, 44:54, 20:40] = 2

    m3 = tm_metrics.seg_metrics_multiclass(pred, targ, num_classes=3, exclude_background=True, spacing_hw=(0.5, 0.5))
    m4 = tm_metrics.seg_metrics_multiclass(pred, targ, num_classes=4, exclude_background=True, spacing_hw=(0.5, 0.5))
    m_double = tm_metrics.seg_metrics_multiclass(pred, targ, num_classes=3, exclude_background=True, spacing_hw=(1.0, 1.0))

    assert abs(m3["dice"] - m4["dice"]) < 1e-7
    assert abs(m3["hd95_px"] - m4["hd95_px"]) < 1e-7
    assert np.isnan(m4["per_class_dice"][3])
    assert abs(m_double["hd95_mm"] - 2.0 * m3["hd95_mm"]) < 1e-5
    assert abs(m_double["assd_mm"] - 2.0 * m3["assd_mm"]) < 1e-5
    # Verify legacy shim matches
    assert abs(metrics.dice_mean_strict(pred, targ, num_classes=4) - m3["dice"]) < 1e-7


def test_losses_grad_l1_vs_l2_and_vectorized_roi():
    """Verify Grad(l2) != Grad(l1), vectorized ROI loss, and finite gradients across all 2D losses."""
    flow = (torch.randn(2, 2, 32, 32) * 3.0).detach().requires_grad_(True)
    g1 = losses.Grad(penalty="l1", edge_aware=False)(flow)
    g2 = losses.Grad(penalty="l2", edge_aware=False)(flow)
    assert abs(g1.item() - g2.item()) > 1e-2

    img1 = torch.rand(2, 1, 64, 64, requires_grad=True)
    img2 = torch.rand(2, 1, 64, 64)
    seg = torch.zeros(2, 1, 64, 64, dtype=torch.long)
    seg[:, :, 16:48, 16:48] = 1
    for name in ("ssim", "lncc", "ssim_lncc", "mse", "ncc"):
        crit = tm_losses.build_similarity_loss(name, torch.device("cpu"))
        v = tm_losses.compute_roi_blended_sim_loss(img1, img2, seg, crit)
        assert torch.isfinite(v)

    total = tm_losses.BendingEnergy2d()(flow) + tm_losses.JacobianDetLoss2d(margin=0.1)(flow) + tm_losses.InverseConsistencyLoss2d()(flow, -flow)
    total.backward()
    assert flow.grad is not None and torch.isfinite(flow.grad).all()


def test_transmorph_models_cpu_forward_and_rpe_spe_smoother():
    """Verify RPE propagation, SPE fix, Gaussian flow smoother, and CPU execution."""
    cfg_norpe = copy.deepcopy(TM.CONFIGS["TransMorph-No-RelPosEmbed"])
    cfg_norpe.img_size = (64, 64)
    m_norpe = TM.TransMorph(cfg_norpe)
    assert m_norpe.transformer.layers[0].blocks[0].attn.rpe is False

    cfg_sin = copy.deepcopy(TM.CONFIGS["TransMorph-Sin"])
    cfg_sin.img_size = (64, 64)
    cfg_sin.flow_smooth_sigma = 2.0
    m_sin = TM.TransMorph(cfg_sin)
    out, flow = m_sin(torch.rand(1, 2, 64, 64))
    assert out.shape == (1, 1, 64, 64) and flow.shape == (1, 2, 64, 64)
    assert m_sin.flow_smoother is not None


def test_transmorph_diff_cpu_and_shear_prec_loss():
    """Verify TransMorphDiff works on CPU, penalizes shear derivatives, and converts disp to pixel space."""
    cfg = copy.deepcopy(TMD.CONFIGS["TransMorphDiff"])
    cfg.img_size = (64, 64)
    cfg.embed_dim = 24
    cfg.depths = (2, 2, 2, 2)
    cfg.num_heads = (2, 2, 4, 4)
    m = TMD.TransMorphDiff(cfg)
    warped, deform, disp_norm = m((torch.rand(1, 1, 64, 64), torch.rand(1, 1, 64, 64)))
    assert warped.shape == (1, 1, 64, 64)
    assert deform.shape == (1, 2, 64, 64)
    assert disp_norm.shape == (1, 2, 64, 64)

    yy = torch.linspace(0, 10, 32).view(1, 1, 32).expand(1, 32, 32)
    shear_disp = torch.stack([yy, torch.zeros_like(yy)], dim=1)
    assert m.prec_loss(shear_disp).item() > 0.01
    assert torch.isfinite(m.kl_loss())
    assert coords.to_pixel_displacement(disp_norm, backbone="diff").shape == disp_norm.shape


def test_datasets_backward_compat_ram_cache_and_end_to_end_engine():
    """End-to-end smoke test: dataset (both schemas + RAM cache) -> train_one_epoch -> evaluate_loader -> viz + report."""
    with tempfile.TemporaryDirectory() as tmp:
        img = np.random.rand(64, 64).astype(np.float32)
        seg = np.zeros((64, 64), dtype=np.int16)
        seg[16:48, 16:48] = 1
        seg[24:40, 24:40] = 2

        p_old = os.path.join(tmp, "old_schema.npz")
        np.savez_compressed(p_old, moving=img, fixed=img, moving_gt=seg, fixed_gt=seg, moving_index=0, fixed_index=5)
        p_new = os.path.join(tmp, "new_schema.npz")
        np.savez_compressed(
            p_new, moving=img, fixed=img, moving_seg=seg, fixed_seg=seg,
            spacing=np.array([0.5, 0.5], dtype=np.float32), pair_type="ed_to_es", src_idx=0, tgt_idx=14,
        )

        tr_ds = CAMUSInferDataset([p_old, p_new], transforms=EchoAugment2D(), return_meta=False, cache_ram=True)
        ev_ds = tm_data.CAMUSInferDataset([p_old, p_new], transforms=None, return_meta=True, cache_ram=True)
        tr_loader = DataLoader(tr_ds, batch_size=2, shuffle=False)
        ev_loader = DataLoader(ev_ds, batch_size=1, shuffle=False)

        device = torch.device("cpu")
        adapter = registry.build_registration_system("basic", "TransMorph-Tiny", (64, 64), device, flow_smooth_sigma=1.5)
        opt = torch.optim.AdamW(adapter.model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        step_cfg = engine.TrainStepConfig(num_classes=3, amp=False, print_freq=10)
        tr_stats = engine.train_one_epoch(
            adapter, tr_loader, opt, scaler,
            tm_losses.build_similarity_loss("ssim_lncc", device),
            tm_losses.BendingEnergy2d(),
            tm_losses.InverseConsistencyLoss2d(),
            tm_losses.JacobianDetLoss2d(),
            step_cfg, device, epoch=1, max_epochs=2, init_lr=1e-4,
        )
        assert np.isfinite(tr_stats["loss"])

        fig_dir = os.path.join(tmp, "figs")
        ev_res = engine.evaluate_loader(
            adapter, ev_loader, num_classes=3, device=device, eval_ice=True,
            save_fig_dir=fig_dir, max_figs=1, print_examples=0,
        )
        assert np.isfinite(ev_res["overall"]["dice_after"])
        assert len(os.listdir(fig_dir)) == 1

        report_dir = os.path.join(tmp, "report")
        engine.export_eval_report(report_dir, ev_res, meta={"mode": "test"})
        assert os.path.exists(os.path.join(report_dir, "summary.json"))

        ckpt_dir = os.path.join(tmp, "exp", "checkpoints")
        io_utils.save_best_checkpoint({"state_dict": adapter.model.state_dict()}, ckpt_dir, "best_dice.pth.tar")
        assert io_utils.resolve_checkpoint(os.path.join(tmp, "exp")).endswith("best_dice.pth.tar")


def test_prepare_ted_pairs_alignment():
    """Verify phase and stride pair generators always produce strictly valid, distinct indices."""
    info = {"ED": "1", "ES": "15", "NbFrame": "33"}
    pairs = prepare_TED.build_phase_pairs_for_patient(T=33, info=info, split_name="Val", augment_train_strides=[4, 8])
    assert set(p[2] for p in pairs) == {"ed_to_es", "es_to_ed", "ed_to_mid", "mid_to_es"}
    for s, t, _, _, _ in pairs:
        assert 0 <= s < 33 and 0 <= t < 33 and s != t

    stride_pairs = prepare_TED.build_stride_pairs_for_patient(T=20, stride=8)
    assert len(stride_pairs) == 12 and all((t - s) == 8 for s, t, _, _, _ in stride_pairs)
