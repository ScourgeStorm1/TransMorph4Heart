# Table 5: Complete Causal Ablation on Promoted PhaseCycleDiff v3.1 (All 13 Same-Hardware A100 Runs)

*3-Seed v3.1 (`rb_v01/v12/v13`): TED Dice **0.8899±0.0007**, CardiacUDC N=283 **0.8565±0.0007**, TED 4-Dir Fold **0.0000%** (CardiacUDC <=0.001%; 0.000% for Raw-SSIM). Note: `No-SVF` (`rb_v09`) has no analytic SVF inverse (`--`; negated-displacement residual `1.858 px` is not an analytic inverse; compare bidirectional `ICE_H` = `0.609` vs `0.635 px`). Legacy DualBandSpeckleGate comparison (`t3_a00=0.8804`, `t3_a04 raw=0.8805`, `t3_a06 α=0.5=0.8818` vs fixed σ=2.5 `t3_a05=0.8883`) confirmed Occam's Razor promotion.*

| Ablation Variant | TED Dice ↑ (p_Holm) | ED→ES ↑ | HD95 ↓ | Fold_FG 4d ↓ | Anal.Inv_H (px) | EF_dir MAE ↓ | CAMUS 4CH/2CH ↑ | CUDC 4-Ch (N=283, p_Holm) ↑ | CUDC F4d_FG ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PhaseCycleDiff v3.1 (Full, seed=42) | 0.8897 (ref) | 0.8611 | 4.28 | 0.0000% | 0.562 | 7.97% | 0.8801/0.8690 | 0.8558 (ref) | 0.001% |
| w/o Transitive Triplets (λ_trans=0) | 0.8730 (6.04e-03 **) | 0.8315 | 5.05 | 0.0024% | 0.807 | 12.89% | 0.8570/0.8495 | 0.8347 (1.42e-29 ***) | 0.001% |
| Extra-Pairs (Matched Frames/Fwd) | 0.8742 (1.67e-02 *) | 0.8352 | 5.03 | 0.0013% | 0.831 | 11.46% | 0.8588/0.8505 | 0.8325 (1.55e-32 ***) | 0.002% |
| w/o Short-Stride StopGrad (detach=False) | 0.8802 (8.39e-03 **) | 0.8459 | 4.65 | 0.0000% | 0.513 | 10.70% | 0.8682/0.8591 | 0.8340 (9.25e-38 ***) | 0.000% |
| Xiao-Inspired EMA Target (0.99, eval) | 0.8874 (4.77e-01 ns) | 0.8562 | 4.48 | 0.0000% | 0.598 | 8.46% | 0.8762/0.8670 | 0.8556 (3.24e-01 ns) | 0.002% |
| w/o Diffeomorphic SVF (Real C→A Loop) | 0.8890 (1.00e+00 ns) | 0.8596 | 4.35 | 0.0057% | -- | 7.48% | 0.8793/0.8700 | 0.8582 (2.41e-03 **) | 0.065% |
| Vel-Only Approx. Analytic Inverse (post_smooth=False) | 0.8811 (3.05e-04 ***) | 0.8507 | 4.53 | 0.0117% | 0.339 | 7.59% | 0.8724/0.8647 | 0.8507 (8.29e-23 ***) | 0.027% |
| w/o L2 Local Correlation Volume | 0.8886 (1.00e+00 ns) | 0.8603 | 4.33 | 0.0000% | 0.532 | 7.92% | 0.8765/0.8683 | 0.8443 (1.84e-28 ***) | 0.000% |
| Raw SSIM (Single-Seed Simplified) | 0.8973 (1.22e-03 **) | 0.8706 | 4.07 | 0.0000% | 0.591 | 6.83% | 0.8863/0.8751 | 0.8585 (7.80e-06 ***) | 0.000% |
| Gaussian LPF σ=1.0 | 0.8806 (3.05e-04 ***) | 0.8499 | 4.57 | 0.0102% | 0.340 | 7.57% | 0.8724/0.8637 | 0.8516 (1.48e-14 ***) | 0.028% |
| Gaussian LPF σ=3.5 | 0.8951 (1.22e-03 **) | 0.8666 | 4.14 | 0.0000% | 0.717 | 7.83% | 0.8848/0.8731 | 0.8572 (9.56e-04 ***) | 0.000% |
