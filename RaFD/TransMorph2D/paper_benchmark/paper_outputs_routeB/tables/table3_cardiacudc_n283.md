# Table 3: True Cross-Continent Multi-Center External Generalization — Chinese CardiacUDC (Strictly Deduplicated N=283: Philips/Hitachi Hospitals, Site G 147 + Site R 136, 566 pairs)

*Zero retraining from 68 French GE Vivid E95 TED patients to Chinese Philips/Hitachi multi-center hospitals (Site G: 147, Site R: 136; no per-video vendor tags). Excludes 7 upstream `label_all_frame` twins + 1 newly discovered upstream bitwise duplicate (`Site_R_126/patient-90-4`). 4-Dir Fold ROI = cardiac-foreground ROI (4-chamber union: LV/LA/RA/RV). 3-seed PhaseCycleDiff v3.1 (`rb_v01/v12/v13`): 4-Ch **0.8565±0.0007**, Unseen 3-Ch **0.8575±0.0009**, 4-Dir Global Fold **0.0002%**. Input asymmetry: registration propagates source-frame GT 4-chamber masks (and uses GT ED area for FAC), whereas UNetSeg2D predicts both ED and ES frames blindly from images without source contours.*

| Track / Method | Site G 4-Ch ↑ | Site R 4-Ch ↑ | Overall 4-Ch ↑ | LV ↑ | Unseen 3-Ch (LA/RA/RV) ↑ | 4-Dir Fold Global / Cardiac-FG ROI ↓ | LV FAC MAE (Bias, r) ↓ | p_Holm (N=283) vs v3.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Identity | 0.7139 | 0.7336 | 0.7233 | 0.6584 | 0.7450 (0.741/0.766/0.728) | 0.000% / 0.000% | 47.27% (-47.3pp, r=--) | 1.25e-46 (***) |
| SITK B-Spline | 0.7478 | 0.7822 | 0.7644 | 0.7238 | 0.7779 (0.757/0.791/0.786) | 0.000% / 0.000% | 35.72% (-35.7pp, r=0.023) | 1.55e-46 (***) |
| SITK SymDemons | 0.7921 | 0.8143 | 0.8027 | 0.8328 | 0.7927 (0.785/0.798/0.795) | 1.207% / 4.291% | 15.83% (-14.4pp, r=0.349) | 2.01e-40 (***) |
| SITK DiffDemons | 0.7968 | 0.8153 | 0.8057 | 0.8331 | 0.7965 (0.787/0.805/0.798) | 0.000% / 0.000% | 15.86% (-14.5pp, r=0.366) | 7.29e-38 (***) |
| Farneback | 0.8029 | 0.8187 | 0.8105 | 0.7901 | 0.8173 (0.817/0.818/0.816) | 1.778% / 6.442% | 22.43% (-22.1pp, r=0.082) | 7.29e-38 (***) |
| DIS Flow | 0.8024 | 0.8317 | 0.8165 | 0.8201 | 0.8153 (0.818/0.817/0.811) | 1.173% / 4.920% | 21.59% (-21.3pp, r=0.279) | 3.85e-21 (***) |
| TransMorph-Small (Strong) | 0.7624 | 0.7803 | 0.7710 | 0.7347 | 0.7831 (0.781/0.799/0.769) | 0.682% / 2.030% | 33.91% (-33.9pp, r=0.230) | 1.25e-46 (***) |
| LapIRN-2D | 0.8075 | 0.8264 | 0.8166 | 0.8141 | 0.8174 (0.815/0.825/0.812) | 0.058% / 0.184% | 18.84% (-18.6pp, r=0.468) | 3.76e-43 (***) |
| LapIRN-2D + TransSG | 0.8113 | 0.8275 | 0.8191 | 0.8137 | 0.8209 (0.820/0.831/0.812) | 0.079% / 0.292% | 18.67% (-18.4pp, r=0.502) | 3.22e-42 (***) |
| CorrMLP-2D | 0.8355 | 0.8559 | 0.8453 | 0.8448 | 0.8454 (0.844/0.857/0.836) | 0.058% / 0.182% | 12.99% (-11.9pp, r=0.531) | 2.71e-13 (***) |
| CorrMLP-2D + TransSG | 0.8520 | 0.8628 | 0.8572 | 0.8510 | 0.8592 (0.850/0.874/0.854) | 0.078% / 0.224% | 12.28% (-11.0pp, r=0.500) | 1.37e-01 (ns) |
| PhaseCycleDiff v3 (Gate) | 0.8406 | 0.8540 | 0.8470 | 0.8462 | 0.8473 (0.839/0.860/0.843) | 0.071% / 0.246% | 12.24% (-10.8pp, r=0.546) | 7.52e-30 (***) |
| PhaseCycleDiff v3.1 (Vel-Only) | 0.8435 | 0.8585 | 0.8507 | 0.8479 | 0.8517 (0.843/0.864/0.848) | 0.009% / 0.027% | 12.15% (-10.6pp, r=0.535) | 6.91e-23 (***) |
| PhaseCycleDiff v3.1 (No-Corr) | 0.8378 | 0.8512 | 0.8443 | 0.8452 | 0.8440 (0.841/0.855/0.837) | 0.000% / 0.000% | 13.30% (-12.2pp, r=0.527) | 1.57e-28 (***) |
| PhaseCycleDiff v3.1 (Ours) | 0.8491 | 0.8631 | 0.8558 | 0.8536 | 0.8565 (0.850/0.867/0.852) | 0.000% / 0.001% | 12.54% (-11.3pp, r=0.535) | ref |
| PhaseCycleDiff v3.1 (Raw-SSIM) | 0.8524 | 0.8652 | 0.8585 | 0.8561 | 0.8593 (0.849/0.873/0.856) | 0.000% / 0.000% | 12.25% (-10.8pp, r=0.535) | 3.90e-06 (***) |
| [Weak] PhaseCycleDiff v3-W (Gate) | 0.8425 | 0.8602 | 0.8510 | 0.8528 | 0.8504 (0.844/0.861/0.847) | 0.023% / 0.076% | 12.00% (-10.3pp, r=0.530) | weak |
| [Weak] PhaseCycleDiff v3.1-W (Ours) | 0.8551 | 0.8663 | 0.8605 | 0.8542 | 0.8626 (0.852/0.876/0.859) | 0.000% / 0.000% | 12.78% (-11.7pp, r=0.537) | weak |
| [DirectSeg, blind] UNetSeg2D | LV 0.1399 | LV 0.0635 | N/A | 0.1032 | N/A (unannotated) | N/A | 48.62% (n=283/283, 0 empty ED) | collapse |
