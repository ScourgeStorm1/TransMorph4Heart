# Table 4: Plug-in StopGrad Phase-Transitive Distillation (`TransSG`) Across 3 Architectures + Joint Reduced-Regularization Controls (λ_reg=0.25, λ_jac=5.0)

| Architecture / Variant | TED Dice ↑ (p) | ED→ES ↑ | HD95 (mm) ↓ | EF_dir MAE ↓ | CAMUS 4CH / 2CH ↑ | CardiacUDC 4-Ch (N=283, p) ↑ | Unseen 3-Ch ↑ | Fold_FG 4-Dir TED / CUDC ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LapIRN-2D (Pairwise base) | 0.8555 | 0.8003 | 5.57 | 21.27% | 0.8281 / 0.8242 | 0.8166 | 0.8174 | 0.054% / 0.184% |
| LapIRN-2D (Joint reg=0.25, jac=5.0) | 0.8509 | 0.7973 | 5.67 | 20.92% | 0.8233 / 0.8201 | 0.8128 | 0.8129 | 1.165% / 0.883% |
| LapIRN-2D + TransSG | 0.8809 (p=7.63e-04 ***) | 0.8471 | 4.40 | 11.55% | 0.8608 / 0.8504 | 0.8191 (p=2.07e-01 ns) | 0.8209 | 0.145% / 0.292% |
| CorrMLP-2D (2D-SVF adapt.) (Pairwise base) | 0.8733 | 0.8340 | 5.00 | 13.15% | 0.8594 / 0.8513 | 0.8453 | 0.8454 | 0.023% / 0.182% |
| CorrMLP-2D (2D-SVF adapt.) (Joint reg=0.25, jac=5.0) | 0.8698 | 0.8301 | 5.07 | 12.87% | 0.8544 / 0.8476 | 0.8410 | 0.8402 | 0.629% / 1.246% |
| CorrMLP-2D (2D-SVF adapt.) + TransSG | 0.8956 (p=3.05e-04 ***) | 0.8703 | 4.18 | 6.63% | 0.8879 / 0.8761 | 0.8572 (p=1.02e-16 ***) | 0.8592 | 0.047% / 0.224% |
| PhaseCycleDiff v3.1 (Pairwise base) | 0.8730 | 0.8315 | 5.05 | 12.89% | 0.8570 / 0.8495 | 0.8347 | 0.8327 | 0.002% / 0.001% |
| PhaseCycleDiff v3.1 + TransSG | 0.8897 (p=1.01e-03 **) | 0.8611 | 4.28 | 7.97% | 0.8801 / 0.8690 | 0.8558 (p=1.78e-30 ***) | 0.8565 | 0.000% / 0.001% |
