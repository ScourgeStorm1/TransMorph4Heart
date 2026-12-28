# `RaFD/TransMorph2D` — 2D Echocardiography Registration Package

This directory hosts the self-contained 2D echocardiography registration package (`tm2d/`), unit tests (`tests/`), and the complete Route B benchmark & plotting suite (`paper_benchmark/`). See the repository root [`README.md`](../../README.md) for full experimental results, dataset download instructions, and citation details.

## Package Layout

- `tm2d/proposed/`: `PhaseCycleDiff v3/v3.1` (Siamese Swin-FPN encoder, 4-level L2 local correlation pyramid, FP32 scaling-and-squaring SVF, fixed `13x13` Gaussian low-pass regularization `sigma=2.5`, and `TransSG` stop-gradient phase-transitive triplet distillation).
- `tm2d/baselines/`: Unified 2D adaptations of `VoxelMorph-2D`, `VoxelMorph-Diff`, `LapIRN-2D`, `CorrMLP-2D` (2D-SVF adaptation), `TransMorph-2D` / `TransMorphDiff` / `TransMorph-BSpl`, and classical SimpleITK / OpenCV optical flow wrappers.
- `tm2d/{coords,losses,metrics,data,engine,registry,io_utils,viz}.py`: Core coordinate transforms, ultrasound similarity & topology losses (`1/s^3` bending, `ReLU(0.1 - det J)^2` barrier, pairwise MSE IC, masked Smooth-L1 `TransSG`), 1-dir & 4-dir discrete Jacobian evaluation (Liu et al., IJCV 2024), and training/evaluation loops.
- `paper_benchmark/`: Data preparation (`data_prep_5fold.py`, `data_prep_camus.py`, `data_prep_cardiacudc.py`), unified experiment runner (`run_suite.py`, `run_unet_seg_baseline.py`), clinical/external evaluator (`clinical_eval.py`), statistical compiler (`compile_routeB_tables.py`), 300-DPI figure renderer (`plot_routeB_figures.py`), and compiled outputs under `paper_outputs_routeB/`.
- `tests/`: Automated unit tests (`test_proposed_v3.py`, `test_baselines.py`, `test_transmorph2d.py`).

## Quick Commands

```bash
# Run core unit tests
pytest -q tests/test_proposed_v3.py tests/test_baselines.py

# Run self-tests for clinical metrics & 4-dir Jacobian computation
python paper_benchmark/clinical_eval.py --mode self_test
```
