# TransMorph4Heart (2D Cardiac Ultrasound Registration)

2D 心动图（TED / CAMUS）非刚性心脏运动配准与评测框架，基于上游 [TransMorph_Transformer_for_Medical_Image_Registration](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration) 改造并针对超声散斑、大形变收缩（ED↔ES）与拓扑保形（零折叠）做了完整重构与解耦。

---

## 目录结构（解耦后）

```text
TransMorph4Heart/
├── prepare_TED.py                      # TED .mhd/.raw 预处理（各向同性重采样、物理间距 mm、ED/ES/MID 相位对 + 对齐多步长训练对、防患者泄漏划分）
├── requirements.txt                    # 完整依赖清单
└── RaFD/TransMorph2D/
    ├── tm2d/                           # 核心解耦包（严格无环单向依赖）
    │   ├── coords.py                   # FP32 坐标网格与 2D 空间变换、basic/diff 像素位移换算
    │   ├── registry.py                 # 模型工厂与统一 RegistrationAdapter
    │   ├── losses.py                   # 纯 2D 超声损失（SSIMMap2d / LNCC2d / SSIMLNCCLoss / BendingEnergy2d / JacobianDetLoss2d / InverseConsistencyLoss2d / 向量化 ROI 混合相似度）
    │   ├── metrics.py                  # 严格评测指标（跳过缺失类别防虚高 Dice/HD95、物理间距 mm HD95/ASSD、像素空间 Jacobian/折叠率、双向逆一致误差 ICE）
    │   ├── viz.py                      # 3×4 诊断可视化（修正 xy 轴 quiver、形变网格、LV/Myo 轮廓叠加）
    │   ├── data.py                     # 兼容 moving_seg & moving_gt 的 Dataset、紧凑 uint8 内存缓存、EchoAugment2D、相位均衡采样
    │   ├── io_utils.py                 # TeeLogger、Checkpoint 自动解析/保存、Cosine/Poly LR 调度、CSV/JSON 落盘
    │   └── engine.py                   # train & infer 共用的双向训练与统一评估引擎
    ├── models/                         # 网络定义（TransMorph / TransMorphDiff / configs / finite_differences）
    ├── tests/test_transmorph2d.py      # 9 项数学/坐标/解耦/端到端单元与集成测试
    ├── train_TransMorph.py             # 轻量训练 CLI 入口
    ├── infer_TransMorph.py             # 轻量评估与推理 CLI 入口（支持 --identity 与自动读取训练配置）
    └── {losses,metrics,utils}.py       # 向后兼容转发层
```

---

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 准备 TED 2D 心脏相位数据集
> 原始 TED 数据包含 98 例 4CH 序列（像素间距各向异性 `dW=0.308mm, dH=0.154mm`，GT 为 3 类：`0=背景, 1=LV 心腔, 2=LV 心肌`）。

```bash
python prepare_TED.py \
  --ted_root /path/to/TED/database \
  --out_root /path/to/TED/TED_2D_phases \
  --mode phases --target_size 256 256 --augment_train_strides 4 8 12 --seed 42
```

### 3. 运行单元测试
```bash
pytest -v RaFD/TransMorph2D/tests/test_transmorph2d.py
```

### 4. 训练（推荐配置）

**方案 A：微分同胚 `TransMorphDiff-Small`（心脏 0.000% 折叠，综合 Dice 最优）**
```bash
cd RaFD/TransMorph2D
python train_TransMorph.py \
  --train_dir /path/to/TED_2D_phases/train_pairs.jsonl \
  --val_dir   /path/to/TED_2D_phases/val_pairs.jsonl \
  --backbone diff --model_key TransMorphDiff-Small \
  --balance_pair_types --sim_loss ssim_lncc \
  --lambda_img 1.0 --lambda_dice 1.5 --lambda_reg 0.01 --lambda_ic 0.1 --lambda_jac 10.0 \
  --aug --lr 3e-4 --lr_schedule cosine --epochs 10 --batch_size 16 \
  --cache_ram --amp --val_interval 2 --val_by_pair_type --save_examples \
  --exp_name exp04_diff_small_balanced
```

**方案 B：`TransMorph-Small` + 可微高斯流场平滑（`--flow_smooth_sigma 2.5`，HD95 最优）**
```bash
cd RaFD/TransMorph2D
python train_TransMorph.py \
  --train_dir /path/to/TED_2D_phases/train_pairs.jsonl \
  --val_dir   /path/to/TED_2D_phases/val_pairs.jsonl \
  --backbone basic --model_key TransMorph-Small --flow_smooth_sigma 2.5 \
  --balance_pair_types --sim_loss ssim_lncc --reg_type bending \
  --lambda_img 1.0 --lambda_dice 1.5 --lambda_reg 1.0 --lambda_ic 0.1 --lambda_jac 10.0 \
  --aug --lr 3e-4 --lr_schedule cosine --epochs 10 --batch_size 16 \
  --cache_ram --amp --val_interval 2 --val_by_pair_type --save_examples \
  --exp_name exp03_smooth_flow_balanced
```

### 5. 独立测试集评估与可视化
```bash
cd RaFD/TransMorph2D
# Identity 未配准基线
python infer_TransMorph.py --identity --test_dir /path/to/TED_2D_phases/test_pairs.jsonl --out_dir Quantitative_Results_TED/identity --save_fig

# 训练好的模型（自动检索 checkpoints/best_dice.pth.tar 并还原 backbone/model_key/sigma）
python infer_TransMorph.py --test_dir /path/to/TED_2D_phases/test_pairs.jsonl --exp_dir experiments/exp04_diff_small_balanced --out_dir Quantitative_Results_TED/exp04_diff --save_fig
```

---

## TED 4CH 独立测试集实测结果（16 例未见患者 / 64 对心脏相位）

所有模型均为 ~7.77M 参数（`Small` 档位），统一 10 epochs、RTX 3080 BF16+FP32 STN 实测，使用完全一致的严格测试口径（无缺失类虚高、真实物理间距 mm、像素空间 Jacobian）：

| 实验 | 架构 / 配方 | Overall Dice (LV / Myo) | `ed_to_es` Dice | `es_to_ed` Dice | HD95 (mm) | ASSD (mm) | Heart 折叠率 | `logJacStd` | ICE (px) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Exp 0** | Identity（未配准） | `0.7408` (`0.8086`/`0.6729`) | `0.6622` | `0.6622` | `7.69` | `3.82` | `0.000%` | `0.000` | `0.000` |
| **Exp 1** | 原基线 (`SSIM + L2 Grad`) | `0.7764` (`0.8359`/`0.7170`) | `0.7054` | `0.7027` | `7.13` | `3.03` | `17.974%` | `2.978` | `0.786` |
| **Exp 2** | `SSIM+LNCC + Bending + IC + Jac + Aug` | `0.7797` (`0.8364`/`0.7229`) | `0.7054` | `0.7091` | `7.01` | `3.06` | `6.258%` | `1.794` | `0.399` |
| **Exp 3** | `TransMorph-Small` + SmoothFlow(`σ=2.5`) + 相位均衡 | `0.8891` (`0.9257`/`0.8524`) | `0.8529` | `0.8579` | **`4.15`** | `1.56` | `0.045%` | `0.308` | **`0.375`** |
| **Exp 4** | **`TransMorphDiff-Small`** + 相位均衡（微分同胚） | **`0.8899`** (`0.9242`/`0.8555`) | **`0.8547`** | **`0.8610`** | `4.26` | **`1.55`** | **`0.000%`** | **`0.263`** | `0.421` |
