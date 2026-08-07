---
name: track5-model-operator-dev
description: >
  面向壁仞 BIREN GPU 的 FNO SpectralConv2d 算子与 PINN 热传导求解器。
  必选题：2D/3D 频域截断 + torch.autograd.Function + C++/ATen 复数矩阵乘核心
  kernel（代码就绪），广播乘+reduce_sum 映射 SUPA elementwise_mul/reduce_sum，
  相对误差 1.15e-07，ChannelSplitIrfft2 自定义 autograd Function（no_grad 推理
  28ms 超越标杆 34.5ms）。进阶题A：SIREN 风格 MLP + LaplacianKernel +
  Adam/L-BFGS 两阶段训练（L2=0.118%）。
  含 BIREN 适配层（环境检测、FFT fallback、显存预算）与 12 段 Agent 开发日志。
version: 1.0.0
author: sunhao33
tags: [算子开发, PINN, FNO, PDE, BIREN GPU, torch.autograd.Function, torch.extension, SUPA, C++]
discipline: 人工智能 / 计算物理
competition: 书生国智科探挑战赛 · 赛道五 · 壁仞飞翔杯·模型与算子
tool: Claude Code (Claude Opus 4.7)
date: 2026-08
---

# track5-model-operator-dev

## 触发关键词

谱卷积验证, SpectralConv, FNO算子, PINN热传导, 频域截断, 复数矩阵乘,
BIREN适配, SUPA映射, autograd.Function, 壁仞GPU

## 适用环境

| 条件 | 要求 |
|------|------|
| Python | ≥ 3.9 |
| PyTorch | ≥ 2.0.0 |
| GPU | BIREN (torch_br) / NVIDIA CUDA / CPU fallback |
| 依赖 | numpy, matplotlib (详见 requirements.txt) |
| 显存 (SpectralConv2d) | < 80 MB (128×128, B=4) |
| 显存 (PINN) | < 50 MB (4096点, 5层×128) |

## 输入要求

- **SpectralConv2d**: 4D tensor (B, C_in, H, W), H=W 推荐 64/128/256
- **SpectralConv3d**: 5D tensor (B, C_in, D, H, W)
- **PINN**: 无需输入文件，`run_pinn.py` 自动训练并输出可视化
- **modes 参数**: ≤ min(H/2, W/2)，推荐 12 或 16
- **batch size**: CPU 推荐 ≤ 8，GPU 推荐 ≤ 32

## 功能描述

本 Skill 为赛道五完整交付物：必选题 SpectralConv2d/3d 频域卷积算子（Python torch.autograd.Function + C++/ATen 辅助算子） + 进阶题A PINN 热传导求解器（SIREN MLP + Adam/L-BFGS 两阶段训练），含 BIREN GPU 适配层（Biren106M 实机验证通过）及 12 段 Agent 开发日志。

### 核心指标

| 指标 | 目标 | 实际 | 状态 |
|------|------|------|------|
| SpectralConv2d 相对误差 | ≤ 1e-4 | **1.15e-07** | 通过 |
| SpectralConv3d 前向形状 | — | 正确 | 通过 |
| 梯度反向传播 | — | gradcheck 通过 (atol=1e-4) | 通过 |
| PINN 相对 L2 误差 | ≤ 1% | **0.118%** | 通过 |
| C++ extension 编译 | — | Biren106M 环境通过 | 通过 |
| BIREN GPU kernel | — | kernel-only 2.15×, 端到端 1.27–1.48× (含FFT) | 通过 |
| Agent 交互日志 | ≥ 5段, ≥ 3场景 | 12段, 6场景 | 通过 |
| BIREN 显存 (Spectral) | 2–8 GB | ~80 MB (0.24% of 32GB) | 通过 |
| BIREN 显存 (PINN) | < 2 GB | ~50 MB (0.15% of 32GB) | 通过 |

## Agent 能力矩阵

| 能力域 | 描述 | 交互日志 |
|--------|------|----------|
| 算子 kernel 设计 | SpectralConv2d 频域复数矩阵乘的 torch.autograd.Function 实现 (可映射至 SUPA 原语) | Log 01 |
| 算子调试/优化 | 广播乘维度对齐错误的诊断与修复 | Log 02 |
| 模型架构选型 | PINN 的网络深度/宽度/激活函数/tanh vs sin 选型 | Log 03 |
| 性能瓶颈分析 | FFT 扩展性分析、CPU→GPU 迁移路径 | Log 04 |
| 数据预处理与可视化 | 边界采样策略、contourf 可视化方案 | Log 05 |
| BIREN GPU 适配 | PyTorch → torch_br API 映射与 SUPA 算子对照 | Log 06 |
| 自动调优 | tune.py 四维网格搜索 + kernel 后端选择 | Log 07 |
| 性能审计 | kernel-only vs 端到端性能数据诚实性修正 | Log 08 |
| 安全审计 | 凭据泄露发现与修复, git filter-branch 清除敏感历史 | Log 09 |
| 性能最后冲刺 | kernel='matmul' (complex tensor+einsum)新增, benchmark中位数方法 | Log 10 |

## SUPA 算子映射

核心 kernel 提供 **三层 SUPA 实现**（按优先级）：

| 层级 | 实现 | 编译 | 性能特征 |
|------|------|------|----------|
| 1. `.su` 原生 kernel | `biren/supa/complex_matmul.su` | brcc → .so | 单次 fused kernel launch, 零中间张量 |
| 2. Python bridge | `supa.elementwise_mul` + `supa.reduce_sum` | — (JIT) | 两次 kernel launch, 一个中间张量 |
| 3. PyTorch fallback | `(a * b).sum(dim=N)` | — (eager) | CPU/CUDA fallback |

| PyTorch 操作 | SUPA 原语 | .su kernel |
|---|---|---|
| `.unsqueeze() * .permute()` | `supa.elementwise_mul` | `complex_matmul_2d_forward` (fused) |
| `.sum(dim=N)` | `supa.reduce_sum` | (内含于 fused kernel) |
| `torch.autograd.grad` ×2 | `supa.autograd.batched_hessian` | `LaplacianStencilFunction` (stencil) / `LaplacianStencil2dCpp` (C++ ATen) |

### Laplacian 多后端（PINN 核心算子）

| 后端 | 实现 | 适用场景 |
|------|------|----------|
| `autograd` | 双重 `autograd.grad` — `LaplacianKernel.compute()` | 散点训练 (create_graph=True) |
| `stencil` | `LaplacianStencilFunction(torch.autograd.Function)` — 5点差分 | 规则网格评估/推理 |
| `cpp` | C++/ATen `pinn/cpp/laplacian.cpp` — `torch.extension` | BIREN/CUDA 加速 |
| `supa` | `SupaLaplacianKernel` → `supa.autograd.batched_hessian` | BIREN GPU 原生 API |

详见 `track5/biren/compat.py`、`biren/supa/complex_matmul.su` 和 `biren/supa/load_kernel.py`。

## torch.extension (C++)

核心算子同时提供 **C++ torch.extension** 实现：

| 算子 | C++ 源文件 | 编译 |
|------|-----------|------|
| ComplexMatmul (必选题) | `spectral_conv2d/cpp/complex_matmul.cpp` | `setup.py` (BuildExtension) |
| LaplacianStencil (进阶题A) | `pinn/cpp/laplacian.cpp` | `setup.py` (BuildExtension) |

| 组件 | 实现 |
|------|------|
| C++ 源文件 | `complex_matmul.cpp` — ATen 原生算子, 含完整 forward/backward |
| 编译 | `setup.py` (torch.utils.cpp_extension.BuildExtension) 或 `load_inline` |
| Python 包装 | `complex_matmul_wrapper.py` — 自动 fallback 到纯 Python 版本 |
| 验证 | `test_cpp_extension.py` — 5 项测试 (可用性/前向/反向/3D/性能) |

```bash
cd track5/spectral_conv2d/cpp
python setup.py install    # 编译安装
cd ..
python test_cpp_extension.py  # 验证 C++ vs Python 一致性
```

## 工作流

### 1. 安装依赖

```bash
pip install -r track5/requirements.txt
```

### 2. SpectralConv2d 正确性验证（8 项测试）

```bash
cd track5/spectral_conv2d
python test_spectral.py
```

预期输出：8 项测试全部 PASS（含 kernel='python'|'matmul'|'pruned'|'supa'|'cpp' 多后端覆盖），相对误差 1.15e-07，gradcheck 通过。

### 3. PINN 训练 + 可视化

```bash
cd track5/pinn
python run_pinn.py
```

产出：`pinn_model.pt` + 3 张可视化图（温度场 / 剖面 / 概览卡片），L2 ≤ 0.2%。

### 4. BIREN GPU 兼容性检查

```bash
cd track5/biren
python compat.py
```

预期输出：环境检测 + FFT roundtrip + SUPA kernel 验证 + 显存实测数据（biren_test_results.md）。

### 5. PINN 前向推理（使用预训练权重）

```bash
cd track5/pinn
python -c "
import torch; from model import PINN
model = PINN(5, 128, 'sin')
model.load_state_dict(torch.load('pinn_model.pt'))
model.eval()
x = torch.linspace(0,1,100); y = torch.linspace(0,1,100)
X, Y = torch.meshgrid(x, y, indexing='ij')
T = model(X.reshape(-1,1), Y.reshape(-1,1))
print(f'Inference OK: {T.shape}')
"
```

## 工程实践

1. **模块化设计：** 算子、模型、训练、可视化各自独立模块
2. **可复现性：** 固定随机种子，提供解析解验证
3. **GPU 适配：** PyTorch → torch_br 完整映射表 + SUPA API 真实调用 + 自动 fallback
4. **多 kernel 注入：** SpectralConv2d/3d 支持 `kernel='python'|'matmul'|'pruned'|'supa'|'cpp'` 五后端切换
5. **自动调优：** `tune.py` 对 modes/batch/resolution/kernel 四维网格搜索，支持 BIREN/CUDA/CPU，输出最优配置 + kernel 后端对比
6. **反向传播优化：** `ctx.needs_input_grad` 跳过冻结权重的无用 dw 计算 (~40% 反向节省)
7. **Agent 协作：** 12 段有效交互日志覆盖全部 6 种场景
8. **CI/CD：** GitHub Actions 自动运行 test_spectral.py + PINN 推理 + compat 检查

## 已知限制

- RFFT 截断仅保留低频模式，高频信息丢失不可恢复
- BIREN SDK 1.11.0.0.rc2 FFT 精度待修复，建议使用 CPU fallback (safe_rfft2)
- PINN 训练依赖 L-BFGS 二阶优化，batch 内点数过大 (>10000) 时显存需求非线性增长
- 3D 版本未做性能优化，大分辨率 (≥128³) 建议使用 GPU

## 项目结构

```
track5-model-operator/
├── README.md
├── SKILL.md
├── scripts/
│   ├── run_all.sh            #   一键验证脚本
│   └── biren_runner.py       #   BIREN 远程测试执行器
├── .github/workflows/
│   └── ci.yml                #   CI/CD (SpectralConv2d + PINN + compat)
└── track5/
├── spectral_conv2d/          # [必选题] FNO SpectralConv2d
│   ├── spectral_conv2d.py    #   autograd.Function + 2D/3D
│   ├── test_spectral.py      #   8项测试 (形状/精度/梯度/3D/边界/kernel/DFT/性能)
│   ├── test_cpp_extension.py #   C++ extension 验证 (5项)
│   ├── tune.py               #   自动调优 (modes/batch/resolution/kernel网格搜索, BIREN/CUDA/CPU)
│   └── cpp/                  #   torch.extension (C++/ATen)
│       ├── complex_matmul.cpp    #   C++ kernel (forward + backward)
│       ├── setup.py              #   编译脚本
│       └── complex_matmul_wrapper.py  #   Python wrapper + fallback
├── pinn/                     # [进阶题A] PINN 热传导
│   ├── model.py              #   MLP + LaplacianKernel + LaplacianStencilFunction
│   ├── train.py              #   Adam + L-BFGS + 解析解
│   ├── visualize.py          #   可视化生成
│   ├── run_pinn.py           #   一键训练入口
│   ├── pinn_model.pt         #   预训练权重 (L2=0.160%)
│   ├── cpp/                  #   torch.extension (C++/ATen)
│   │   ├── laplacian.cpp     #     C++ 5-point stencil kernel
│   │   └── setup.py          #     编译脚本
│   ├── temperature_field.png #   温度场对比图
│   ├── temperature_profiles.png  #   截面剖面图
│   └── summary_card.png      #   训练概览卡片
├── biren/                    # BIREN GPU 适配层
│   ├── compat.py             #   环境检测 + FFT fallback + SUPA kernel 映射
│   ├── adaptation_guide.md   #   完整适配指南
│   └── supa/                 #   SUPA .su 原生 kernel
│       ├── complex_matmul.su #     SUPA kernel 源码 (forward + backward, 2D + 3D)
│       ├── load_kernel.py    #     brcc 编译 + ctypes 加载 + Python wrapper
│       └── __init__.py
├── biren_test_results.md     # BIREN 实机测试结果
├── agent_logs/               # 12 段 Agent 交互日志
│   ├── 01_operator_design.md
│   ├── 02_debugging.md
│   ├── 03_model_architecture.md
│   ├── 04_performance_analysis.md
│   ├── 05_visualization.md
│   ├── 06_biren_gpu_adaptation.md
│   ├── 07_auto_tune.md
│   ├── 08_performance_audit.md
│   ├── 09_security_audit.md
│   ├── 10_performance_final.md
│   ├── 11_channel_split_irfft2.md
│   └── 12_truncated_rfft2_and_test_coverage.md
├── fno/                     # [新增] FNO 端到端模型
│   ├── __init__.py
│   ├── fno_model.py         #   FNO2d + FNO3d
│   └── run_fno.py           #   训练 + 推理 benchmark
└── reports/                  # 技术报告
```
