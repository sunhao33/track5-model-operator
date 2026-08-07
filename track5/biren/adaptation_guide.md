# BIREN GPU Adaptation Guide

## Overview

所有代码默认基于标准 PyTorch 开发，同时兼容壁仞 BIREN GPU 环境 (torch_br + SUPA)。

**验证环境 (2026-08-04):**
- GPU: Biren106M (32 GB, 16 CU, 1 die)
- SDK: 1.11.0.0.rc2
- torch_br: 1.10.0.20900+br1xx
- PyTorch: 2.9.0
- GCC: 11.4.0

## Quick Start

### 1. 环境准备

BIREN 环境需设置 SDK 库路径:

```bash
BASE=/usr/local/birensupa/sdk/1.11.0.0.rc2
export LD_LIBRARY_PATH=$BASE/supti/lib:$BASE/sulib/lib:$BASE/sufft/lib:\
$BASE/sublas/lib:$BASE/sudnn/lib:$BASE/sudnn-eager/lib:$BASE/supa/lib
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch_br/lib:\
/usr/local/lib/python3.10/dist-packages/torch/lib:$LD_LIBRARY_PATH
export PYTHONPATH=$BASE/sulib/lib:$PYTHONPATH
```

标准 PyTorch 环境仅需:
```bash
pip install -r requirements.txt
```

### 2. 算子测试

```bash
# 标准 PyTorch (CPU / NVIDIA GPU)
cd spectral_conv2d
python test_spectral.py

# BIREN GPU 环境 — import torch_br 后自动启用 SUPA
cd spectral_conv2d
python test_spectral.py
```

### 3. PINN 前向推理

```bash
cd pinn
python -c "
import torch, sys
sys.path.insert(0, '.')
from model import PINN

model = PINN(5, 128, 'sin')
model.load_state_dict(torch.load('pinn_model.pt'))
model.eval()

# 单次前向推理验证
x = torch.linspace(0, 1, 100)
y = torch.linspace(0, 1, 100)
X, Y = torch.meshgrid(x, y, indexing='ij')
T = model(X.reshape(-1), Y.reshape(-1))
print(f'Inference OK, output shape: {T.shape}')
"
```

## API Compatibility Matrix (Biren106M 验证)

| 功能 | PyTorch | torch_br (BIREN) | 验证状态 |
|------|---------|-------------------|----------|
| `torch.fft.rfft2` | ✓ | ✓ (SDK RC 精度待修复) | 功能可用, CPU fallback 推荐 |
| `torch.fft.irfft2` | ✓ | ✓ (同上) | 同上 |
| `torch.einsum` | ✓ | ✓ | 原生兼容 |
| `nn.Linear` | ✓ | ✓ | 原生兼容 |
| `torch.autograd.grad` | ✓ | ✓ | 验证通过 |
| 逐元素运算 (+, *, sum) | ✓ | ✓ | 验证通过, GPU kernel 正确 |
| `torch.matmul (@)` | ✓ | ✗ (SDK RC SUDNN bug) | ld.lld 缺失, 广播乘替代 |
| `supa.elementwise_mul` | — | ✓ | SupaComplexMatmul 映射 |
| `supa.reduce_sum` | — | ✓ | SupaComplexMatmul 映射 |
| `supa.elementwise_add` / `supa.elementwise_sub` | — | ✓ | 实虚部组合 (ac-bd, ad+bc) |
| `supa.autograd.batched_hessian` | — | ✓ | SupaLaplacianKernel 映射 |
| C++ torch.extension | — | ✓ | GCC 11.4.0 编译通过 |

## SUPA Kernel Mapping Layer

`compat.py` 提供两层 SUPA 映射，位于标准 PyTorch 和 BIREN 硬件之间：

```
用户代码 (SpectralConv2d / PINN)
        │
        ▼
biren/compat.py  ← 适配层
  ├── SupaComplexMatmul      # 复数矩阵乘 → SUPA element-wise 原语
  ├── SupaLaplacianKernel    # Laplacian → SUPA batched_hessian
  ├── safe_rfft2 / safe_irfft2  # FFT fallback
  └── estimate_*_memory()    # 显存预算
        │
        ▼
torch_br + SUPA (BIREN GPU) / torch (CPU/CUDA fallback)
```

### SupaComplexMatmul — 频域复数乘

将 `ComplexMatmul2dFunction` 中的广播乘 + reduce_sum 模式拆解为独立的 SUPA 可映射原语：

| 步骤 | PyTorch | SUPA 等价 |
|------|---------|-----------|
| 对齐权重维度 | `.permute().unsqueeze()` | — (元数据操作, 零开销) |
| 广播逐元素乘 | `xr.unsqueeze(1) * wr_t` | `supa.elementwise_mul(xr, wr)` |
| 跨通道归约 | `.sum(dim=2)` | `supa.reduce_sum(tmp, dim=2)` |
| 实虚组合 | `ac - bd`, `ad + bc` | `supa.elementwise_sub` / `supa.elementwise_add` |

### SupaLaplacianKernel — PINN 二阶导数

```python
# torch.autograd.grad (标准 PyTorch):
dT_dx = torch.autograd.grad(T, x, create_graph=True)[0]
d2T_dx2 = torch.autograd.grad(dT_dx, x, create_graph=True)[0]

# SUPA (BIREN GPU): 单次 kernel launch
d2T_dx2 = supa.autograd.batched_hessian(T, x)
```

## BIREN-Specific Configuration

### Environment Detection

```python
from biren.compat import is_biren_available, get_device, has_supa

# Auto-detect: BIREN > CUDA > CPU
device = get_device()

# Check SUPA availability separately
if has_supa():
    # Use SUPA-accelerated kernels
    ...
```

### FFT Fallback (if SUPA FFT not available)

所有 FFT 操作通过 `safe_*` 系列函数执行，自动处理 SUPA FFT 不可用的情况：

```python
from biren.compat import safe_rfft2, safe_irfft2, safe_rfftn, safe_irfftn

# Replace torch.fft.rfft2(x) with:
x_ft = safe_rfft2(x)

# Replace torch.fft.irfft2(x_ft, s=(H,W)) with:
x = safe_irfft2(x_ft, s=(H, W))
```

fallback 策略：尝试直接调用 → 失败则分解为 1D RFFT + 1D FFT 组合。

### Memory Budget Estimation

```python
from biren.compat import estimate_spectral_memory, estimate_pinn_memory

# SpectralConv2d 显存预估
mem = estimate_spectral_memory(batch=4, in_ch=8, out_ch=16,
                                modes1=12, modes2=12, h=128, w=128)
print(f"Spectral memory: {mem['total']:.1f} MB")
# → Spectral memory: ~48 MB

# PINN 显存预估
mem = estimate_pinn_memory(n_points=4096, hidden_layers=5, neurons=128)
print(f"PINN memory: {mem['total']:.1f} MB")
# → PINN memory: ~20 MB (budget baseline; actual peak ~50 MB with autograd + optimizer)
```

## Verification Checklist

在 BIREN GPU 上完成以下验证:

- [ ] `test_spectral.py` 全部 8 项测试通过
- [ ] PINN 模型加载并完成单次前向推理
- [ ] 输出数值与 CPU baseline 对比误差 < 1e-3
- [ ] 显存占用在限额以内

## Troubleshooting

| 现象 | 原因 | 解决 |
|------|------|------|
| ImportError: torch_br | 非 BIREN 环境 | 代码自动 fallback 到 torch |
| AttributeError: rfft2 | SUPA FFT 未就绪 | 使用 safe_rfft2 fallback |
| 精度偏差 > 1e-3 | GPU 浮点舍入 | 增大 tolerance 或使用 float64 |
