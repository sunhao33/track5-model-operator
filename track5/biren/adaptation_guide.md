# BIREN GPU Adaptation Guide

## Overview

所有代码默认基于标准 PyTorch 开发, 同时兼容壁仞 BIREN GPU 环境 (br_pytorch + SUPA)。

## Quick Start

### 1. 环境准备

壁仞 GPU 环境已预装 br_pytorch 和 SUPA, 无需额外安装。

标准环境仅需:
```bash
pip install -r requirements.txt
```

### 2. 算子测试

```bash
# 标准 PyTorch (CPU / NVIDIA GPU)
cd spectral_conv2d
python test_spectral.py

# BIREN GPU 环境 — 代码自动检测并使用 br_pytorch
cd spectral_conv2d
python test_spectral.py
```

测试脚本会自动检测运行环境, 无需手动修改代码。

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

## API Compatibility Matrix

| 功能 | PyTorch | br_pytorch (BIREN) | 状态 |
|------|---------|-------------------|------|
| `torch.fft.rfft2` | ✓ | 需验证 SUPA FFT | FFT fallback 可用 |
| `torch.fft.irfft2` | ✓ | 需验证 SUPA IFFT | FFT fallback 可用 |
| `torch.einsum` | ✓ | ✓ | 原生兼容 |
| `nn.Linear` | ✓ | ✓ | 原生兼容 |
| `torch.autograd.grad` | ✓ | ✓ | 原生兼容 |
| `torch.optim.Adam` | ✓ | ✓ | 原生兼容 |

## BIREN-Specific Configuration

### Environment Detection

```python
def get_device():
    try:
        import br_pytorch
        return torch.device('biren:0')
    except ImportError:
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### FFT Fallback (if SUPA FFT not available)

```python
def safe_rfft2(x):
    """2D RFFT with SUPA fallback."""
    try:
        return torch.fft.rfft2(x)
    except (AttributeError, RuntimeError):
        x_ft = torch.fft.rfft(x, dim=-1)
        return torch.fft.fft(x_ft, dim=-2)

def safe_irfft2(x_ft, s):
    """2D IRFFT with SUPA fallback."""
    try:
        return torch.fft.irfft2(x_ft, s=s)
    except (AttributeError, RuntimeError):
        x = torch.fft.ifft(x_ft, dim=-2)
        return torch.fft.irfft(x, s=s[1], dim=-1)
```

## Verification Checklist

在 BIREN GPU 上完成以下验证:

- [ ] `test_spectral.py` 全部 5 项测试通过
- [ ] PINN 模型加载并完成单次前向推理
- [ ] 输出数值与 CPU baseline 对比误差 < 1e-3
- [ ] 显存占用在限额以内

## Troubleshooting

| 现象 | 原因 | 解决 |
|------|------|------|
| ImportError: br_pytorch | 非 BIREN 环境 | 代码自动 fallback 到 torch |
| AttributeError: rfft2 | SUPA FFT 未就绪 | 使用 safe_rfft2 fallback |
| 精度偏差 > 1e-3 | GPU 浮点舍入 | 增大 tolerance 或使用 float64 |
