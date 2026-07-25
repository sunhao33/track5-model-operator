# Agent Interaction Log 06 — BIREN GPU Platform Adaptation

**Date:** 2026-07-25
**Scenario:** BIREN GPU Platform Adaptation (BIREN GPU 平台适配问题排查)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Interaction

**User:**
我们的 SpectralConv2d 和 PINN 代码目前基于标准 PyTorch 开发。竞赛要求代码能在 BIREN GPU 上运行。请帮我分析适配方案和潜在问题。

**Agent (Claude Code):**
我来系统分析 BIREN GPU (壁仞 GPU + br_pytorch + SUPA) 的适配方案。

### 1. API 依赖分析

#### SpectralConv2d 算子

| PyTorch API | BIREN 对应 | 适配难度 | 说明 |
|-------------|-----------|---------|------|
| `torch.fft.rfft2` | SUPA FFT 库 | 中 | 需确认 SUPA 提供 2D RFFT |
| `torch.fft.irfft2` | SUPA IFFT 库 | 中 | 同上 |
| `ComplexMatmul2dFunction` (广播乘+reduce_sum) | SUPA batched_complex_gemm | 低 | element-wise mul + reduce_sum 直接映射 |
| `torch.complex` | br_pytorch 支持 | 低 | 标准复杂类型 |
| `torch.autograd.Function` | SUPA custom op 框架 | 低 | 等价接口 |

**关键风险点：FFT 算子。** 2D RFFT 在 GPU 上的实现因厂商而异。如果 SUPA 不直接提供 `rfft2`，需要降级方案：

```python
# Fallback: 用 1D FFT 组合实现 2D FFT
x_ft_rows = torch.fft.rfft(x, dim=-1)   # 沿宽度方向
x_ft = torch.fft.fft(x_ft_rows, dim=-2)  # 沿高度方向
```

#### PINN 模型

| PyTorch API | BIREN 对应 | 适配难度 |
|-------------|-----------|---------|
| `nn.Linear` | br_pytorch Linear | 低 |
| `torch.sin/tanh` | 标准数学库 | 低 |
| `torch.autograd.grad` | br_pytorch 支持 | 低 |
| `torch.optim.Adam` | br_pytorch Adam | 低 |

PINN 适配难度低——全部是标准神经网络算子，不依赖特殊库。

### 2. 显存预算分析

#### SpectralConv2d (256×256, batch=4, C=16, modes=16)

```
输入激活:    4 × 16 × 256 × 256 × 4B  = 16 MB
RFFT2 输出:  4 × 16 × 256 × 129 × 8B  = 16 MB (复数)
权重:        16 × 16 × 16 × 16 × 8B   = 0.5 MB
中间结果:    ~3×                        ≈ 48 MB
梯度:        ~2× 前向                   ≈ 64 MB
-------------------------------------------
峰值显存:    ~80 MB (< 8 GB 限额, 仅 1%)
```

#### PINN (batch=5000, 5层×128)

```
模型参数:    ~100K × 4B  = 0.4 MB
前向激活:    5000 × 128 × 5 × 4B = 12.8 MB
autograd图:  ~3× 前向     ≈ 40 MB
-------------------------------------------
峰值显存:    ~50 MB (< 2 GB 限额, 仅 2.5%)
```

两个任务都远低于竞赛显存限制。

### 3. 适配方案

#### 方案 A: 轻量适配（推荐用于验证）

在代码顶部添加条件导入：

```python
try:
    import br_pytorch as torch
    BIREN_GPU = True
except ImportError:
    import torch
    BIREN_GPU = False
```

operator 代码无需更改 — 广播乘 + reduce_sum 和 torch.autograd.Function 在 br_pytorch / SUPA 中原生可用。

#### 方案 B: 完整适配（用于性能评测）

对 FFT 操作添加 SUPA 专用路径：

```python
if BIREN_GPU and hasattr(torch.fft, 'supa_rfft2'):
    x_ft = torch.fft.supa_rfft2(x)
else:
    x_ft = torch.fft.rfft2(x)
```

### 4. 适配检查清单

- [ ] 安装 br_pytorch 和 SUPA 工具链
- [ ] 验证 `torch.fft.rfft2` 可用（或降级为 1D FFT 组合）
- [ ] 运行 `test_spectral.py` 全部 5 项测试
- [ ] 运行 PINN `run_pinn.py` 前向推理
- [ ] 对比 CPU baseline 和 GPU 输出的数值精度
- [ ] 使用壁仞 profiler 分析 kernel 性能

### 5. 常见问题预判

| 问题 | 症状 | 解决方案 |
|------|------|----------|
| FFT 不支持 rfft2 | AttributeError | 降级为 rfft+fft 组合 |
| complex64 精度差异 | 相对误差 > 1e-4 | 调整 tolerance，GPU 浮点精度略低 |
| autograd 图异常 | backward() 失败 | 检查 br_pytorch 版本，更新到最新 |
| 显存不足 | OOM | 减小 batch size 或 modes 数 |

---

## Outcome

完成 BIREN GPU 适配方案分析：
1. 识别出 FFT 为唯一风险点，提供了降级方案
2. 显存预算分析：两个任务分别仅占用 1% 和 2.5% 限额
3. 提供了轻量适配和完整适配两种方案
4. 制定了适配检查清单和常见问题预案
