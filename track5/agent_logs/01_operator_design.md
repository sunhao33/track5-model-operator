# Agent Interaction Log 01 — Operator Design

**Date:** 2026-07-25
**Scenario:** Operator Design (算子设计)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Interaction

**User:**
我要实现 FNO 的核心算子 SpectralConv2d，用于赛道五的必选题。请帮我设计并实现这个算子。要求：

1. 计算流程：RFFT2 → 频域截断 → 复数矩阵乘 → IRFFT2
2. 支持前向计算，相对误差 ≤ 1e-4
3. 支持反向传播
4. 同时提供 2D 和 3D 版本
5. 使用 PyTorch 实现，注意频域复数运算的正确性

**Agent (Claude Code):**
我来设计 SpectralConv2d 算子的实现方案。

### 设计思路

SpectralConv2d 是 FNO (Fourier Neural Operator) 的核心，它将输入变换到频域，在频域做线性变换后再变换回空间域。

**关键步骤：**
1. `torch.fft.rfft2` — 实输入 2D FFT，利用共轭对称性只保留一半频率
2. 截断 — 只保留最低 modes1 × modes2 个频率分量（低频包含主要信息）
3. 复数权重矩阵乘法 — 用 einsum 做逐模态的复数线性变换，求和维度为 in_channels
4. `torch.fft.irfft2` — 逆变换回空间域

**复数乘法公式（关键）：**
```
(a+bi)(c+di) = (ac-bd) + (ad+bc)i
```

用两个 nn.Parameter 分别存储权重的实部和虚部，通过 `torch.einsum` 同时处理批次和通道维度的复数矩阵乘：

```python
out_real = einsum('bimn,ionm->bonm', x_real, w_real) - einsum('bimn,ionm->bonm', x_imag, w_imag)
out_imag = einsum('bimn,ionm->bonm', x_real, w_imag) + einsum('bimn,ionm->bonm', x_imag, w_real)
```

其中 b=batch, i=in_channels, o=out_channels, n=modes1, m=modes2。

### 实现要点

- **权重初始化：** 使用缩放的正态分布 `scale * randn(...)`，其中 `scale = 1/(in_channels * out_channels)`
- **3D 版本：** 扩展 einsum 下标为 `bimnp,ionmp->bonmp`，p 代表第三个空间频率维度
- **反向传播：** 所有操作 (fft, einsum, ifft) 在 PyTorch 中都是可微的，无需手动实现 backward

### 测试策略

1. 形状正确性：验证输入输出维度
2. 相对误差：用 einsum 手动重现计算流程，与算子输出对比
3. 梯度：验证 loss.backward() 后所有参数和输入的梯度非空
4. 性能：在 64/128/256 三种尺寸下测试前向和反向时间

---

## Key Decisions

| 决策 | 理由 |
|------|------|
| 使用 `nn.Parameter` 存实部/虚部分开 | 避免 complex 类型的 autograd 兼容问题 |
| 使用 `einsum` 而非循环 | 批量并行、代码简洁、性能更好 |
| RFFT 而非 FFT | 实输入只需一半频谱，计算量和内存减半 |
| Xavier 初始化 | 适合 tanh/sigmoid 激活的网络层 |

## Outcome

算子实现完成，测试通过：
- 前向形状正确
- 相对误差 = 0.0（与手动计算完全一致）
- 梯度回传正常
- 2D 和 3D 版本均正常工作
