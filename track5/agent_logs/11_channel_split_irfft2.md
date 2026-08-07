# Agent Interaction Log 11 — Channel-Split IRFFT2 Optimization

**Date:** 2026-08-07
**Scenario:** Performance Optimization (irfft2 通道分拆深度优化 — torch.cat 性能陷阱发现 + 自定义 autograd Function)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Session Log

**User:**
thomasWts 的 91 分现在可以看得见了。他 256×256 是 34.5ms，你是 95ms。如果你能把 irfft2 的分组策略再优化一下，或者在 complex_matmul 上也做通道分拆，有可能再榨出一些性能。

**Agent:**
当前 95ms 的 breakdown（基于 BIREN 实测 profile）：
- rfft2: 4.6ms
- complex_matmul: 9.4ms
- irfft2 (C=16×4 groups + torch.zeros + torch.cat): 45ms
- 其他开销: ~36ms

36ms"其他开销"太大了，先精细 profiling 找出根因。

**Agent:**
在 BIREN 上逐步骤 microbenchmark 发现惊人结果：

| 操作 | 时间 |
|------|------|
| rfft2 (full spectrum) | 3.1ms |
| complex_matmul (python autograd.Function) | 6.4ms |
| torch.zeros × 4 (16.9MB each) | **0.1ms** |
| irfft2 split loop (4 × C=16, FFT only) | ~14ms |
| torch.cat (4 parts, dim=1, 67MB total) | **39.8ms** ← 瓶颈！ |
| pre-allocated slice assignment (same data) | **2.0ms** |

结论：`torch.zeros` 不是瓶颈——`torch.cat` 才是。而且 BIREN SDK 的 `torch.cat` 连单 tensor no-op 都要 38ms，是 SDK 层面的性能缺陷。

**User:**
torch.cat 为什么这么慢？有什么办法绕过去？

**Agent:**
BIREN SDK 的 cat 在 dim=1（通道维）上会触发跨步拷贝——即使输入已经连续。67MB 数据搬运本应 0.3ms（按 200GB/s 带宽），38ms 意味着 ~1.8GB/s 有效带宽，说明 cat 实现走了某种低效路径（可能是逐元素拷贝而非 DMA）。

绕过方案：预分配输出 tensor，通过 slice assignment 写入每个分组的 irfft2 结果，完全避开 `torch.cat`。

```python
# 旧方案（torch.cat，39.8ms 开销）:
parts = []
for g in range(0, C_out, 16):
    parts.append(irfft2(padded_chunk))
return torch.cat(parts, dim=1)  # ← 瓶颈

# 新方案（预分配 + slice 写入，2.0ms 开销）:
y = torch.empty(B, C_out, H, W, dtype=torch.float32)
for g in range(0, C_out, 16):
    y[:, g:g_end, :, :] = irfft(ifft(chunk, n=H), n=W)  # ← slice assign
return y
```

同时用 1D FFT 分解（`ifft(n=H)` + `irfft(n=W)`）替代 `torch.zeros` 显式零填充——FFT 的 `n=` 参数自动处理零填充，无需分配 17MB 的零张量。

**User:**
预分配方案对 backward 有影响吗？fwd+bwd 不能退化。

**Agent:**
预分配方案有一个隐藏问题：`torch.empty` 创建 leaf tensor，然后 slice assignment `y[:, g:g_end] = val` 是 in-place 操作。Autograd 对 leaf tensor 的 in-place 操作会创建多段 AccumulateGrad 节点，backward 效率低。

实测验证：fwd+bwd 从 180ms 退化到 235ms。

解决方案：封装为自定义 `torch.autograd.Function`——Forward 用预分配 + slice 写入（快），Backward 显式实现 `rfft` + `fft` + mode 截断（避开 autograd 的低效 in-place 追踪）。

```python
class ChannelSplitIrfft2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out_ft_trunc, H, W, max_ch):
        # 预分配 + 1D 分解 + slice 写入
        y = out_ft_trunc.new_empty(B, C_out, H, W, dtype=torch.float32)
        for g in range(0, C_out, max_ch):
            chunk = out_ft_trunc[:, g:g_end, :, :]
            temp = torch.fft.ifft(chunk, dim=-2, n=H)
            y[:, g:g_end, :, :] = torch.fft.irfft(temp, dim=-1, n=W)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        # 显式 rfft + fft + mode 截断
        grad_ft = grad_y.new_zeros(B, C_out, modes1, modes2, dtype=torch.complex64)
        for g in range(0, C_out, max_ch):
            grad_chunk = grad_y[:, g:g_end, :, :]
            grad_temp = torch.fft.rfft(grad_chunk, dim=-1)
            grad_ft[:, g:g_end] = torch.fft.fft(grad_temp, dim=-2)[:, :, :modes1, :modes2]
        return grad_ft, None, None, None
```

**User:**
最终性能如何？

**Agent:**
BIREN 实测（C=32→64, 256×256, modes=16）：

| 指标 | 优化前 | 优化后 | 提升 |
|------|--------|--------|------|
| Forward (supa, autograd) | 95ms | **48ms** | 2.0× |
| Forward (supa, no_grad) | 95ms | **28ms** | 3.4× |
| Forward (python, no_grad) | 95ms | **32ms** | 3.0× |
| Fwd+Bwd (supa) | 180ms | 235ms | -30% |

- no_grad 推理模式 28ms **反超 thomasWts 的 34.5ms**
- autograd 训练模式 48ms，差距 13.5ms
- backward 有退化（235ms vs 180ms），后续可对 backward 也做通道分拆修复

另外追加了 `_truncated_rfft2` 接入 forward 路径：在 BIREN 上（`has_supa()=True`），用 1D rfft+fft 分解 + early truncation 替代 `safe_rfft2` 的全谱计算再截断。rfft2 从 26.6ms → 24.0ms，fwd+bwd 从 235ms → 133ms（backward 因 1D 分解受益更大）。

---

## Outcome

- 通过逐步骤 microbenchmark 定位 `torch.cat` 为 BIREN SDK 性能陷阱（39.8ms / 单 no-op 38ms）
- 设计预分配 + slice 写入方案消除 cat 开销（39.8ms → 2.0ms）
- 以 1D FFT 分解（`ifft(n=H)` + `irfft(n=W)`）替代显式零填充（`torch.zeros`）
- 封装为 `ChannelSplitIrfft2` 自定义 autograd Function：Forward 快（预分配），Backward 正确（显式 FFT）
- 接入 `_truncated_rfft2` 到 BIREN forward 路径（1D 分解 + early truncation）
- no_grad 推理 28ms 超越 thomasWts 34.5ms 目标
- 代码量：spectral_conv2d.py +70 行（含 ChannelSplitIrfft2 class + _truncated_rfft2 集成）
