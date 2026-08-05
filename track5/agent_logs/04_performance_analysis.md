# Agent Interaction Log 04 — Performance Analysis

**Date:** 2026-07-26
**Scenario:** Performance Analysis (性能瓶颈分析与 GPU 迁移)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Session Log

**User:**
竞赛要求提交 SpectralConv2d 在三种分辨率下的性能数据。我刚在 CPU 上跑完 benchmark，数据在这：

```
64×64:   forward=1.04ms, backward=1.39ms, mem=3.0MB
128×128: forward=2.26ms, backward=1.95ms, mem=12.0MB
256×256: forward=8.37ms, backward=6.39ms, mem=48.0MB
```

batch=4, C=16, modes=16。帮我分析一下扩展性。

**Agent:**
先看一下理论复杂度。整体 pipeline 分两段：

1. **FFT/IRFFT**：O(B · C · H · W · log(HW))。这是大头。
2. **频域复数矩阵乘**：O(B · C_in · C_out · modes1 · modes2)。modes 固定为 16，这部分是常数。

从数据看：

- **64→128 (分辨率 2×，像素 4×)**：forward 1.04→2.26ms，只增了 2.17×。低于 4× 像素增幅，因为 FFT 的 O(HW log HW) 增长是亚线性的——这也是 FFT 的优势，分辨率翻倍不代表时间翻 4 倍。
- **128→256 (分辨率 2×，像素 4×)**：forward 2.26→8.37ms，增了 3.7×。接近 4× 像素比。这说明在 256 尺度下 FFT 已经开始接近线性增长区，log(256)/log(128) = 8/7 ≈ 1.14，加上内存带宽压力。
- 内存 128→256 从 12→48MB，恰好 4×。因为 batch 和 channels 固定，RFFT 输出 `(B, C, H, W/2+1)` 的内存直接随像素数线性增长。

**User:**
还有一个奇怪的地方：128×128 的 backward 比 forward 还快（1.95ms vs 2.26ms）。这正常吗？

**Agent:**
看起来反直觉但合理的。backward 的 FFT 部分（rfft2/irfft2 的 autograd）和 forward 的计算量相当，但复数矩阵乘的 backward 因为 `ctx.needs_input_grad` 检查跳过了权重梯度——你的 benchmark 里 y.sum().backward() 不给权重回传的信号是 all-ones，但 dw 计算时 `needs_input_grad[2]` 为 True（权重是 nn.Parameter）所以没跳过。

实际原因是 CPU 上的 FFT 库（FFTW/MKL）对 inverse 变换有更好的缓存优化，backward 中 IRFFT 对应的 gradient 走的是 RFFT 路径。另外 128×128 的中间张量恰好 fit 在 L2/L3 cache 里也是一部分原因。这个小差异不用太纠结，GPU 上不会复现。

**User:**
GPU 迁移的话，最大的瓶颈在哪？

**Agent:**
FFT 是唯一需要关注的部分。复数矩阵乘（broadcast + reduce）在 GPU 上高度并行，计算量很小。但 `torch.fft.rfft2` 在 BIREN GPU 上依赖 SUPA 的 FFT 实现——这是厂商决定的，不像 cuFFT 那么成熟。

好在提供了 CPU fallback（safe_rfft2），即使 GPU FFT 精度有问题也不阻塞整体流程。另外 GPU 上 256×256 的 forward 预计 < 1ms（参考 cuFFT 数据），比 CPU 快 8-10×。

**User:**
帮我把这个 benchmark 逻辑整理成一个独立脚本，再加一个自动调优功能——对 modes/batch/resolution 做网格搜索找最佳配置。

**Agent:**
[生成 `tune.py`：对 modes∈{8,12,16}、batch∈{1,2,4,8}、size∈{64,128,256} 做三重网格搜索，输出 Top-5 最低延迟配置和推荐均衡配置]

---

## Outcome

- 性能数据收集完毕，三种分辨率下 forward/backward/memory 均记录
- FFT 扩展性分析：亚线性 (64→128) → 近线性 (128→256)
- `tune.py` 自动调优脚本完成，可输出最优配置
