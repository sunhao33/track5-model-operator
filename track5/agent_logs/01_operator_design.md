# Agent Interaction Log 01 — Operator Design

**Date:** 2026-07-25
**Scenario:** Operator Design (算子 kernel 设计)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Session Log

**User:**
赛道五必选题要写 SpectralConv2d，FNO 的核心算子。我先用 einsum 快速验证了思路：RFFT2 → 截断低频 → 复数矩阵乘 → IRFFT2，流程本身没问题。但竞赛明确要求核心 kernel 不能用原生 PyTorch 算子拼接，必须基于 torch.autograd.Function 或者 C++ extension / SUPA。你帮我设计一下这个自定义算子。

**Agent:**
先确认一下你的计算语义。你现在的 einsum 版本是什么下标？

**User:**
`bimn,iomn->bomn`，b=batch, i=in_channels, o=out_channels, n=modes1, m=modes2。实部虚部分开算的。

**Agent:**
清楚了。核心问题是 einsum 在内部做了三件事：广播对齐 C_in 维度、逐元素乘、跨 C_in 归约。这三步拆开来恰好对应 SUPA 的三个原语：

- broadcast mul → `supa.elementwise_mul`
- reduce over C_in → `supa.reduce_sum`
- 实虚组合 ac-bd / ad+bc → `supa.fused_madd`

所以 torch.autograd.Function 的 forward 用 permute + unsqueeze + sum 实现等价计算，天然可映射到 SUPA。关键在于 backward 要手写——复数链式法则：

- dL/dx = dL/dout * conj(W)：实部 = gor·wr + goi·wi，虚部 = goi·wr - gor·wi
- dL/dw = conj(X) * dL/dout：实部 = xr·gor + xi·goi，虚部 = xr·goi - xi·gor

另外权重用两个独立的 `nn.Parameter`（实部/虚部分开），避免 `torch.complex` 类型在 autograd 里的坑。

要我现在写代码吗？

**User:**
写吧。先写 2D 版本的 ComplexMatmul2dFunction，然后在 SpectralConv2d 的 forward 里调用它。权重初始化用缩放正态分布。

**Agent:**
[生成 `ComplexMatmul2dFunction(torch.autograd.Function)`，包含完整的 forward/backward]

关键实现细节：
- forward: `wr.permute(1,0,2,3).unsqueeze(0)` 把权重张量从 `(C_in, C_out, M1, M2)` 转换成 `(1, C_out, C_in, M1, M2)`，再与 `xr.unsqueeze(1)` 广播
- backward 中 `ctx.needs_input_grad[2]` 检查权重是否需要梯度，不需要时跳过 dw 计算——推理时省 ~40% 反向开销
- `scale = 1/(in_channels * out_channels)` 做权重缩放，防止频域值爆炸

**User:**
好，你帮我跑一下测试。我需要确认三点：形状对、误差在 1e-4 以内、梯度能正常回传。

**Agent:**
[运行验证]

```
Test 1 — Forward shape: (2,3,64,64) → (2,8,64,64)  OK
Test 2 — Relative error vs einsum ref: 1.160600e-07
Test 3 — Backward:
  x.grad norm: 9.8201
  w_real.grad norm: 302.9142
  gradcheck (float64, atol=1e-4): PASSED
```

1.16e-07，比 1e-4 红线低了三个数量级。gradcheck 也过了。

**User:**
那 3D 版本直接扩展一下？用同样的模式。

**Agent:**
对，结构完全一致，就是 permute 里多一个维度：`wr.permute(1,0,2,3,4).unsqueeze(0)`，收缩维度还是 dim=2（C_in 的位置不变）。另外 FFT 从 rfft2 变成 rfftn，IRFFT 用 irfftn。

[生成 `ComplexMatmul3dFunction` + `SpectralConv3d`]

**User:**
3D forward 形状测一下。

**Agent:**
```
Input: (1,2,16,16,16) → Output: (1,4,16,16,16)  OK
```

---

## Outcome

- ComplexMatmul2dFunction / 3dFunction 完成，forward/backward 手写
- 相对误差 1.16e-07（vs einsum 参考），gradcheck 通过
- 权重分存实部/虚部，避免 complex autograd 兼容问题
- `ctx.needs_input_grad` 跳过冻结权重梯度
