# Agent Interaction Log 02 — Debugging & Fix

**Date:** 2026-07-25
**Scenario:** Debugging / Error Fixing (算子调试)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Interaction 1: 3D einsum 下标冲突

**User:**
SpectralConv3d 的 forward 调用时报错：`RuntimeError: einsum(): output subscript o appears more than once in the output`。

**Agent (Claude Code):**
定位到 einsum 下标字母冲突。将 M3 维度用独立字母 `p` 表示：
```python
# Before (buggy): 'bimno,ionmo->bonmo'
# After (fixed):  'bimnp,ionmp->bonmp'
```

---

## Interaction 2: torch.autograd.Function 广播维度对齐

**User:**
重写为 torch.autograd.Function 后，测试报错：
`RuntimeError: The size of tensor a (3) must match the size of tensor b (8) at non-singleton dimension 2`

**Agent (Claude Code):**
定位到 `ComplexMatmul2dFunction.forward` 中广播维度未对齐。

### Bug 分析

```python
# Buggy code:
ac = (xr.unsqueeze(1) * wr.unsqueeze(0)).sum(dim=2)
```

维度追踪（B=2, C_in=3, C_out=8, M1=8, M2=8）：
- `xr.unsqueeze(1)`: (2, 1, 3, 8, 8) — C_in 在 dim 2
- `wr.unsqueeze(0)`: (1, 3, 8, 8, 8) — C_in 在 dim 1

广播时 dim 2 的 3(C_in) ≠ 8(C_out)，维度冲突。

### Fix

```python
# Fixed: wr 需要 permute 使 C_in 对齐到 dim 2
wr_t = wr.permute(1, 0, 2, 3).unsqueeze(0)   # (1, C_out, C_in, M1, M2)
ac = (xr.unsqueeze(1) * wr_t).sum(dim=2)      # contract over C_in
```

同步修复 2D 和 3D 版本的 forward 和 backward 中所有 4 处维度对齐。

### 教训

- `unsqueeze` + broadcast 替代 einsum 时，必须显式 permute 确保收缩维度在同一位置
- 使用小尺寸张量 (M=1,2,4) 递增测试定位广播错误
- 显式 trace 每个 unsqueeze/permute 后的维度布局

---

## Outcome

所有修复后：5 项测试通过，相对误差 0.0，梯度与参考实现完全一致 (max diff = 0.0)。
