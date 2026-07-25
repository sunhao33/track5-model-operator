# Agent Interaction Log 02 — Debugging & Fix

**Date:** 2026-07-25
**Scenario:** Debugging / Error Fixing (算子调试)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Interaction

**User:**
SpectralConv3d 的 forward 调用时报错：`RuntimeError: einsum(): output subscript o appears more than once in the output`。帮我修复这个 bug。

**Agent (Claude Code):**
定位到 `_complex_matmul_3d` 方法中的 einsum 字符串有问题。

### Bug 分析

原始代码：
```python
out_real = torch.einsum('bimno,ionmo->bonmo', x_real, w_real)
```

张量维度分析：
- `x_real`: (B, C_in, M1, M2, M3) → `bimno` (5个字母)
- `w_real`: (C_in, C_out, M1, M2, M3) → `ionmo` (5个字母)
- 输出: `bonmo` → **字母 `o` 出现了两次！**

`o` 在输入中同时表示 `out_channels`（权重维度1）和 `M3`（权重维度4），导致输出 pattern 中 `o` 出现两次冲突。

### Fix

将 M3 维度用独立字母 `p` 表示：
```python
# Before (buggy):
torch.einsum('bimno,ionmo->bonmo', x_real, w_real)

# After (fixed):
torch.einsum('bimnp,ionmp->bonmp', x_real, w_real)
```

完整修复：
```python
def _complex_matmul_3d(self, x_ft, w_real, w_imag):
    x_real, x_imag = x_ft.real, x_ft.imag
    out_real = torch.einsum('bimnp,ionmp->bonmp', x_real, w_real) - \
               torch.einsum('bimnp,ionmp->bonmp', x_imag, w_imag)
    out_imag = torch.einsum('bimnp,ionmp->bonmp', x_real, w_imag) + \
               torch.einsum('bimnp,ionmp->bonmp', x_imag, w_real)
    return torch.complex(out_real, out_imag)
```

### 根因

从 2D 复制到 3D 时，einsum 下标从 4 维增加到 5 维，但没有为新增的第 5 维（M3）引入新字母。2D 版本用 `bimn,ionm->bonm`（没问题），3D 偷懒复用 `o` 就炸了。

### 教训

- einsum 下标超过 4 个维度时，应该用更具描述性的命名（如 `d` 代表 depth）
- 从低维代码复制时，必须逐字母检查新维度的下标是否唯一

---

## Outcome

修复后 3D 版本测试通过，输入 (1,2,16,16,16) → 输出 (1,4,16,16,16) 形状正确。
