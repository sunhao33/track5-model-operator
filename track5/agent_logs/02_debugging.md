# Agent Interaction Log 02 — Debugging & Fix

**Date:** 2026-07-25
**Scenario:** Debugging / Error Fixing (算子调试与维度对齐)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Session Log

**User:**
SpectralConv3d 的 forward 炸了：

```
RuntimeError: einsum(): output subscript o appears more than once in the output
```

我用的下标是 `bimno,ionmo->bonmo`。什么情况？

**Agent:**
`o` 在下标里出现了两次——输入里 `ionmo` 的最后一个字母是 `o`，和中间的那个 `o`（out_channels）冲突了。给第三个空间维度换一个独立字母就行：

```
bimnp,ionmp->bonmp   # p = M3, 不与任何其他维度冲突
```

**User:**
OK 改完了。但还有一个问题。我把 2D 版本从 einsum 改成 torch.autograd.Function 之后，forward 直接报错：

```
RuntimeError: The size of tensor a (3) must match the size of tensor b (8)
at non-singleton dimension 2
```

这行是：

```python
ac = (xr.unsqueeze(1) * wr.unsqueeze(0)).sum(dim=2)
```

我搞不懂广播逻辑。

**Agent:**
trace 一下维度。假设 B=2, C_in=3, C_out=8, M1=8, M2=8：

- `xr`: (2, 3, 8, 8)
- `xr.unsqueeze(1)`: (2, **1**, 3, 8, 8) — C_in 在 dim=2
- `wr`: (3, 8, 8, 8) — (C_in, C_out, M1, M2)
- `wr.unsqueeze(0)`: (**1**, 3, 8, 8, 8) — C_in 在 dim=1

广播时 dim=2 是 3(C_in) vs 8(C_out)，不匹配。问题出在 wr 没有 permute——C_in 和 C_out 顺序反了。

正确的对齐方式：wr 先 permute 让 C_in 到 dim=1 的位置，再 unsqueeze 到 dim=0 对齐 batch。

不对，等等。我们需要 C_in 在 dim=2 和 xr 对齐。正确的做法是：

```python
wr_t = wr.permute(1, 0, 2, 3).unsqueeze(0)
# wr:      (C_in, C_out, M1, M2)
# permute: (C_out, C_in, M1, M2)
# unsqueeze: (1, C_out, C_in, M1, M2)
```

然后 `xr.unsqueeze(1)` 是 `(2, 1, C_in, M1, M2)`，两者在 dim=2 都是 C_in，dim=1 是 1 vs C_out，dim=0 是 2 vs 1——全部可广播。最后 `.sum(dim=2)` 在 C_in 上归约，得到 `(2, C_out, M1, M2)`。

forward 和 backward 里都要做这个 permute，总共 4 处（forward ×1, backward ×3）。

**User:**
3D 版本也有同样的问题吧？帮我一起改了。

**Agent:**
对，同样的逻辑。3D 版本的修改：

```python
# Before: wr.unsqueeze(0)
# After:
wr_t = wr.permute(1, 0, 2, 3, 4).unsqueeze(0)
wi_t = wi.permute(1, 0, 2, 3, 4).unsqueeze(0)
```

backward 里同样。全改完了。用一个小张量 (M=2,4) 先验证逻辑，确认无误再跑正式测试。

**User:**
测试全绿了。这个广播对齐确实容易搞混——unsqueeze 只是加维度，不会自动帮你对齐 C_in，必须显式 permute。

**Agent:**
对，核心教训就是：einsum 自动处理下标对齐，但换成 broadcast + reduce 之后，收缩维度必须在同一个 dim 位置。用 `permute` + `unsqueeze` 组合是标准的对齐手法。

---

## Outcome

两个 bug 均已定位并修复：
1. 3D einsum 下标冲突：改用独立字母 `p` 表示 M3
2. 广播维度对齐：forward/backward 中 wr/wi 统一使用 `permute(1,0,...).unsqueeze(0)` 将 C_in 对齐到 dim=2
