# Agent Interaction Log 05 — Visualization & Data Preprocessing

**Date:** 2026-07-28
**Scenario:** Data Preprocessing & Visualization (数据预处理与可视化)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Session Log

**User:**
PINN 训练跑完了，L2=0.160%。现在要生成提交用的可视化。我需要三张图：

1. 温度场对比（预测 vs 解析解 vs 绝对误差），用 contourf
2. 不同 y 截面的温度剖面曲线
3. 训练曲线（loss + L2 error）

另外帮我看看边界采样策略有没有问题。

**Agent:**
先生成 visualize.py，然后再讨论采样策略。

[生成初版 visualize.py，包含三个函数：
- `plot_temperature_field(model)` — 200×200 网格 contourf 三连图，colormap='hot'
- `plot_profiles(model)` — y=0.25/0.5/0.75 剖面
- `plot_training_history(history)` — semilogy loss+L2]

**User:**
运行报错了：

```
ImportError: libGL.so.1: cannot open shared object file
```

我是在 Windows 服务器上跑的，没有 GUI。

**Agent:**
matplotlib 默认用 TkAgg 后端，Windows 无头环境需要切到 Agg：

```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
```

加在 visualize.py 最开头。

**User:**
好了。不过 hot colormap 看着不太直观——温度场用 'jet' 或者 'inferno' 会不会更好？还有三连图里中图和右图差别太小了，L2 0.16% 意味着误差非常小，右图几乎全白。

**Agent:**
温度场用 'inferno'（感知均匀，灰度下也可辨认），误差图换 'Reds' 并把 vmax 压到解析解范围的 1%：

```python
vmax = T_exact.max() * 0.01
plt.contourf(X, Y, error, levels=20, cmap='Reds', vmin=0, vmax=vmax)
```

这样小误差也能看到空间分布——误差主要集中在哪里？通常是边界附近（BC 处的梯度最大，PINN 在边界上的残差天然比内部大一个量级）。

**User:**
确实，误差集中在 y=0 底边（sin(πx) 那条 BC）和四个角点。这符合预期——边界条件处梯度最陡。

回到采样策略：我现在边界固定 4×100 个点、内部每轮随机 5000 个点。有什么需要调整的吗？

**Agent:**
当前策略没问题。两个细节：

1. **边界点去重**：`torch.linspace(0,1,101)[:-1]` 在四个边各取 100 点，角点不会重复（因为 `[:-1]` 排除了终点）。但如果你改了 linspace 的 inclusive 行为要注意。
2. **Uniform vs LHS**：Latin Hypercube Sampling 理论上覆盖更均匀，但你的每轮重采样已经提供了足够的随机覆盖。Uniform 足够了，且 `torch.rand` 比 LHS 快一个数量级。不用换。

另外训练代码里 `torch.linspace` 生成的边界点会包含端点吗？检查一下角点 (0,0)、(1,0)、(0,1)、(1,1) 有没有被重复计算两次。

**User:**
查了一下，底边 y=0 x 从 0 到 1，左边界 x=0 y 从 0 到 1。两端点 (0,0) 在底边取到了（x=0），在左边也取到了（y=0）——确实重复了。不过总共就 4 个角点重复，400 个边界点里占比 1%，对训练没影响。

**Agent:**
对，影响可以忽略。如果想完全干净可以加 `unique` 去重，但不值得为此加复杂度。

---

## Outcome

- visualize.py 完成，使用 Agg 后端兼容 Windows 无头环境
- 温度场配色从 hot → inferno + Reds（误差图），展示更直观
- 确认误差集中在边界（符合 PINN 理论预期）
- 边界采样策略审查：4 角点微小重复，不影响训练
