# Agent Interaction Log 05 — Visualization & Data Preprocessing

**Date:** 2026-07-25
**Scenario:** Data Preprocessing & Visualization (数据预处理/可视化)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Interaction

**User:**
PINN 训练完成后需要生成可视化结果用于竞赛提交。请帮我生成：
1. 预测温度场 vs 解析解对比图
2. 误差分布热力图
3. 不同 y 截面的温度剖面
4. 训练损失和 L2 误差曲线

另外帮我设计边界采样和数据预处理策略。

**Agent (Claude Code):**
我来设计可视化方案和数据预处理流程。

### 数据预处理

**边界点采样策略：**
- 四个边界各采样 100 个点（不含重复角点）
- 使用 `torch.linspace(0, 1, 101)[:-1]` 确保均匀覆盖
- 计算每个边界点的解析解作为监督信号

```python
# Bottom: T(x,0) = sin(pi*x)
# Top:    T(x,1) = 0
# Left:   T(0,y) = 0
# Right:  T(1,y) = 0
```

**内部配置点采样：**
- 每轮随机采样 10,000 个点，使用 `torch.rand` 均匀分布
- 这里有个微妙的预处理选择：Uniform vs Latin Hypercube Sampling (LHS)
  - LHS 理论上覆盖更均匀，但均匀采样在实践中已足够
  - 选择 Uniform：简单、快速，每轮重采样已提供足够的多样性

### 可视化生成

**1. 温度场对比 (contourf)**

使用 `matplotlib.pyplot.contourf` 在 200×200 网格上绘制：
- 左图：PINN 预测 T(x,y)
- 中图：解析解 T(x,y)
- 右图：|T_pred - T_exact| 绝对误差

颜色映射选择 `hot`（温度物理直觉）和 `Reds`（误差强度）。

**2. 温度剖面**

在 y = 0.25, 0.5, 0.75 三个截面处绘制 T(x) 曲线：
- 红色实线：PINN 预测
- 蓝色虚线：解析解
- 可视化模型在中间区域（远离边界）的精度

**3. 训练曲线**

- Loss 图（semilogy）：
  - 总损失（黑色）
  - PDE 损失（红色虚线）
  - BC 损失（蓝色虚线）
- L2 误差图（semilogy）：
  - 绿色实线 + 1% 阈值参考线（红色虚线）

### matplotlib 后端选择

在 Windows 无头环境下，使用 `matplotlib.use('Agg')` 非交互式后端。

### 完整可视化输出

```
pinn/
  temperature_field.png       # 温度场三连图
  temperature_profiles.png    # 截面温度剖面
  summary_card.png            # 训练概览卡片（损失 + 误差曲线）
```

---

## Outcome

三张可视化图生成完毕：
1. 温度场对比清晰展示 PINN 预测与解析解高度一致
2. 绝对误差集中在边界附近（符合 PINN 特征：BC 处误差略大）
3. 训练曲线显示 PDE 和 BC 损失平稳下降，L2 误差收敛到 1% 以下
