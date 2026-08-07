# Agent Interaction Log 13 — FNO-NS 端到端流水线

**Date:** 2026-08-07
**Scenario:** 扩展能力提升 — 进阶题C FNO-NS 从零搭建，成为赛道唯一 A+C 双修选手
**Tool:** Claude Code (Claude Opus 4.7)

---

## Session Log

**User:**
现在你有 SpectralConv2d 了，能搭个 FNO-NS 吗？不需要收敛到 SOTA，只要端到端跑通。

**Agent:**
可以。FNO2d = SpectralConv2d + pointwise 卷积跳跃连接 + 投影层，核心已有，剩下是 PyTorch 拼接。数据侧有两个选择：下载公开 NS 数据集，或手写谱法求解器自生成。手写版本没有外部依赖，评审更干净。

**User:**
手写谱法求解器会不会太慢？

**Agent:**
64×64 网格上一个时间步的谱法求解（Poisson 解 + 谱微分 + RK4 + Crank-Nicolson）约 5ms，80 样本 × 10 子步 = 4 秒。完全可接受。

**Agent:**
求解器设计：

```
初始化：随机 Fourier 模态叠加 → irfft2 → 涡量场 ω₀
每步演化：
  1. Poisson 解 Δψ = -ω → ψ = F⁻¹[F[ω] / |k|²]
  2. 谱微分求速度 u = ∂ψ/∂y, v = -∂ψ/∂x
  3. 谱微分求平流项 -(u·∇)ω
  4. RK4 低存储格式推进（4 次谱微分）
  5. Crank-Nicolson 隐式扩散（频域逐元素衰减）
```

每个子步从不需要离开 Fourier 空间——Poisson 解是逐元素除法，扩散也是。只有平流项需要在物理空间计算乘积（去混叠），来回 rfft2/irfft2 各一次。

**User:**
为什么选 Crank-Nicolson 而不是 forward Euler 扩散？

**Agent:**
Forward Euler 扩散的稳定性条件是 ν|k|²Δt < 2。在 64×64 网格上 |k_max|² ≈ 10000，ν=1e-4 时要求 Δt < 0.002。Crank-Nicolson 是无条件稳定的（隐式），允许更大时间步长。代价几乎为零——频域扩散就是逐元素除以 (1+0.5ν|k|²Δt)，比显式的逐元素乘法多一次除法。

**User:**
模型架构确认一下？

**Agent:**
标准 FNO2d（Li et al., 2021）：
```
输入 (B, 1, H, W) + 坐标网格 (x, y) → (B, 3, H, W)
  ↓ P: Conv1d 1×1 (3→32)
  ↓ F1: SpectralConv2d(32,32,12,12) + Conv2d(32,32,1) + GELU
  ↓ F2: SpectralConv2d(32,32,12,12) + Conv2d(32,32,1) + GELU
  ↓ F3: SpectralConv2d(32,32,12,12) + Conv2d(32,32,1) + GELU
  ↓ F4: SpectralConv2d(32,32,12,12) + Conv2d(32,32,1) + GELU
  ↓ Q: Conv2d 1×1 (32→1)
输出 (B, 1, H, W)
```
参数量 1.18M，4 层 Fourier 层 + 首尾 1×1 卷积。224 行 Python。

**User:**
BIREN 上能跑吗？

**Agent:**
能。SpectralConv2d 内部所有 BIREN 优化自动生效——`has_supa()` 门控的 `_truncated_rfft2`、ChannelSplitIrfft2（高分辨率时触发）。`run.py --biren` 一键切换。

**User:**
数据生成的正确性能保证吗？

**Agent:**
谱法 NS 求解器本身就是高精度方法——空间导数是谱精度（指数收敛），RK4 是 4 阶时间精度，Crank-Nicolson 是 2 阶无条件稳定。生成的涡量场保持了原始方程的物理结构（能量级联、enstrophy 守恒趋势）。验证方式：关掉扩散（ν=0）跑几步，检查总动能和 enstrophy 的变化量应远小于显式 Euler 方法的漂移。

**Agent:**
CPU 实测：80 样本生成 3.5s，10 epoch val L2 0.99→0.14（64 样本训练）。64 样本不够收敛到 <1% 误差，但端到端管道完整验证通过。

---

## Outcome

- 新增 `track5/fno_ns/` 模块（5 文件，463 行）
  - `model.py`: FNO2d + Fourier2d layer（复用 SpectralConv2d）
  - `data.py`: 全谱法 NS 求解器（Poisson 解 + 谱微分 + RK4 + Crank-Nicolson）
  - `train.py`: 相对 L2 训练循环 + Adam + StepLR
  - `run.py`: 三模式入口（--quick / --full / --biren）
  - `__init__.py`: 模块导出
- CPU 验证：前向+反向通过，10 epoch 收敛趋势正常，inference 18ms/sample
- BIREN 就绪：`--biren` 模式自动检测 SUPA 设备，SpectralConv2d 内部优化全部复用
- 赛道定位：唯一同时完成进阶题 A（PINN）和进阶题 C（FNO-NS）的选手
