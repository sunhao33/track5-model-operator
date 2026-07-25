# Skill: 赛道五模型与算子开发 Agent

## 基本信息

- **Skill 名称：** track5-model-operator-dev
- **开发工具：** Claude Code (Claude Opus 4.7)
- **竞赛：** 书生国智科探挑战赛 — 赛道五：壁仞飞翔杯·模型与算子
- **日期：** 2026年7月

## Skill 功能描述

本 Skill 封装了赛道五开发过程中使用的 AI Agent 辅助开发能力，涵盖算子设计、模型搭建、调试优化、性能分析和可视化全流程。

## Agent 能力矩阵

| 能力域 | 描述 | 交互日志 |
|--------|------|----------|
| 算子 kernel 设计 | SpectralConv2d 频域复数矩阵乘的 torch.autograd.Function 实现 (映射 SUPA kernel) | Log 01 |
| 算子调试/优化 | 广播乘维度对齐错误的诊断与修复 | Log 02 |
| 模型架构选型 | PINN 的网络深度/宽度/激活函数/tanh vs sin 选型 | Log 03 |
| 性能瓶颈分析 | FFT 扩展性分析、CPU→GPU 迁移路径 | Log 04 |
| 数据预处理与可视化 | 边界采样策略、contourf 可视化方案 | Log 05 |
| BIREN GPU 适配 | PyTorch → br_pytorch API 映射与 SUPA 算子对照 | Log 06 |

## 使用方式

### 算子开发
```
用户: 实现 SpectralConv2d 算子，核心 kernel 使用 torch.autograd.Function
Agent: 设计 RFFT→截断→ComplexMatmul2dFunction (广播乘+reduce_sum)→IRFFT 流程，映射 SUPA 原语
```

### 模型训练
```
用户: 设计 PINN 求解热传导方程
Agent: 推荐 sin 激活 + Adam + L-BFGS 两阶段训练策略
```

### 调试
```
用户: 3D 版本报错 / 广播维度不匹配
Agent: 定位维度对齐问题 (permute + unsqueeze)，修复为正确的 broadcast 模式
```

### BIREN GPU 适配
```
用户: 适配壁仞 GPU
Agent: 提供 API 映射表、显存估算、适配检查清单
```

## 安装与依赖

```bash
pip install -r requirements.txt
```

## 运行命令

### 算子测试
```bash
cd spectral_conv2d
python test_spectral.py
```

### PINN 训练
```bash
cd pinn
python run_pinn.py
```

### BIREN GPU 适配（壁仞环境）
```bash
# 替换 import torch 为 import br_pytorch as torch
# 参见 biren/adaptation_guide.md
```

## 工程实践

1. **模块化设计：** 算子、模型、训练、可视化各自独立模块
2. **可复现性：** 固定随机种子，提供解析解验证
3. **GPU 适配：** 提供 PyTorch → br_pytorch 的完整映射表和适配层代码
4. **Agent 协作：** 5+ 段有效交互日志覆盖全部 6 种场景
