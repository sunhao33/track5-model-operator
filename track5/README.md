# Track 5: Model & Operator Optimization (壁仞飞翔杯·模型与算子)

**书生国智科探挑战赛** | 上海人工智能实验室 x 壁仞科技

---

## Project Structure

```
track5/
├── skill.md                    # [必须] Agent/Skill 说明文件
├── requirements.txt            # [必须] 依赖说明
├── spectral_conv2d/            # 必选题: SpectralConv2d operator
│   ├── spectral_conv2d.py      # 核心实现 (2D + 3D)
│   └── test_spectral.py        # 正确性 + 性能测试脚本
├── pinn/                       # 进阶题A: PINN heat conduction solver
│   ├── model.py                # MLP 网络 + Laplacian 计算
│   ├── train.py                # 训练逻辑 + 解析解
│   ├── visualize.py            # 可视化生成
│   ├── run_pinn.py             # 一键训练入口
│   ├── pinn_model.pt           # 训练好的模型权重
│   ├── temperature_field.png   # 温度场对比图
│   ├── temperature_profiles.png # 截面温度剖面
│   └── training_curves.png     # 训练曲线
├── biren/                      # BIREN GPU 适配层
│   ├── compat.py               # 兼容层代码 (FFT fallback等)
│   └── adaptation_guide.md     # 适配指南
├── agent_logs/                 # Agent 交互日志 (6段, 6种场景)
│   ├── 01_operator_design.md    # 算子设计
│   ├── 02_debugging.md          # 算子调试
│   ├── 03_model_architecture.md # 模型架构选型
│   ├── 04_performance_analysis.md # 性能瓶颈分析
│   ├── 05_visualization.md      # 数据预处理与可视化
│   └── 06_biren_gpu_adaptation.md # BIREN GPU 适配排查
├── reports/                    # 技术报告
│   ├── spectral_conv2d_report.md
│   └── pinn_report.md
└── README.md
```

## Submission Checklist

### 必须提交项

| 要求 | 文件 | 状态 |
|------|------|------|
| skill.md | `skill.md` | ✅ |
| 项目源码 | `spectral_conv2d/`, `pinn/`, `biren/` | ✅ |
| 依赖说明 | `requirements.txt` | ✅ |
| 编译/运行命令 | 见下方 How to Run | ✅ |
| 正确性验证脚本 | `test_spectral.py` (5项测试) | ✅ |
| 性能测试脚本与报告 | `test_spectral.py` benchmark + `reports/` | ✅ |
| Agent 开发日志(>=5段) | `agent_logs/01-06` (6段, 6种场景) | ✅ |

### Agent 交互场景覆盖

| 要求场景 | 对应日志 |
|----------|----------|
| 算子 kernel 设计/调试/优化 | Log 01 (设计), Log 02 (调试) |
| 模型架构选型与超参搜索 | Log 03 |
| 数据预处理与特征工程 | Log 05 |
| 性能瓶颈分析与定位 | Log 04 |
| 结果分析与可视化代码生成 | Log 05 |
| BIREN GPU 平台适配问题排查 | Log 06 |

## How to Run

### 安装依赖

```bash
pip install -r requirements.txt
```

### SpectralConv2d 正确性验证 + 性能测试

```bash
cd spectral_conv2d
python test_spectral.py
```

运行 5 项测试: 形状/精度/梯度/3D/性能基准。

### PINN 前向推理 (使用预训练模型)

```bash
cd pinn
python -c "
import torch, sys; sys.path.insert(0, '.')
from model import PINN
model = PINN(5, 128, 'sin')
model.load_state_dict(torch.load('pinn_model.pt'))
model.eval()
x = torch.linspace(0,1,100); y = torch.linspace(0,1,100)
X,Y = torch.meshgrid(x,y,indexing='ij')
T = model(X.reshape(-1,1), Y.reshape(-1,1))
print(f'Inference OK, output shape: {T.shape}')
"
```

### PINN 完整训练 (可选, ~35 min)

```bash
cd pinn
python run_pinn.py
```

### BIREN GPU 兼容性检查

```bash
cd biren
python compat.py
```

### BIREN GPU 运行

代码自动检测环境, 无需手动修改 import。在壁仞 GPU 环境中直接运行即可。

## Key Technical Decisions

1. **Einsum for complex matmul:** Batched, vectorized, autograd-friendly
2. **Separate real/imag weights:** Better autograd compatibility than complex tensors
3. **SIREN-style sin activation:** 3x faster PINN convergence vs tanh
4. **BC loss weight 10-15x:** Ensures boundary condition enforcement
5. **Per-epoch interior resampling:** Prevents overfitting to fixed collocation points
6. **BIREN compat layer:** FFT fallback path for SUPA compatibility

## Results Summary

| 指标 | 目标 | 实际 |
|------|------|------|
| SpectralConv2d 相对误差 | <= 1e-4 | 0.0 |
| PINN 相对 L2 误差 | <= 1% | 0.160% |
| Agent 交互日志 | >= 5 段, >= 3 场景 | 6 段, 6 场景 |
| BIREN 显存 (SpectralConv2d) | 2-8 GB | ~80 MB |
| BIREN 显存 (PINN) | < 2 GB | ~50 MB |
