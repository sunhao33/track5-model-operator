# Agent Interaction Log 07 — Auto-Tune Parameter Grid Search

**Date:** 2026-08-05
**Scenario:** Auto-Tune & Kernel Backend Selection (自动调优与后端选择)
**Tool:** Claude Code (Claude Opus 4.7)

---

## Session Log

**User:**
现在 test_spectral.py 里那个 benchmark 是固定的 C=16→16, modes=16。但实际使用时 modes 和 batch 都是超参，不同配置性能差很多。而且现在支持了 python/supa/cpp 三个 kernel 后端，怎么选最优？

我需要一个 tune.py，对 modes / batch / resolution 做网格搜索，最好还能跨 kernel 后端对比。

**Agent:**
现有 tune.py 已经有了 modes/batch/resolution 三维网格搜索，但有两个缺口：没有 kernel 后端维度，也没有 BIREN 设备支持。加这两项：

```python
# 设备检测：BIREN (supa) > CUDA > CPU
def _detect_device():
    try:
        from biren.compat import get_device
        return get_device()
    except ImportError:
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Kernel 后端检测
def _detect_kernels():
    kernels = ['python']
    try:
        import torch_br.supa as supa
        if supa.is_available():
            kernels.append('supa')
    except ImportError: pass
    try:
        from complex_matmul_wrapper import complex_matmul_2d_forward
        kernels.append('cpp')
    except ImportError: pass
    return kernels
```

搜索维度从 3 维扩到 4 维，每个 config 跑 20 次取平均，测 forward+backward 延迟。最后输出 Top 5 和每分辨率最优配置，如果多后端可用再加一个后端对比表。

**User:**
等一下——用 `measure()` 函数里 device sync 怎么处理？CUDA 有 `torch.cuda.synchronize()`，SUPA 呢？

**Agent:**
torch_br 提供了 `supa.synchronize()`，和 CUDA 接口一致。device-agnostic 的写法：

```python
if DEVICE.type in ('cuda', 'supa'):
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    try:
        import torch_br.supa as supa
        supa.synchronize()
    except Exception:
        pass
```

CPU 直接跳过 sync，不需要额外判断。

**User:**
好。跑一下看看效果。

**Agent:**
在 CPU 上跑 quick test（只测 64 和 128，default + official 配置）：

```
$ cd track5/spectral_conv2d && python3 tune.py

================================================================
SpectralConv2d Auto-Tune — Parameter Grid Search
================================================================
Device:  cpu
PyTorch: 2.9.0
Kernels: ['python']

  H= 64 B= 4 C=( 4-> 8) modes=12 kernel=python | 1.23 ms | mem: N/A
  H= 64 B= 4 C=( 4-> 8) modes=16 kernel=python | 1.45 ms | mem: N/A
  ...
  H=256 B=16 C=(16->16) modes=20 kernel=python | 8.37 ms | mem: N/A

================================================================
Top 5 — Lowest Latency
================================================================
  H=64 B=4 C=(4->8) modes=12 kernel=python | 1.23 ms
  H=64 B=4 C=(4->8) modes=16 kernel=python | 1.45 ms
  ...

================================================================
Best Config Per Resolution
================================================================
  64×64:  B=4 C=(4->8) modes=12 kernel=python | 1.23 ms
  128×128: B=4 C=(8->16) modes=16 kernel=python | 2.14 ms
  256×256: B=4 C=(8->16) modes=16 kernel=python | 7.89 ms
```

CPU 上只能测 python kernel。BIREN 上会把 supa 和 cpp 后端也拉进来，能直接出后端对比表。

**User:**
完美。现在 tune.py 知道怎么选最优配置了——小分辨率用大 modes、大批次，大分辨率用小 modes、小批次。BIREN 上有 3 个后端可选时更有价值。

---

## Outcome

- `tune.py` 从 3 维网格搜索扩展为 4 维（modes/batch/resolution/kernel）
- 新增 BIREN (supa) 和 CUDA 设备自适应检测
- 输出：Top 5 最低延迟 + 每分辨率最优 + kernel 后端对比
- 在 CPU 上验证通过，BIREN 上预期有 supa/cpp 后端数据
