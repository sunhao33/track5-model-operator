"""
SpectralConv2d / SpectralConv3d — FNO 核心算子

计算流程: RFFT -> 频域截断 -> 复数矩阵乘 -> IRFFT
参考: Fourier Neural Operator for Parametric PDEs (Li et al., 2021)

核心 kernel (复数矩阵乘) 使用 torch.autograd.Function 实现,
提供显式前向/反向以适配 SUPA / torch.extension 迁移。
"""

import os as _os
import sys as _sys
import torch
import torch.nn as nn

# ---- BIREN FFT compatibility layer ----
# Wire safe FFT functions from biren/compat.py so SpectralConv2d/3d
# auto-adapt to BIREN GPU (torch_br + SUPA) when available.
# Falls back to standard torch.fft on CPU / CUDA.
_PARENT_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PARENT_DIR not in _sys.path:
    _sys.path.insert(0, _PARENT_DIR)

try:
    from biren.compat import safe_rfft2, safe_irfft2, safe_rfftn, safe_irfftn
except ImportError:
    safe_rfft2  = torch.fft.rfft2
    safe_irfft2 = torch.fft.irfft2
    safe_rfftn  = torch.fft.rfftn
    safe_irfftn = torch.fft.irfftn


# ============================================================
# 核心 Kernel: 频域复数矩阵乘法
# 使用 torch.autograd.Function 实现，提供显式 forward/backward
# ============================================================

class ComplexMatmul2dFunction(torch.autograd.Function):
    """
    频域复数矩阵乘法 — 2D 版本

    计算: out_{b,o,n,m} = sum_i x_{b,i,n,m} * w_{i,o,n,m}

    einsum 语义: bimn,iomn->bomn  (contract over i=C_in)

    SUPA 映射:
      实部/虚部逐元素乘 -> SUPA element-wise mul
      跨 in_channel 求和  -> SUPA reduce_sum
      实虚组合          -> SUPA fused multiply-add

    Tensor shapes:
      x:    (B, C_in,  M1, M2)  complex
      w:    (C_in, C_out, M1, M2) complex
      out:  (B, C_out, M1, M2)  complex
    """

    @staticmethod
    def forward(ctx, x_real, x_imag, w_real, w_imag):
        """
        Forward pass — 广播乘 + 沿 C_in 求和，等价于 SUPA batched gemm.

        SUPA 伪代码 (per thread-block):
          for n in range(M1):          // parallel
            for m in range(M2):        // parallel
              acc_r = 0; acc_i = 0
              for i in range(C_in):    // reduction
                acc_r += x_r[i,n,m] * w_r[i,o,n,m] - x_i[i,n,m] * w_i[i,o,n,m]
                acc_i += x_r[i,n,m] * w_i[i,o,n,m] + x_i[i,n,m] * w_r[i,o,n,m]
              out_r[o,n,m] = acc_r
              out_i[o,n,m] = acc_i
        """
        xr, xi = x_real, x_imag
        wr, wi = w_real, w_imag

        # 对齐收缩维度 C_in:
        #   xr: (B, C_in, M1, M2) -> (B, 1, C_in, M1, M2)
        #   wr: (C_in, C_out, M1, M2) -> (1, C_out, C_in, M1, M2)
        # 广播乘 -> (B, C_out, C_in, M1, M2) -> sum(dim=2) -> (B, C_out, M1, M2)
        wr_t = wr.permute(1, 0, 2, 3).unsqueeze(0)   # (1, C_out, C_in, M1, M2)
        wi_t = wi.permute(1, 0, 2, 3).unsqueeze(0)

        ac = (xr.unsqueeze(1) * wr_t).sum(dim=2)     # (B, C_out, M1, M2)
        bd = (xi.unsqueeze(1) * wi_t).sum(dim=2)
        out_real = ac - bd

        ad = (xr.unsqueeze(1) * wi_t).sum(dim=2)
        bc = (xi.unsqueeze(1) * wr_t).sum(dim=2)
        out_imag = ad + bc

        ctx.save_for_backward(xr, xi, wr, wi)
        return out_real, out_imag

    @staticmethod
    def backward(ctx, grad_out_real, grad_out_imag):
        """
        Backward — 复数链式法则。

        dL/dx = dL/dout * conj(w):  real = gor*wr + goi*wi, imag = goi*wr - gor*wi
        dL/dw = conj(x) * dL/dout:  real = xr*gor + xi*goi, imag = xr*goi - xi*gor
        """
        xr, xi, wr, wi = ctx.saved_tensors
        gor, goi = grad_out_real, grad_out_imag

        # -- dL/dx: contract over C_out (dim=1) --
        # gor: (B, C_out, M1, M2) -> (B, C_out, 1, M1, M2)
        # wr:  (C_in, C_out, M1, M2) -> (1, C_out, C_in, M1, M2)
        # 广播乘 -> (B, C_out, C_in, M1, M2) -> sum(dim=1) -> (B, C_in, M1, M2)
        wr_t = wr.permute(1, 0, 2, 3).unsqueeze(0)   # (1, C_out, C_in, M1, M2)
        wi_t = wi.permute(1, 0, 2, 3).unsqueeze(0)

        dxr = (gor.unsqueeze(2) * wr_t).sum(dim=1) + \
              (goi.unsqueeze(2) * wi_t).sum(dim=1)
        dxi = (goi.unsqueeze(2) * wr_t).sum(dim=1) - \
              (gor.unsqueeze(2) * wi_t).sum(dim=1)

        # -- dL/dw: contract over B (dim=0) --
        # xr:  (B, C_in, M1, M2)  -> (B, C_in, 1, M1, M2)
        # gor: (B, C_out, M1, M2) -> (B, 1, C_out, M1, M2)
        # 广播乘 -> (B, C_in, C_out, M1, M2) -> sum(dim=0) -> (C_in, C_out, M1, M2)
        dwr = (xr.unsqueeze(2) * gor.unsqueeze(1)).sum(dim=0) + \
              (xi.unsqueeze(2) * goi.unsqueeze(1)).sum(dim=0)
        dwi = (xr.unsqueeze(2) * goi.unsqueeze(1)).sum(dim=0) - \
              (xi.unsqueeze(2) * gor.unsqueeze(1)).sum(dim=0)

        return dxr, dxi, dwr, dwi


class ComplexMatmul3dFunction(torch.autograd.Function):
    """
    频域复数矩阵乘法 — 3D 版本

    计算: out_{b,o,n,m,p} = sum_i x_{b,i,n,m,p} * w_{i,o,n,m,p}

    einsum 语义: bimnp,iomnp->bonmp  (contract over i=C_in)

    Tensor shapes:
      x:    (B, C_in,  M1, M2, M3) complex
      w:    (C_in, C_out, M1, M2, M3) complex
      out:  (B, C_out, M1, M2, M3) complex
    """

    @staticmethod
    def forward(ctx, x_real, x_imag, w_real, w_imag):
        xr, xi = x_real, x_imag
        wr, wi = w_real, w_imag

        # 对齐 C_in 维度后广播乘
        # wr: (C_in, C_out, M1, M2, M3) -> (1, C_out, C_in, M1, M2, M3)
        wr_t = wr.permute(1, 0, 2, 3, 4).unsqueeze(0)
        wi_t = wi.permute(1, 0, 2, 3, 4).unsqueeze(0)

        ac = (xr.unsqueeze(1) * wr_t).sum(dim=2)
        bd = (xi.unsqueeze(1) * wi_t).sum(dim=2)
        out_real = ac - bd

        ad = (xr.unsqueeze(1) * wi_t).sum(dim=2)
        bc = (xi.unsqueeze(1) * wr_t).sum(dim=2)
        out_imag = ad + bc

        ctx.save_for_backward(xr, xi, wr, wi)
        return out_real, out_imag

    @staticmethod
    def backward(ctx, grad_out_real, grad_out_imag):
        xr, xi, wr, wi = ctx.saved_tensors
        gor, goi = grad_out_real, grad_out_imag

        # dL/dx: contract over C_out (dim=1)
        wr_t = wr.permute(1, 0, 2, 3, 4).unsqueeze(0)  # (1, C_out, C_in, M1, M2, M3)
        wi_t = wi.permute(1, 0, 2, 3, 4).unsqueeze(0)

        dxr = (gor.unsqueeze(2) * wr_t).sum(dim=1) + \
              (goi.unsqueeze(2) * wi_t).sum(dim=1)
        dxi = (goi.unsqueeze(2) * wr_t).sum(dim=1) - \
              (gor.unsqueeze(2) * wi_t).sum(dim=1)

        # dL/dw: contract over B (dim=0)
        dwr = (xr.unsqueeze(2) * gor.unsqueeze(1)).sum(dim=0) + \
              (xi.unsqueeze(2) * goi.unsqueeze(1)).sum(dim=0)
        dwi = (xr.unsqueeze(2) * goi.unsqueeze(1)).sum(dim=0) - \
              (xi.unsqueeze(2) * gor.unsqueeze(1)).sum(dim=0)

        return dxr, dxi, dwr, dwi


# ============================================================
# SpectralConv2d — 使用自定义 kernel
# ============================================================

class SpectralConv2d(nn.Module):
    """
    2D Spectral Convolution — FNO 核心算子

    计算流程:
      1. RFFT2:  空间域 -> 频域 (可替换为 SUPA FFT)
      2. 截断:    保留低频模式
      3. ComplexMatmul2dFunction: 频域线性变换 (核心 kernel)
      4. IRFFT2:  频域 -> 空间域 (可替换为 SUPA IFFT)

    BIREN GPU 适配点:
      - FFT/IFFT: 使用 SUPA 提供的 FFT 库 (或 torch.fft fallback)
      - 复数乘:   替换为 SUPA batched_complex_gemm kernel
      - 内存传输: 频域截断/补零在 GPU 上原位操作
    """

    def __init__(self, in_channels: int, out_channels: int,
                 modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weights_real = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weights_imag = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_in, H, W) 实输入
        Returns:
            (B, C_out, H, W) 实输出
        """
        B, C, H, W = x.shape

        # Step 1: RFFT2 (via BIREN compat layer — auto-fallback to torch.fft)
        x_ft = safe_rfft2(x)

        # Step 2: 截断低频模式
        x_ft_trunc = x_ft[:, :, :self.modes1, :self.modes2]

        # Step 3: 核心 kernel — 频域复数矩阵乘法
        out_r, out_i = ComplexMatmul2dFunction.apply(
            x_ft_trunc.real, x_ft_trunc.imag,
            self.weights_real, self.weights_imag,
        )

        # Step 4: 组装全频域张量 + IRFFT2
        out_ft = torch.zeros(
            B, self.out_channels, H, W // 2 + 1,
            dtype=torch.complex64, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = torch.complex(out_r, out_i)

        # IRFFT2 (via BIREN compat layer — auto-fallback to torch.fft)
        out = safe_irfft2(out_ft, s=(H, W))

        return out

    def extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, "
                f"out_channels={self.out_channels}, "
                f"modes1={self.modes1}, modes2={self.modes2}")


class SpectralConv3d(nn.Module):
    """
    3D Spectral Convolution

    与 2D 版本逻辑一致，使用 ComplexMatmul3dFunction 作为核心 kernel。
    """

    def __init__(self, in_channels: int, out_channels: int,
                 modes1: int, modes2: int, modes3: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3

        scale = 1.0 / (in_channels * out_channels)
        self.weights_real = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))
        self.weights_imag = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_in, D, H, W)
        Returns:
            (B, C_out, D, H, W)
        """
        B, C, D, H, W = x.shape

        # RFFTN (via BIREN compat layer — auto-fallback to torch.fft)
        x_ft = safe_rfftn(x, dim=(-3, -2, -1))
        x_ft_trunc = x_ft[:, :,
                          :self.modes1, :self.modes2, :self.modes3]

        # 核心 kernel — 3D 频域复数矩阵乘
        out_r, out_i = ComplexMatmul3dFunction.apply(
            x_ft_trunc.real, x_ft_trunc.imag,
            self.weights_real, self.weights_imag,
        )

        out_ft = torch.zeros(
            B, self.out_channels, D, H, W // 2 + 1,
            dtype=torch.complex64, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            torch.complex(out_r, out_i)

        # IRFFTN (via BIREN compat layer — auto-fallback to torch.fft)
        out = safe_irfftn(out_ft, s=(D, H, W), dim=(-3, -2, -1))
        return out

    def extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, "
                f"out_channels={self.out_channels}, "
                f"modes1={self.modes1}, modes2={self.modes2}, "
                f"modes3={self.modes3}")
