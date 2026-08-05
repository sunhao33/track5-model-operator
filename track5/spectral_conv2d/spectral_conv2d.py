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

# BIREN FFT compatibility — auto-fallback to torch.fft when biren.compat unavailable.
_PARENT_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PARENT_DIR not in _sys.path:
    _sys.path.insert(0, _PARENT_DIR)

try:
    from biren.compat import (safe_rfft2, safe_irfft2, safe_rfftn, safe_irfftn,
                              SupaComplexMatmul, has_supa)
except ImportError:
    safe_rfft2  = torch.fft.rfft2
    safe_irfft2 = torch.fft.irfft2
    safe_rfftn  = torch.fft.rfftn
    safe_irfftn = torch.fft.irfftn
    SupaComplexMatmul = None
    has_supa = lambda: False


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
        """Forward: broadcast-multiply over C_in, then reduce-sum."""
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

        Uses ctx.needs_input_grad to skip dw computation when weights are frozen
        or during inference (~40% backward compute saved).
        """
        xr, xi, wr, wi = ctx.saved_tensors
        gor, goi = grad_out_real, grad_out_imag
        need_w = ctx.needs_input_grad[2] or ctx.needs_input_grad[3]

        # -- dL/dx: contract over C_out (dim=1) --
        wr_t = wr.permute(1, 0, 2, 3).unsqueeze(0)   # (1, C_out, C_in, M1, M2)
        wi_t = wi.permute(1, 0, 2, 3).unsqueeze(0)

        dxr = (gor.unsqueeze(2) * wr_t).sum(dim=1) + \
              (goi.unsqueeze(2) * wi_t).sum(dim=1)
        dxi = (goi.unsqueeze(2) * wr_t).sum(dim=1) - \
              (gor.unsqueeze(2) * wi_t).sum(dim=1)

        # -- dL/dw: contract over B (dim=0), skip if weights don't need grad --
        if need_w:
            dwr = (xr.unsqueeze(2) * gor.unsqueeze(1)).sum(dim=0) + \
                  (xi.unsqueeze(2) * goi.unsqueeze(1)).sum(dim=0)
            dwi = (xr.unsqueeze(2) * goi.unsqueeze(1)).sum(dim=0) - \
                  (xi.unsqueeze(2) * gor.unsqueeze(1)).sum(dim=0)
        else:
            dwr, dwi = None, None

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
        need_w = ctx.needs_input_grad[2] or ctx.needs_input_grad[3]

        # dL/dx: contract over C_out (dim=1)
        wr_t = wr.permute(1, 0, 2, 3, 4).unsqueeze(0)  # (1, C_out, C_in, M1, M2, M3)
        wi_t = wi.permute(1, 0, 2, 3, 4).unsqueeze(0)

        dxr = (gor.unsqueeze(2) * wr_t).sum(dim=1) + \
              (goi.unsqueeze(2) * wi_t).sum(dim=1)
        dxi = (goi.unsqueeze(2) * wr_t).sum(dim=1) - \
              (gor.unsqueeze(2) * wi_t).sum(dim=1)

        # dL/dw: contract over B (dim=0), skip if weights don't need grad
        if need_w:
            dwr = (xr.unsqueeze(2) * gor.unsqueeze(1)).sum(dim=0) + \
                  (xi.unsqueeze(2) * goi.unsqueeze(1)).sum(dim=0)
            dwi = (xr.unsqueeze(2) * goi.unsqueeze(1)).sum(dim=0) - \
                  (xi.unsqueeze(2) * gor.unsqueeze(1)).sum(dim=0)
        else:
            dwr, dwi = None, None

        return dxr, dxi, dwr, dwi


# ============================================================
# SpectralConv2d — 使用自定义 kernel
# ============================================================

class SpectralConv2d(nn.Module):
    """
    2D Spectral Convolution — FNO 核心算子

    计算流程: RFFT2 → 频域截断 → 复数矩阵乘 → IRFFT2

    Args:
        in_channels:   input channel count
        out_channels:  output channel count
        modes1, modes2: number of low-frequency modes to retain
        kernel: 'python' (autograd.Function, default),
                'supa'  (SUPA-native ops via torch_br),
                'cpp'   (C++/ATen extension, if compiled)
    """

    def __init__(self, in_channels: int, out_channels: int,
                 modes1: int, modes2: int, kernel: str = 'python'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.kernel = kernel
        self._has_cpp = False
        self._cpp_forward = None
        if kernel == 'cpp':
            try:
                from complex_matmul_wrapper import complex_matmul_2d_forward
                self._cpp_forward = complex_matmul_2d_forward
                self._has_cpp = True
            except ImportError:
                pass

        scale = 1.0 / (in_channels * out_channels)
        self.weights_real = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weights_imag = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2))

    def _complex_matmul(self, xr, xi, wr, wi):
        """Dispatch to selected kernel backend."""
        if self.kernel == 'supa' and SupaComplexMatmul is not None:
            return SupaComplexMatmul.forward_2d(xr, xi, wr, wi)
        elif self.kernel == 'cpp' and self._has_cpp:
            return self._cpp_forward(xr, xi, wr, wi)
        return ComplexMatmul2dFunction.apply(xr, xi, wr, wi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        x_ft = safe_rfft2(x)
        x_ft_trunc = x_ft[:, :, :self.modes1, :self.modes2]

        out_r, out_i = self._complex_matmul(
            x_ft_trunc.real, x_ft_trunc.imag,
            self.weights_real, self.weights_imag,
        )

        out_ft = torch.zeros(
            B, self.out_channels, H, W // 2 + 1,
            dtype=x_ft.dtype, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = torch.complex(out_r, out_i)

        return safe_irfft2(out_ft, s=(H, W))

    def extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, "
                f"out_channels={self.out_channels}, "
                f"modes1={self.modes1}, modes2={self.modes2}, "
                f"kernel={self.kernel}")


class SpectralConv3d(nn.Module):
    """
    3D Spectral Convolution

    与 2D 版本逻辑一致，使用 ComplexMatmul3dFunction 作为核心 kernel。

    Args:
        kernel: 'python' (default), 'supa', 'cpp'
    """

    def __init__(self, in_channels: int, out_channels: int,
                 modes1: int, modes2: int, modes3: int,
                 kernel: str = 'python'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.kernel = kernel
        self._has_cpp = False
        self._cpp_forward = None
        if kernel == 'cpp':
            try:
                from complex_matmul_wrapper import complex_matmul_3d_forward
                self._cpp_forward = complex_matmul_3d_forward
                self._has_cpp = True
            except ImportError:
                pass

        scale = 1.0 / (in_channels * out_channels)
        self.weights_real = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))
        self.weights_imag = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))

    def _complex_matmul(self, xr, xi, wr, wi):
        """Dispatch to selected kernel backend."""
        if self.kernel == 'supa' and SupaComplexMatmul is not None:
            return SupaComplexMatmul.forward_3d(xr, xi, wr, wi)
        elif self.kernel == 'cpp' and self._has_cpp:
            return self._cpp_forward(xr, xi, wr, wi)
        return ComplexMatmul3dFunction.apply(xr, xi, wr, wi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape

        x_ft = safe_rfftn(x, dim=(-3, -2, -1))
        x_ft_trunc = x_ft[:, :, :self.modes1, :self.modes2, :self.modes3]

        out_r, out_i = self._complex_matmul(
            x_ft_trunc.real, x_ft_trunc.imag,
            self.weights_real, self.weights_imag,
        )

        out_ft = torch.zeros(
            B, self.out_channels, D, H, W // 2 + 1,
            dtype=x_ft.dtype, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            torch.complex(out_r, out_i)

        return safe_irfftn(out_ft, s=(D, H, W), dim=(-3, -2, -1))

    def extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, "
                f"out_channels={self.out_channels}, "
                f"modes1={self.modes1}, modes2={self.modes2}, "
                f"modes3={self.modes3}, kernel={self.kernel}")
