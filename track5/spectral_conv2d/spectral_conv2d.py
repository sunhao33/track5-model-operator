"""
SpectralConv2d / SpectralConv3d — FNO 频域卷积算子.

Reference: Fourier Neural Operator for Parametric PDEs (Li et al., 2021)

Pipeline: RFFT → 频域截断 → 复数矩阵乘 → IRFFT
核心 kernel 使用 torch.autograd.Function 实现，映射至 SUPA 原语。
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
# ComplexMatmulFunction — 频域复数矩阵乘 (torch.autograd.Function)
# ============================================================

class ComplexMatmulFunction(torch.autograd.Function):
    """
    频域复数矩阵乘法 — 2D/3D 自适应.

    计算: out_{b,o,...} = sum_i x_{b,i,...} * w_{i,o,...}
    根据输入维数自动适配: 4D tensor → 2D, 5D tensor → 3D.

    广播乘 + reduce_sum 模式映射至 SUPA elementwise_mul + reduce_sum.
    """

    @staticmethod
    def forward(ctx, x_real, x_imag, w_real, w_imag):
        xr, xi = x_real, x_imag
        wr, wi = w_real, w_imag

        # permute W 将 C_in 对齐到 dim=1, xr.unsqueeze(1) 将 C_in 对齐到 dim=2
        # 广播乘后 sum(dim=2) 在 C_in 上归约
        perm = (1, 0) + tuple(range(2, wr.dim()))
        wr_t = wr.permute(*perm).unsqueeze(0)
        wi_t = wi.permute(*perm).unsqueeze(0)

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

        perm = (1, 0) + tuple(range(2, wr.dim()))
        wr_t = wr.permute(*perm).unsqueeze(0)
        wi_t = wi.permute(*perm).unsqueeze(0)

        # dL/dx: contract over C_out (dim=1)
        dxr = (gor.unsqueeze(2) * wr_t).sum(dim=1) + \
              (goi.unsqueeze(2) * wi_t).sum(dim=1)
        dxi = (goi.unsqueeze(2) * wr_t).sum(dim=1) - \
              (gor.unsqueeze(2) * wi_t).sum(dim=1)

        # dL/dw: contract over B (dim=0), skip if weights frozen
        if need_w:
            dwr = (xr.unsqueeze(2) * gor.unsqueeze(1)).sum(dim=0) + \
                  (xi.unsqueeze(2) * goi.unsqueeze(1)).sum(dim=0)
            dwi = (xr.unsqueeze(2) * goi.unsqueeze(1)).sum(dim=0) - \
                  (xi.unsqueeze(2) * gor.unsqueeze(1)).sum(dim=0)
        else:
            dwr, dwi = None, None

        return dxr, dxi, dwr, dwi


ComplexMatmul2dFunction = ComplexMatmulFunction
ComplexMatmul3dFunction = ComplexMatmulFunction


# ============================================================
# SpectralConv2d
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
                'matmul' (complex tensors + einsum, no intermediates),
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
        if self.kernel == 'matmul':
            xc = torch.view_as_complex(torch.stack([xr, xi], dim=-1))
            wc = torch.view_as_complex(torch.stack([wr, wi], dim=-1))
            out = torch.einsum('bimn,iomn->bomn', xc, wc)
            return out.real, out.imag
        if self.kernel == 'supa' and SupaComplexMatmul is not None:
            return SupaComplexMatmul.forward_2d(xr, xi, wr, wi)
        elif self.kernel == 'cpp' and self._has_cpp:
            return self._cpp_forward(xr, xi, wr, wi)
        return ComplexMatmulFunction.apply(xr, xi, wr, wi)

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
    3D Spectral Convolution — FNO 核心算子.

    Pipeline: RFFT3 → 频域截断 → 复数矩阵乘 → IRFFT3

    Args:
        kernel: 'python' (autograd.Function, default), 'supa', 'cpp'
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
        if self.kernel == 'matmul':
            xc = torch.view_as_complex(torch.stack([xr, xi], dim=-1))
            wc = torch.view_as_complex(torch.stack([wr, wi], dim=-1))
            out = torch.einsum('bimno,iomno->bomno', xc, wc)
            return out.real, out.imag
        if self.kernel == 'supa' and SupaComplexMatmul is not None:
            return SupaComplexMatmul.forward_3d(xr, xi, wr, wi)
        elif self.kernel == 'cpp' and self._has_cpp:
            return self._cpp_forward(xr, xi, wr, wi)
        return ComplexMatmulFunction.apply(xr, xi, wr, wi)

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
