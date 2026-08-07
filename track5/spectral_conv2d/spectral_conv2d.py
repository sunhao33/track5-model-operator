"""
SpectralConv2d / SpectralConv3d — FNO 频域卷积算子.

Reference: Fourier Neural Operator for Parametric PDEs (Li et al., 2021)

Pipeline: RFFT → 频域截断 → 复数矩阵乘 → IRFFT
核心 kernel 使用 torch.autograd.Function 实现，映射至 SUPA 原语。

Kernel backends:
  - python:  torch.autograd.Function (broadcast-mul + reduce_sum)
  - matmul:  view_as_complex + einsum (zero intermediate tensors)
  - supa:    torch_br.supa native primitives
  - cpp:     C++/ATen extension
  - pruned:  direct DFT matrix multiply (bypasses rfft2/irfft2, O(modes×N²) → O(modes×N))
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
# Pruned DFT — direct frequency computation bypassing rfft2/irfft2
# ============================================================

def _build_pruned_dft_matrices(H, W, modes1, modes2):
    """Build forward/inverse DFT matrices for pruned spectral conv.

    Forward:  D[f,n] = exp(-2πi * n * f / N) — maps spatial → frequency
    Inverse:  I[n,f] = exp(+2πi * n * f / N) — maps frequency → spatial

    Returns (D1, D2, I1, I2) where:
      D1: (modes1, H) complex64   I1: (H, modes1) complex64
      D2: (modes2, W) complex64   I2: (W, modes2) complex64
    """
    n_H, f_H = torch.arange(H, dtype=torch.float32), torch.arange(modes1, dtype=torch.float32)
    n_W, f_W = torch.arange(W, dtype=torch.float32), torch.arange(modes2, dtype=torch.float32)

    ang_H_fwd = -2.0 * torch.pi * f_H.unsqueeze(1) * n_H.unsqueeze(0) / H
    ang_W_fwd = -2.0 * torch.pi * f_W.unsqueeze(1) * n_W.unsqueeze(0) / W
    D1 = torch.complex(torch.cos(ang_H_fwd), torch.sin(ang_H_fwd))
    D2 = torch.complex(torch.cos(ang_W_fwd), torch.sin(ang_W_fwd))

    ang_H_inv = 2.0 * torch.pi * n_H.unsqueeze(1) * f_H.unsqueeze(0) / H
    ang_W_inv = 2.0 * torch.pi * n_W.unsqueeze(1) * f_W.unsqueeze(0) / W
    I1 = torch.complex(torch.cos(ang_H_inv), torch.sin(ang_H_inv))
    I2 = torch.complex(torch.cos(ang_W_inv), torch.sin(ang_W_inv))

    return D1, D2, I1, I2


def _pruned_rfft2(x, D1, D2):
    """Compute RFFT2 at (f1<modes1, f2<modes2) directly via DFT matrix multiply.

    Equivalent to: rfft2(x)[:, :, :modes1, :modes2]

    Uses two-step batched mm to avoid large einsum intermediates.
    """
    B, C, H, W = x.shape
    xc = x.to(torch.complex64)

    # Step 1: contract over W → (B, C, H, modes2)
    x_flat = xc.reshape(-1, W)                         # (B*C*H, W)
    partial = torch.mm(x_flat, D2.t().contiguous())    # (B*C*H, modes2)
    partial = partial.reshape(B, C, H, -1)              # (B, C, H, modes2)

    # Step 2: contract over H → (B, C, modes1, modes2)
    partial = partial.permute(0, 1, 3, 2).reshape(-1, H)  # (B*C*modes2, H)
    out = torch.mm(partial, D1.t().contiguous())           # (B*C*modes2, modes1)
    out = out.reshape(B, C, -1, D1.shape[0]).permute(0, 1, 3, 2)  # (B, C, modes1, modes2)
    return out


def _pruned_irfft2(x_ft, I1, I2, H, W):
    """Compute IRFFT2 from truncated frequency coefficients via 2-step IDFT.

    Equivalent to: zero-pad x_ft to (H, W//2+1), then irfft2.

    Algorithm (matching torch.fft.irfft2):
      1. IFFT along f1:  temp[n1, f2] = Σ_f1 X[f1,f2] * exp(+2πi*n1*f1/H) / H
      2. IRFFT along f2: result = real( Σ_f2 temp_full[n1,f2] * exp(+2πi*n2*f2/W) / W )
         where temp_full is the Hermitian expansion of temp along f2.
         For f2>0: temp_full[n1, W-f2] = conj(temp[n1, f2]), which introduces
         conj(X[f1,f2]) * exp(-2πi*n1*f1/H) terms (note: conjugated f1-phase).
    """
    B, C, modes1, modes2 = x_ft.shape

    # Direct + f2-conjugate contributions, handled jointly via the 2-step algorithm.
    # Step 1: IFFT over f1 (all f2 columns simultaneously)
    #   → intermediate (B, C, H, modes2) complex
    I1_t = I1.t().contiguous()                                    # (modes1, H)
    ft_flat = x_ft.permute(0, 1, 3, 2).reshape(-1, modes1)       # (B*C*modes2, modes1)
    partial = torch.mm(ft_flat, I1_t)                               # (B*C*modes2, H)
    partial = partial.reshape(B, C, modes2, H).permute(0, 1, 3, 2) # (B, C, H, modes2)

    # Step 2a: direct sum over f2
    I2_t = I2.t().contiguous()                                    # (modes2, W)
    p_flat = partial.reshape(-1, modes2)                           # (B*C*H, modes2)
    y_direct = torch.mm(p_flat, I2_t).reshape(B, C, H, W)          # complex

    # Step 2b: conjugate sum over f2 (IRFFT Hermitian expansion, f2 > 0)
    if modes2 > 1:
        I1c_t = I1.conj().t().contiguous()                         # (modes1, H) — exp(-2πi*n1*f1/H)
        I2c = I2[:, 1:].conj()                                     # (W, modes2-1) — exp(-2πi*n2*f2/W)
        Xc = x_ft[:, :, :, 1:].conj()                              # (B, C, modes1, modes2-1)

        xc_flat = Xc.permute(0, 1, 3, 2).reshape(-1, modes1)      # (B*C*(modes2-1), modes1)
        pc = torch.mm(xc_flat, I1c_t)                               # conj phase in H dim
        pc = pc.reshape(B, C, modes2 - 1, H).permute(0, 1, 3, 2)   # (B, C, H, modes2-1)

        I2c_t = I2c.t().contiguous()
        pc_flat = pc.reshape(-1, modes2 - 1)
        y_conj = torch.mm(pc_flat, I2c_t).reshape(B, C, H, W)

        y_total = y_direct + y_conj
    else:
        y_total = y_direct

    return y_total.real / (H * W)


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
                'cpp'   (C++/ATen extension, if compiled),
                'pruned' (direct DFT matrix multiply, bypasses FFT)
    """

    def __init__(self, in_channels: int, out_channels: int,
                 modes1: int, modes2: int, kernel: str = 'python',
                 H: int = None, W: int = None):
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
                from cpp.complex_matmul_wrapper import ComplexMatmul2dCpp
                self._cpp_forward = ComplexMatmul2dCpp
                self._has_cpp = True
            except ImportError:
                pass

        self._H = H
        self._W = W
        if kernel == 'pruned':
            assert H is not None and W is not None, \
                "kernel='pruned' requires H and W spatial dimensions"
            D1, D2, I1, I2 = _build_pruned_dft_matrices(H, W, modes1, modes2)
            self.register_buffer('_d1_fwd', D1, persistent=False)
            self.register_buffer('_d2_fwd', D2, persistent=False)
            self.register_buffer('_i1_inv', I1, persistent=False)
            self.register_buffer('_i2_inv', I2, persistent=False)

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
            return self._cpp_forward.apply(xr, xi, wr, wi)
        return ComplexMatmulFunction.apply(xr, xi, wr, wi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        if self.kernel == 'pruned':
            assert H == self._H and W == self._W, \
                f"pruned kernel expects input {self._H}x{self._W}, got {H}x{W}"
            x_ft_modes = _pruned_rfft2(x, self._d1_fwd, self._d2_fwd)
            out_r, out_i = self._complex_matmul(
                x_ft_modes.real, x_ft_modes.imag,
                self.weights_real, self.weights_imag,
            )
            out_ft = torch.complex(out_r, out_i)
            return _pruned_irfft2(out_ft, self._i1_inv, self._i2_inv, H, W)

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
                from cpp.complex_matmul_wrapper import ComplexMatmul3dCpp
                self._cpp_forward = ComplexMatmul3dCpp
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
            out = torch.einsum('bimno,ijmno->bjmno', xc, wc)
            return out.real, out.imag
        if self.kernel == 'supa' and SupaComplexMatmul is not None:
            return SupaComplexMatmul.forward_3d(xr, xi, wr, wi)
        elif self.kernel == 'cpp' and self._has_cpp:
            return self._cpp_forward.apply(xr, xi, wr, wi)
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
