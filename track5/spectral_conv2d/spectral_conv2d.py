"""
SpectralConv2d / SpectralConv3d — FNO 频域卷积算子.

Reference: Fourier Neural Operator for Parametric PDEs (Li et al., 2021)

Pipeline: RFFT → 频域截断 → 复数矩阵乘 (weights1 + weights2) → IRFFT
核心 kernel 使用 torch.autograd.Function 实现，映射至 SUPA 原语。

双权重设计对齐官方 FNO 参考:
  weights1: 正频率区域 [:modes1, :modes2]
  weights2: 负频率区域 [-modes1:, :modes2]

Kernel backends:
  - python:  torch.autograd.Function (broadcast-mul + reduce_sum)
  - matmul:  view_as_complex + einsum (zero intermediate tensors)
  - pruned:  direct DFT matrix multiply (bypasses rfft2/irfft2)
  - supa:    torch_br.supa native primitives
  - cpp:     C++/ATen extension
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

def _truncated_rfft2(x, modes1, modes2):
    """RFFT2 via 1D decomposition with early truncation — positive freqs only.

    Avoids computing the full (H, W//2+1) frequency spectrum when only
    (modes1, modes2) coefficients are needed. On BIREN this saves ~14× FFT
    work for the dim=-2 transform when modes2 << W//2+1.
    """
    x_rows = torch.fft.rfft(x, dim=-1)
    x_rows_trunc = x_rows[:, :, :, :modes2]
    x_ft = torch.fft.fft(x_rows_trunc, dim=-2)
    return x_ft[:, :, :modes1, :]


def _truncated_rfft2_full(x, modes1, modes2):
    """RFFT2 via 1D decomposition, returning full dim=-2 spectrum.

    Needed for two-weight FNO: returns all H rows so callers can slice
    both [:modes1, :modes2] (positive) and [-modes1:, :modes2] (negative).
    """
    x_rows = torch.fft.rfft(x, dim=-1)
    x_rows_trunc = x_rows[:, :, :, :modes2]
    return torch.fft.fft(x_rows_trunc, dim=-2)


def _build_pruned_dft_matrices(H, W, modes1, modes2):
    """Build forward/inverse DFT matrices for pruned spectral conv.

    Forward:  D[f,n] = exp(-2πi * n * f / N) — maps spatial → frequency
    Inverse:  I[n,f] = exp(+2πi * n * f / N) — maps frequency → spatial

    Returns (D1, D2, D1_neg, I1, I2, I1_neg) where:
      D1:     (modes1, H)  — positive freqs f=0..modes1-1
      D2:     (modes2, W)  — positive freqs f=0..modes2-1
      D1_neg: (modes1, H)  — negative freqs f=H-modes1..H-1
      I1:     (H, modes1)  — inverse positive
      I2:     (W, modes2)  — inverse positive
      I1_neg: (H, modes1)  — inverse negative
    """
    n_H = torch.arange(H, dtype=torch.float32)
    n_W = torch.arange(W, dtype=torch.float32)
    f_H_pos = torch.arange(modes1, dtype=torch.float32)
    f_W_pos = torch.arange(modes2, dtype=torch.float32)
    f_H_neg = torch.arange(H - modes1, H, dtype=torch.float32)

    ang_H_fwd = -2.0 * torch.pi * f_H_pos.unsqueeze(1) * n_H.unsqueeze(0) / H
    ang_W_fwd = -2.0 * torch.pi * f_W_pos.unsqueeze(1) * n_W.unsqueeze(0) / W
    D1 = torch.complex(torch.cos(ang_H_fwd), torch.sin(ang_H_fwd))
    D2 = torch.complex(torch.cos(ang_W_fwd), torch.sin(ang_W_fwd))

    ang_H_neg = -2.0 * torch.pi * f_H_neg.unsqueeze(1) * n_H.unsqueeze(0) / H
    D1_neg = torch.complex(torch.cos(ang_H_neg), torch.sin(ang_H_neg))

    ang_H_inv = 2.0 * torch.pi * n_H.unsqueeze(1) * f_H_pos.unsqueeze(0) / H
    ang_W_inv = 2.0 * torch.pi * n_W.unsqueeze(1) * f_W_pos.unsqueeze(0) / W
    I1 = torch.complex(torch.cos(ang_H_inv), torch.sin(ang_H_inv))
    I2 = torch.complex(torch.cos(ang_W_inv), torch.sin(ang_W_inv))

    ang_H_neg_inv = 2.0 * torch.pi * n_H.unsqueeze(1) * f_H_neg.unsqueeze(0) / H
    I1_neg = torch.complex(torch.cos(ang_H_neg_inv), torch.sin(ang_H_neg_inv))

    return D1, D2, D1_neg, I1, I2, I1_neg


def _complex_mm_real(A_real, A_imag, B_real, B_imag):
    """(A_r + i*A_i) @ (B_r + i*B_i)^T — using only real-valued mm.
    Returns (result_real, result_imag)."""
    return (torch.mm(A_real, B_real.t()) - torch.mm(A_imag, B_imag.t()),
            torch.mm(A_real, B_imag.t()) + torch.mm(A_imag, B_real.t()))


def _pruned_rfft2(x, D1, D2):
    """Compute RFFT2 at (f1<modes1, f2<modes2) via real-valued mm only.

    Equivalent to: rfft2(x)[:, :, :modes1, :modes2]

    Avoids complex mm (unsupported on BIREN SUPA → CPU fallback).
    """
    B, C, H, W = x.shape
    if D1.device != x.device:
        D1, D2 = D1.to(x.device), D2.to(x.device)

    D2r, D2i = D2.real, D2.imag  # (modes2, W)

    # Step 1: x (real) @ D2^T — contract W → modes2
    x_flat = x.reshape(-1, W)                              # (B*C*H, W) real
    p_real = torch.mm(x_flat, D2r.t())                     # (B*C*H, modes2)
    p_imag = torch.mm(x_flat, D2i.t())                     # (B*C*H, modes2)
    p_real = p_real.reshape(B, C, H, -1)                   # (B, C, H, modes2)
    p_imag = p_imag.reshape(B, C, H, -1)

    # Step 2: (p_r + i*p_i) @ D1^T — contract H → modes1
    D1r, D1i = D1.real, D1.imag                           # (modes1, H)
    p_real = p_real.permute(0, 1, 3, 2).reshape(-1, H)    # (B*C*modes2, H)
    p_imag = p_imag.permute(0, 1, 3, 2).reshape(-1, H)
    out_r, out_i = _complex_mm_real(p_real, p_imag, D1r, D1i)  # (B*C*modes2, modes1)
    out_r = out_r.reshape(B, C, -1, D1.shape[0]).permute(0, 1, 3, 2)
    out_i = out_i.reshape(B, C, -1, D1.shape[0]).permute(0, 1, 3, 2)
    return torch.complex(out_r, out_i)


def _pruned_rfft2_neg(x, D1_neg, D2):
    """Compute RFFT2 at negative frequencies [-modes1:, :modes2].

    D1_neg must be built for frequencies H-modes1..H-1, NOT conj(D1).
    """
    return _pruned_rfft2(x, D1_neg, D2)


def _pruned_irfft2(x_ft, I1, I2, H, W):
    """Compute IRFFT2 via real-valued mm only.

    Equivalent to: zero-pad x_ft to (H, W//2+1), then irfft2.
    Avoids complex mm (unsupported on BIREN SUPA → CPU fallback).

    Algorithm:
      1. IFFT along f1 using I1 (exp(+2πi*n1*f1/H))
      2. IRFFT along f2 = direct sum + Hermitian conjugate sum (f2>0)
    """
    B, C, modes1, modes2 = x_ft.shape
    if I1.device != x_ft.device:
        I1, I2 = I1.to(x_ft.device), I2.to(x_ft.device)

    I1r, I1i = I1.real, I1.imag  # (H, modes1)
    I2r, I2i = I2.real, I2.imag  # (W, modes2)

    # Step 1: IFFT over f1 — temp = X @ I1^T
    # X: (B, C, modes2, modes1) after permute, flat to (B*C*modes2, modes1)
    Xr = x_ft.real.permute(0, 1, 3, 2).reshape(-1, modes1)
    Xi = x_ft.imag.permute(0, 1, 3, 2).reshape(-1, modes1)
    tr, ti = _complex_mm_real(Xr, Xi, I1r, I1i)                # (B*C*modes2, H)
    tr = tr.reshape(B, C, modes2, H).permute(0, 1, 3, 2)       # (B, C, H, modes2)
    ti = ti.reshape(B, C, modes2, H).permute(0, 1, 3, 2)

    # Step 2a: direct sum over f2 — y_direct = temp @ I2^T
    p_r = tr.reshape(-1, modes2)                                # (B*C*H, modes2)
    p_i = ti.reshape(-1, modes2)
    dr, di = _complex_mm_real(p_r, p_i, I2r, I2i)               # (B*C*H, W)
    dr = dr.reshape(B, C, H, W)                                  # complex
    di = di.reshape(B, C, H, W)

    # Step 2b: conjugate sum over f2 (IRFFT Hermitian expansion, f2 > 0)
    # conj(X[:,:,f1,f2]) * conj(I1[f1,n1]) * conj(I2[f2,n2])
    if modes2 > 1:
        I1c_r, I1c_i = I1r, -I1i                                # conj(I1)
        I2c_r = I2r[:, 1:]                                       # conj(I2[f2>0]) real
        I2c_i = -I2i[:, 1:]                                      # conj(I2[f2>0]) imag
        Xc_r = x_ft.real[:, :, :, 1:]                            # conj(X) real (f2>0)
        Xc_i = -x_ft.imag[:, :, :, 1:]                           # conj(X) imag

        xcr = Xc_r.permute(0, 1, 3, 2).reshape(-1, modes1)     # (B*C*(modes2-1), modes1)
        xci = Xc_i.permute(0, 1, 3, 2).reshape(-1, modes1)
        pcr, pci = _complex_mm_real(xcr, xci, I1c_r, I1c_i)     # (B*C*(modes2-1), H)
        pcr = pcr.reshape(B, C, modes2 - 1, H).permute(0, 1, 3, 2)  # (B, C, H, modes2-1)
        pci = pci.reshape(B, C, modes2 - 1, H).permute(0, 1, 3, 2)

        pcr = pcr.reshape(-1, modes2 - 1)
        pci = pci.reshape(-1, modes2 - 1)
        ycr, yci = _complex_mm_real(pcr, pci, I2c_r, I2c_i)     # (B*C*H, W)
        dr = dr + ycr.reshape(B, C, H, W)
        di = di + yci.reshape(B, C, H, W)

    return dr / (H * W)


def _pruned_irfft2_dual(out_pos, out_neg, I1, I2, I1_neg, H, W):
    """IRFFT2 for two-weight (positive + negative) frequency regions via pruned DFT.

    Computes spatial contributions from both regions independently and sums them.
    Both regions share the same I2 (rfft-dim inverse matrix).
    """
    y_pos = _pruned_irfft2(out_pos, I1, I2, H, W)
    y_neg = _pruned_irfft2(out_neg, I1_neg, I2, H, W)
    return y_pos + y_neg


# ============================================================
# ChannelSplitIrfft2 — 1D-decomposed IRFFT2 with channel splitting
# ============================================================

class ChannelSplitIrfft2(torch.autograd.Function):
    """
    Channel-split IRFFT2 via 1D ifft+irfft with implicit zero-padding.

    Splits output channels to stay below the BIREN FFT performance cliff
    (C≈16). Uses 1D decomposition with n= parameter for implicit zero-padding,
    avoiding both torch.zeros allocations and the 40ms torch.cat overhead on
    BIREN. Pre-allocates output and writes each group via slice assignment.

    Forward:  ifft(dim=-2, n=H) + irfft(dim=-1, n=W), pre-allocated output
    Backward: fft(dim=-2) + rfft(dim=-1) with mode truncation
    """

    @staticmethod
    def forward(ctx, out_ft_trunc, H, W, max_ch):
        B, C_out, modes1, modes2 = out_ft_trunc.shape
        ctx.H = H
        ctx.W = W
        ctx.max_ch = max_ch
        ctx.modes1 = modes1
        ctx.modes2 = modes2

        y = out_ft_trunc.new_empty(B, C_out, H, W, dtype=torch.float32)
        for g in range(0, C_out, max_ch):
            g_end = min(g + max_ch, C_out)
            chunk = out_ft_trunc[:, g:g_end, :, :]
            temp = torch.fft.ifft(chunk, dim=-2, n=H)
            y[:, g:g_end, :, :] = torch.fft.irfft(temp, dim=-1, n=W)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        H, W = ctx.H, ctx.W
        max_ch = ctx.max_ch
        modes1, modes2 = ctx.modes1, ctx.modes2
        B, C_out = grad_y.shape[0], grad_y.shape[1]

        grad_ft = grad_y.new_zeros(B, C_out, modes1, modes2,
                                   dtype=torch.complex64)
        for g in range(0, C_out, max_ch):
            g_end = min(g + max_ch, C_out)
            grad_chunk = grad_y[:, g:g_end, :, :]
            # backward of irfft(n=W): rfft → early-truncate to modes2
            grad_temp = torch.fft.rfft(grad_chunk, dim=-1)
            grad_temp_trunc = grad_temp[:, :, :, :modes2]
            # backward of ifft(n=H): fft on truncated spectrum → modes1
            grad_ft_chunk = torch.fft.fft(grad_temp_trunc, dim=-2)[:, :, :modes1, :]
            grad_ft[:, g:g_end, :, :] = grad_ft_chunk

        return grad_ft, None, None, None


def _channel_split_irfft2_dual(out1_r, out1_i, out2_r, out2_i,
                                modes1, modes2, H, W, max_ch):
    """Channel-split IRFFT2 for two-weight (positive + negative) frequency regions.

    Builds the full (H, modes2) spectrum from both regions, then applies
    1D-decomposed ifft+irfft in channel groups to avoid BIREN's irfft2
    performance cliff and the 40ms torch.cat overhead.
    """
    B, C_out = out1_r.shape[0], out1_r.shape[1]
    y = out1_r.new_empty(B, C_out, H, W)
    for g in range(0, C_out, max_ch):
        g_end = min(g + max_ch, C_out)
        chunk = out1_r.new_zeros(B, g_end - g, H, modes2, dtype=torch.complex64)
        chunk[:, :, :modes1, :] = torch.complex(
            out1_r[:, g:g_end], out1_i[:, g:g_end])
        chunk[:, :, -modes1:, :] = torch.complex(
            out2_r[:, g:g_end], out2_i[:, g:g_end])
        temp = torch.fft.ifft(chunk, dim=-2, n=H)
        y[:, g:g_end, :, :] = torch.fft.irfft(temp, dim=-1, n=W)
    return y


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
            D1, D2, D1_neg, I1, I2, I1_neg = \
                _build_pruned_dft_matrices(H, W, modes1, modes2)
            self.register_buffer('_d1_fwd', D1, persistent=False)
            self.register_buffer('_d2_fwd', D2, persistent=False)
            self.register_buffer('_d1_neg_fwd', D1_neg, persistent=False)
            self.register_buffer('_i1_inv', I1, persistent=False)
            self.register_buffer('_i2_inv', I2, persistent=False)
            self.register_buffer('_i1_neg_inv', I1_neg, persistent=False)

        scale = 1.0 / (in_channels * out_channels)
        self.weights1_real = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weights1_imag = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weights2_real = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weights2_imag = nn.Parameter(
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
            x_ft_neg = _pruned_rfft2_neg(x, self._d1_neg_fwd, self._d2_fwd)
            out1_r, out1_i = self._complex_matmul(
                x_ft_modes.real, x_ft_modes.imag,
                self.weights1_real, self.weights1_imag,
            )
            out2_r, out2_i = self._complex_matmul(
                x_ft_neg.real, x_ft_neg.imag,
                self.weights2_real, self.weights2_imag,
            )
            out_ft = torch.complex(out1_r, out1_i)
            out_ft_neg = torch.complex(out2_r, out2_i)
            return _pruned_irfft2_dual(out_ft, out_ft_neg, self._i1_inv, self._i2_inv,
                                        self._i1_neg_inv, H, W)

        # Forward RFFT2: on BIREN (where native rfft2 throws → 1D fallback),
        # use early-truncation 1D decomposition to avoid computing the full
        # (H, W//2+1) spectrum — 99% of which is discarded by the truncation.
        # On CPU/CUDA, native 2D FFT (MKL/cuFFT) is optimized, so keep it.
        if has_supa():
            x_ft = _truncated_rfft2_full(x, self.modes1, self.modes2)
        else:
            x_ft = safe_rfft2(x)

        # Region 1: positive frequencies [:modes1, :modes2]
        x_ft1 = x_ft[:, :, :self.modes1, :self.modes2]
        out1_r, out1_i = self._complex_matmul(
            x_ft1.real, x_ft1.imag,
            self.weights1_real, self.weights1_imag,
        )

        # Region 2: negative frequencies [-modes1:, :modes2]
        x_ft2 = x_ft[:, :, -self.modes1:, :self.modes2]
        out2_r, out2_i = self._complex_matmul(
            x_ft2.real, x_ft2.imag,
            self.weights2_real, self.weights2_imag,
        )

        # Channel-split inverse FFT: BIREN irfft2 cliffs above C≈16 and
        # torch.cat on dim=1 costs ~40ms. Use a custom autograd Function
        # with pre-allocated output + 1D decomposition for both speed and
        # efficient backward (no in-place leaf ops, no cat).
        MAX_IRFFT_CHANNELS = 16
        if self.out_channels > MAX_IRFFT_CHANNELS and H * W >= 256 * 256:
            return _channel_split_irfft2_dual(
                out1_r, out1_i, out2_r, out2_i,
                self.modes1, self.modes2, H, W, MAX_IRFFT_CHANNELS)

        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1,
                             dtype=torch.complex64, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = torch.complex(out1_r, out1_i)
        out_ft[:, :, -self.modes1:, :self.modes2] = torch.complex(out2_r, out2_i)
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
        self.weights1_real = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))
        self.weights1_imag = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))
        self.weights2_real = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))
        self.weights2_imag = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))
        self.weights3_real = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))
        self.weights3_imag = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))
        self.weights4_real = nn.Parameter(
            scale * torch.randn(in_channels, out_channels,
                                modes1, modes2, modes3))
        self.weights4_imag = nn.Parameter(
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

        # Region 1: (pos, pos, pos) → weights1
        x_ft1 = x_ft[:, :, :self.modes1, :self.modes2, :self.modes3]
        out1_r, out1_i = self._complex_matmul(
            x_ft1.real, x_ft1.imag,
            self.weights1_real, self.weights1_imag,
        )

        # Region 2: (neg, pos, pos) → weights2
        x_ft2 = x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3]
        out2_r, out2_i = self._complex_matmul(
            x_ft2.real, x_ft2.imag,
            self.weights2_real, self.weights2_imag,
        )

        # Region 3: (pos, neg, pos) → weights3
        x_ft3 = x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3]
        out3_r, out3_i = self._complex_matmul(
            x_ft3.real, x_ft3.imag,
            self.weights3_real, self.weights3_imag,
        )

        # Region 4: (neg, neg, pos) → weights4
        x_ft4 = x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3]
        out4_r, out4_i = self._complex_matmul(
            x_ft4.real, x_ft4.imag,
            self.weights4_real, self.weights4_imag,
        )

        out_ft = torch.zeros(
            B, self.out_channels, D, H, W // 2 + 1,
            dtype=x_ft.dtype, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            torch.complex(out1_r, out1_i)
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            torch.complex(out2_r, out2_i)
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            torch.complex(out3_r, out3_i)
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            torch.complex(out4_r, out4_i)

        return safe_irfftn(out_ft, s=(D, H, W), dim=(-3, -2, -1))

    def extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, "
                f"out_channels={self.out_channels}, "
                f"modes1={self.modes1}, modes2={self.modes2}, "
                f"modes3={self.modes3}, kernel={self.kernel}")
