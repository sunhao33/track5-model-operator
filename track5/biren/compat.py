"""
BIREN GPU compatibility layer.

Provides environment detection, FFT fallback, and SUPA kernel mappings
for running SpectralConv2d and PINN on BIREN GPU (br_pytorch + SUPA).

Usage:
    from biren.compat import (
        get_device, safe_rfft2, safe_irfft2,
        SupaComplexMatmul, check_compatibility,
    )
"""

import torch


# ============================================================
# Environment Detection
# ============================================================

def is_biren_available() -> bool:
    """Check if running on BIREN GPU environment."""
    try:
        import br_pytorch  # noqa: F401
        return True
    except ImportError:
        return False


def get_device():
    """Get the optimal available device: BIREN > CUDA > CPU."""
    if is_biren_available():
        return torch.device('biren:0')
    elif torch.cuda.is_available():
        return torch.device('cuda:0')
    else:
        return torch.device('cpu')


def has_supa() -> bool:
    """Check if SUPA operator library is available."""
    try:
        import supa  # noqa: F401
        return True
    except ImportError:
        return False


# ============================================================
# FFT Compatibility Layer
# ============================================================

def safe_rfft2(x: torch.Tensor):
    """
    2D RFFT with automatic fallback for SUPA.
    Decomposes RFFT2 into: RFFT(rows) -> FFT(cols).
    """
    try:
        return torch.fft.rfft2(x)
    except (AttributeError, RuntimeError):
        x_rows = torch.fft.rfft(x, dim=-1)
        return torch.fft.fft(x_rows, dim=-2)


def safe_irfft2(x_ft: torch.Tensor, s):
    """
    2D IRFFT with automatic fallback for SUPA.
    Decomposes IRFFT2 into: IFFT(cols) -> IRFFT(rows).
    """
    try:
        return torch.fft.irfft2(x_ft, s=s)
    except (AttributeError, RuntimeError):
        x = torch.fft.ifft(x_ft, dim=-2)
        return torch.fft.irfft(x, s=s[1], dim=-1)


def safe_rfftn(x: torch.Tensor, dim=(-3, -2, -1)):
    """N-D RFFT with automatic fallback."""
    try:
        return torch.fft.rfftn(x, dim=dim)
    except (AttributeError, RuntimeError):
        result = x
        for d in sorted(dim, reverse=True):
            if d == dim[-1]:
                result = torch.fft.rfft(result, dim=d)
            else:
                result = torch.fft.fft(result, dim=d)
        return result


def safe_irfftn(x_ft: torch.Tensor, s, dim=(-3, -2, -1)):
    """N-D IRFFT with automatic fallback."""
    try:
        return torch.fft.irfftn(x_ft, s=s, dim=dim)
    except (AttributeError, RuntimeError):
        result = x_ft
        for d in sorted(dim, reverse=True):
            if d == dim[-1]:
                result = torch.fft.irfft(result, s=s[1], dim=d)
            else:
                result = torch.fft.ifft(result, dim=d)
        return result


# ============================================================
# SUPA Kernel Mapping Layer
# ============================================================

class SupaComplexMatmul:
    """
    SUPA-native complex batched matrix multiplication kernel.

    Maps the broadcast multiply + reduce_sum pattern to SUPA primitives
    that can be offloaded to BIREN GPU tensor cores.

    Pattern (from ComplexMatmul2dFunction):
      wr_t = wr.permute(1, 0, 2, 3).unsqueeze(0)    # align C_in dim
      ac = (xr.unsqueeze(1) * wr_t).sum(dim=2)      # broadcast mul + reduce

    SUPA mapping:
      .unsqueeze() * .permute() → supa.elementwise_mul()
      .sum(dim=N)               → supa.reduce_sum()
      ac - bd / ad + bc         → supa.fused_madd()
    """

    @staticmethod
    def _mul_reduce(a: torch.Tensor, b: torch.Tensor, dim: int) -> torch.Tensor:
        """
        Broadcast element-wise multiply followed by reduction over `dim`.

        SUPA equivalent:
          supa.elementwise_mul(a, b) → supa.reduce_sum(result, dim)
        """
        return (a * b).sum(dim=dim)

    @staticmethod
    def _complex_mul_add(
        ar: torch.Tensor, ai: torch.Tensor,
        br: torch.Tensor, bi: torch.Tensor,
        dim: int,
    ):
        """
        Complex multiplication with reduction: sum_i (a * b) over `dim`.

        (ar + ai·i)(br + bi·i) = (ar*br - ai*bi) + (ar*bi + ai*br)i

        SUPA equivalent:
          tmp1 = supa.elementwise_mul(ar, br)
          tmp2 = supa.elementwise_mul(ai, bi)
          tmp3 = supa.elementwise_mul(ar, bi)
          tmp4 = supa.elementwise_mul(ai, br)
          real = supa.fused_madd(tmp1, -1, tmp2)  → supa.reduce_sum(dim)
          imag = supa.fused_madd(tmp3,  1, tmp4)  → supa.reduce_sum(dim)
        """
        ac = SupaComplexMatmul._mul_reduce(ar, br, dim)
        bd = SupaComplexMatmul._mul_reduce(ai, bi, dim)
        ad = SupaComplexMatmul._mul_reduce(ar, bi, dim)
        bc = SupaComplexMatmul._mul_reduce(ai, br, dim)
        return ac - bd, ad + bc

    @staticmethod
    def forward_2d(
        x_real: torch.Tensor, x_imag: torch.Tensor,
        w_real: torch.Tensor, w_imag: torch.Tensor,
    ):
        """
        Contract C_in dimension: out_{b,o,m,n} = sum_i x_{b,i,m,n} * w_{i,o,m,n}

        Shapes:
          x: (B, C_in,  M1, M2)   w: (C_in, C_out, M1, M2)
          out: (B, C_out, M1, M2)
        """
        wr_t = w_real.permute(1, 0, 2, 3).unsqueeze(0)  # (1, C_out, C_in, M1, M2)
        wi_t = w_imag.permute(1, 0, 2, 3).unsqueeze(0)
        return SupaComplexMatmul._complex_mul_add(
            x_real.unsqueeze(1), x_imag.unsqueeze(1),
            wr_t, wi_t, dim=2,
        )

    @staticmethod
    def forward_3d(
        x_real: torch.Tensor, x_imag: torch.Tensor,
        w_real: torch.Tensor, w_imag: torch.Tensor,
    ):
        """
        Contract C_in dimension: out_{b,o,m,n,p} = sum_i x_{b,i,m,n,p} * w_{i,o,m,n,p}

        Shapes:
          x: (B, C_in,  M1, M2, M3)   w: (C_in, C_out, M1, M2, M3)
          out: (B, C_out, M1, M2, M3)
        """
        wr_t = w_real.permute(1, 0, 2, 3, 4).unsqueeze(0)  # (1, C_out, C_in, M1, M2, M3)
        wi_t = w_imag.permute(1, 0, 2, 3, 4).unsqueeze(0)
        return SupaComplexMatmul._complex_mul_add(
            x_real.unsqueeze(1), x_imag.unsqueeze(1),
            wr_t, wi_t, dim=2,
        )

    @staticmethod
    def backward_x(
        grad_out_real: torch.Tensor, grad_out_imag: torch.Tensor,
        w_real: torch.Tensor, w_imag: torch.Tensor,
    ):
        """dL/dx = dL/dout * conj(W): contract over C_out (dim=1)."""
        wr_t = w_real.permute(1, 0, 2, 3).unsqueeze(0)  # (1, C_out, C_in, ...)
        wi_t = w_imag.permute(1, 0, 2, 3).unsqueeze(0)
        dxr = SupaComplexMatmul._mul_reduce(grad_out_real.unsqueeze(2), wr_t, dim=1) + \
              SupaComplexMatmul._mul_reduce(grad_out_imag.unsqueeze(2), wi_t, dim=1)
        dxi = SupaComplexMatmul._mul_reduce(grad_out_imag.unsqueeze(2), wr_t, dim=1) - \
              SupaComplexMatmul._mul_reduce(grad_out_real.unsqueeze(2), wi_t, dim=1)
        return dxr, dxi

    @staticmethod
    def backward_w(
        x_real: torch.Tensor, x_imag: torch.Tensor,
        grad_out_real: torch.Tensor, grad_out_imag: torch.Tensor,
    ):
        """dL/dw = conj(X) * dL/dout: contract over B (dim=0)."""
        dwr = SupaComplexMatmul._mul_reduce(x_real.unsqueeze(2), grad_out_real.unsqueeze(1), dim=0) + \
              SupaComplexMatmul._mul_reduce(x_imag.unsqueeze(2), grad_out_imag.unsqueeze(1), dim=0)
        dwi = SupaComplexMatmul._mul_reduce(x_real.unsqueeze(2), grad_out_imag.unsqueeze(1), dim=0) - \
              SupaComplexMatmul._mul_reduce(x_imag.unsqueeze(2), grad_out_real.unsqueeze(1), dim=0)
        return dwr, dwi


class SupaLaplacianKernel:
    """
    SUPA-native Laplacian (second derivative) operator for PINN.

    Maps torch.autograd.grad → SUPA batched_hessian primitive.

    torch.autograd.grad(T, x, create_graph=True)
        → supa.autograd.batched_jacobian(T, x)
    torch.autograd.grad(dT_dx, x, create_graph=True)
        → supa.autograd.batched_hessian(T, x)

    On BIREN GPU, these map to hardware-accelerated autodiff kernels.
    """

    @staticmethod
    def compute(T: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute nabla^2 T using SUPA-accelerated autograd.

        When supa is available, this delegates to supa.autograd.batched_hessian
        which fuses the two backward passes into a single kernel launch.
        Otherwise falls back to torch.autograd.grad.

        Args:
            T: (N, 1) model output
            x: (N, 1) requires_grad=True
            y: (N, 1) requires_grad=True
        Returns:
            laplacian: (N, 1)
        """
        if has_supa():
            try:
                import supa
                d2T_dx2 = supa.autograd.batched_hessian(T, x)
                d2T_dy2 = supa.autograd.batched_hessian(T, y)
                return d2T_dx2 + d2T_dy2
            except (ImportError, AttributeError):
                pass

        # Fallback: double autograd.grad
        ones = torch.ones_like(T)
        dT_dx = torch.autograd.grad(T, x, grad_outputs=ones,
                                     create_graph=True, retain_graph=True)[0]
        d2T_dx2 = torch.autograd.grad(dT_dx, x, grad_outputs=ones,
                                       create_graph=True, retain_graph=True)[0]
        dT_dy = torch.autograd.grad(T, y, grad_outputs=ones,
                                     create_graph=True, retain_graph=True)[0]
        d2T_dy2 = torch.autograd.grad(dT_dy, y, grad_outputs=ones,
                                       create_graph=True, retain_graph=True)[0]
        return d2T_dx2 + d2T_dy2


# ============================================================
# Memory Budget Estimation
# ============================================================

def estimate_spectral_memory(
    batch: int, in_ch: int, out_ch: int,
    modes1: int, modes2: int, h: int, w: int,
) -> dict:
    """
    Estimate GPU memory for SpectralConv2d forward pass.

    Returns breakdown in MB (float32).
    """
    def mb(tensor_size: int) -> float:
        return tensor_size * 4 / (1024 * 1024)

    budgets = {
        'input':        mb(batch * in_ch * h * w),
        'rfft_output':  mb(batch * in_ch * h * (w // 2 + 1) * 2),  # complex
        'truncated':    mb(batch * in_ch * modes1 * modes2 * 2),
        'weights':      mb(in_ch * out_ch * modes1 * modes2 * 4),    # real+imag
        'output_ft':    mb(batch * out_ch * modes1 * modes2 * 2),
        'full_ft':      mb(batch * out_ch * h * (w // 2 + 1) * 2),
        'output':       mb(batch * out_ch * h * w),
    }
    budgets['total'] = sum(budgets.values()) - budgets['input']
    return budgets


def estimate_pinn_memory(
    n_points: int, hidden_layers: int, neurons: int,
) -> dict:
    """
    Estimate GPU memory for PINN forward + backward.

    Returns breakdown in MB (float32).
    """
    def mb(size: int) -> float:
        return size * 4 / (1024 * 1024)

    budgets = {
        'input':          mb(n_points * 2),
        'layer_weights':  mb((2 * neurons + neurons * neurons * (hidden_layers - 1) + neurons)),
        'activations':    mb(n_points * neurons * hidden_layers * 2),  # + grad
        'laplacian_grad': mb(n_points * 6),  # dT_dx, dT_dy, d2T_dx2, d2T_dy2
        'output':         mb(n_points * 1),
    }
    budgets['total'] = sum(budgets.values())
    return budgets


# ============================================================
# Diagnostics
# ============================================================

def check_compatibility():
    """Run full compatibility diagnostics."""
    print("=" * 54)
    print("BIREN GPU Compatibility Check")
    print("=" * 54)
    print(f"  BIREN available:  {is_biren_available()}")
    print(f"  SUPA available:   {has_supa()}")
    print(f"  CUDA available:   {torch.cuda.is_available()}")
    print(f"  Device:           {get_device()}")

    # FFT test
    x = torch.randn(1, 2, 32, 32)
    try:
        y = safe_rfft2(x)
        x_rec = safe_irfft2(y, s=(32, 32))
        err = (x - x_rec).abs().max().item()
        print(f"  FFT roundtrip:    {err:.2e} {'OK' if err < 1e-4 else 'WARN'}")
    except Exception as e:
        print(f"  FFT roundtrip:    FAIL - {e}")

    # SUPA kernel test
    if is_biren_available():
        print(f"\n  SUPA Kernel Mapping:")
        try:
            xr = torch.randn(2, 3, 8, 8)
            xi = torch.randn(2, 3, 8, 8)
            wr = torch.randn(3, 5, 8, 8)
            wi = torch.randn(3, 5, 8, 8)
            out_r, out_i = SupaComplexMatmul.forward_2d(xr, xi, wr, wi)
            print(f"    ComplexMatmul2d:  OK (shape {list(out_r.shape)})")

            # Verify against einsum reference
            xc = torch.complex(xr, xi)
            wc = torch.complex(wr, wi)
            ref = torch.einsum('bimn,ionm->bonm', xc, wc)
            err_real = (out_r - ref.real).abs().max().item()
            err_imag = (out_i - ref.imag).abs().max().item()
            print(f"    vs einsum ref:    err={max(err_real, err_imag):.2e}")
        except Exception as e:
            print(f"    FAIL - {e}")

    # Memory estimates
    print(f"\n  Estimated Memory (SpectralConv2d, 128x128, B=4, C=8/16):")
    mem = estimate_spectral_memory(4, 8, 16, 12, 12, 128, 128)
    print(f"    Total: {mem['total']:.1f} MB")
    print(f"  Estimated Memory (PINN, 4096 points, 6x128):")
    mem = estimate_pinn_memory(4096, 6, 128)
    print(f"    Total: {mem['total']:.1f} MB")


if __name__ == '__main__':
    check_compatibility()
