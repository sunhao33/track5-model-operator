"""
Python wrapper for C++ torch.extension ComplexMatmul kernels.

Provides drop-in replacements for ComplexMatmul2dFunction and
ComplexMatmul3dFunction with automatic fallback to Python autograd.Function
when the C++ extension is not compiled.

Usage:
    from cpp.complex_matmul_wrapper import ComplexMatmul2dCpp

    out_real, out_imag = ComplexMatmul2dCpp.apply(x_real, x_imag, w_real, w_imag)
"""

import torch

# Try loading the C++ extension; fall back gracefully
_CPP_AVAILABLE = False
_complex_matmul = None

try:
    import torch.utils.cpp_extension
    import os as _os

    _cpp_dir = _os.path.dirname(_os.path.abspath(__file__))
    _cpp_source = _os.path.join(_cpp_dir, 'complex_matmul.cpp')

    _complex_matmul = torch.utils.cpp_extension.load(
        name='complex_matmul',
        sources=[_cpp_source],
        verbose=False,
    )
    _CPP_AVAILABLE = True
except Exception:
    pass


def cpp_available() -> bool:
    """Check if the C++ extension was loaded successfully."""
    return _CPP_AVAILABLE


# ============================================================
#  Python autograd.Function wrappers
# ============================================================

class ComplexMatmul2dCpp(torch.autograd.Function):
    """
    C++ torch.extension version of ComplexMatmul2dFunction.

    Falls back to Python broadcast mul + reduce_sum if C++ extension
    is not compiled. Both produce identical results.
    """

    @staticmethod
    def forward(ctx, x_real, x_imag, w_real, w_imag):
        if _CPP_AVAILABLE:
            out_r, out_i = _complex_matmul.forward_2d(
                x_real, x_imag, w_real, w_imag)
        else:
            # Fallback: pure Python (identical to ComplexMatmul2dFunction)
            wr_t = w_real.permute(1, 0, 2, 3).unsqueeze(0)
            wi_t = w_imag.permute(1, 0, 2, 3).unsqueeze(0)
            ac = (x_real.unsqueeze(1) * wr_t).sum(dim=2)
            bd = (x_imag.unsqueeze(1) * wi_t).sum(dim=2)
            ad = (x_real.unsqueeze(1) * wi_t).sum(dim=2)
            bc = (x_imag.unsqueeze(1) * wr_t).sum(dim=2)
            out_r = ac - bd
            out_i = ad + bc

        ctx.save_for_backward(x_real, x_imag, w_real, w_imag)
        return out_r, out_i

    @staticmethod
    def backward(ctx, grad_out_real, grad_out_imag):
        xr, xi, wr, wi = ctx.saved_tensors

        if _CPP_AVAILABLE:
            dxr, dxi = _complex_matmul.backward_x_2d(
                grad_out_real, grad_out_imag, wr, wi)
            dwr, dwi = _complex_matmul.backward_w_2d(
                xr, xi, grad_out_real, grad_out_imag)
        else:
            # Fallback: pure Python
            wr_t = wr.permute(1, 0, 2, 3).unsqueeze(0)
            wi_t = wi.permute(1, 0, 2, 3).unsqueeze(0)
            dxr = (grad_out_real.unsqueeze(2) * wr_t).sum(dim=1) + \
                  (grad_out_imag.unsqueeze(2) * wi_t).sum(dim=1)
            dxi = (grad_out_imag.unsqueeze(2) * wr_t).sum(dim=1) - \
                  (grad_out_real.unsqueeze(2) * wi_t).sum(dim=1)
            dwr = (xr.unsqueeze(2) * grad_out_real.unsqueeze(1)).sum(dim=0) + \
                  (xi.unsqueeze(2) * grad_out_imag.unsqueeze(1)).sum(dim=0)
            dwi = (xr.unsqueeze(2) * grad_out_imag.unsqueeze(1)).sum(dim=0) - \
                  (xi.unsqueeze(2) * grad_out_real.unsqueeze(1)).sum(dim=0)

        return dxr, dxi, dwr, dwi


class ComplexMatmul3dCpp(torch.autograd.Function):
    """C++ torch.extension version of ComplexMatmul3dFunction."""

    @staticmethod
    def forward(ctx, x_real, x_imag, w_real, w_imag):
        if _CPP_AVAILABLE:
            out_r, out_i = _complex_matmul.forward_3d(
                x_real, x_imag, w_real, w_imag)
        else:
            wr_t = w_real.permute(1, 0, 2, 3, 4).unsqueeze(0)
            wi_t = w_imag.permute(1, 0, 2, 3, 4).unsqueeze(0)
            ac = (x_real.unsqueeze(1) * wr_t).sum(dim=2)
            bd = (x_imag.unsqueeze(1) * wi_t).sum(dim=2)
            ad = (x_real.unsqueeze(1) * wi_t).sum(dim=2)
            bc = (x_imag.unsqueeze(1) * wr_t).sum(dim=2)
            out_r = ac - bd
            out_i = ad + bc

        ctx.save_for_backward(x_real, x_imag, w_real, w_imag)
        return out_r, out_i

    @staticmethod
    def backward(ctx, grad_out_real, grad_out_imag):
        xr, xi, wr, wi = ctx.saved_tensors

        if _CPP_AVAILABLE:
            dxr, dxi = _complex_matmul.backward_x_3d(
                grad_out_real, grad_out_imag, wr, wi)
            dwr, dwi = _complex_matmul.backward_w_3d(
                xr, xi, grad_out_real, grad_out_imag)
        else:
            wr_t = wr.permute(1, 0, 2, 3, 4).unsqueeze(0)
            wi_t = wi.permute(1, 0, 2, 3, 4).unsqueeze(0)
            dxr = (grad_out_real.unsqueeze(2) * wr_t).sum(dim=1) + \
                  (grad_out_imag.unsqueeze(2) * wi_t).sum(dim=1)
            dxi = (grad_out_imag.unsqueeze(2) * wr_t).sum(dim=1) - \
                  (grad_out_real.unsqueeze(2) * wi_t).sum(dim=1)
            dwr = (xr.unsqueeze(2) * grad_out_real.unsqueeze(1)).sum(dim=0) + \
                  (xi.unsqueeze(2) * grad_out_imag.unsqueeze(1)).sum(dim=0)
            dwi = (xr.unsqueeze(2) * grad_out_imag.unsqueeze(1)).sum(dim=0) - \
                  (xi.unsqueeze(2) * grad_out_real.unsqueeze(1)).sum(dim=0)

        return dxr, dxi, dwr, dwi
