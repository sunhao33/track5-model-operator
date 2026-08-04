"""
Verify the C++ torch.extension kernel against the Python autograd.Function.

Tests:
  1. C++ availability check
  2. Forward: C++ output == Python ComplexMatmul2dFunction output
  3. Backward: C++ gradients == Python ComplexMatmul2dFunction gradients
  4. 3D: C++ forward == Python ComplexMatmul3dFunction forward
  5. Performance: C++ vs Python timing

Usage:
    cd track5/spectral_conv2d
    python test_cpp_extension.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from spectral_conv2d import ComplexMatmul2dFunction, ComplexMatmul3dFunction
from cpp.complex_matmul_wrapper import (
    ComplexMatmul2dCpp, ComplexMatmul3dCpp, cpp_available,
)


def test_01_cpp_availability():
    """Check whether the C++ extension loaded."""
    print("=" * 60)
    print("Test 1: C++ Extension Availability")
    print(f"  C++ available: {cpp_available()}")
    if cpp_available():
        print("  [OK] C++ extension loaded successfully")
    else:
        print("  [SKIP] C++ extension not compiled — skipping parity tests")
        print("  Run: cd cpp && python setup.py install")
    print()
    return cpp_available()


def test_02_forward_2d(cpp_ok: bool = True):
    """Compare C++ and Python forward outputs."""
    print("=" * 60)
    print("Test 2: 2D Forward — C++ vs Python")

    if not cpp_ok:
        print("  [SKIP] C++ extension not available")
        print()
        return

    xr = torch.randn(2, 3, 8, 8)
    xi = torch.randn(2, 3, 8, 8)
    wr = torch.nn.Parameter(torch.randn(3, 5, 8, 8))
    wi = torch.nn.Parameter(torch.randn(3, 5, 8, 8))

    # Python version
    out_r_py, out_i_py = ComplexMatmul2dFunction.apply(xr, xi, wr, wi)

    # C++ version (or fallback)
    out_r_cpp, out_i_cpp = ComplexMatmul2dCpp.apply(xr, xi, wr, wi)

    err_r = (out_r_py - out_r_cpp).abs().max().item()
    err_i = (out_i_py - out_i_cpp).abs().max().item()
    max_err = max(err_r, err_i)

    print(f"  Python output:  shape {list(out_r_py.shape)}")
    print(f"  C++ output:     shape {list(out_r_cpp.shape)}")
    print(f"  Max diff real:  {err_r:.2e}")
    print(f"  Max diff imag:  {err_i:.2e}")
    if max_err < 1e-6:
        print(f"  [OK] Forward outputs match (max diff = {max_err:.2e})")
    else:
        print(f"  [FAIL] Forward outputs mismatch (max diff = {max_err:.2e})")
    print()


def test_03_backward_2d(cpp_ok: bool = True):
    """Compare C++ and Python backward gradients."""
    print("=" * 60)
    print("Test 3: 2D Backward — C++ vs Python")

    if not cpp_ok:
        print("  [SKIP] C++ extension not available")
        print()
        return

    xr = torch.randn(2, 3, 8, 8, requires_grad=True)
    xi = torch.randn(2, 3, 8, 8, requires_grad=True)
    wr = torch.randn(3, 5, 8, 8, requires_grad=True)
    wi = torch.randn(3, 5, 8, 8, requires_grad=True)

    # Python version
    out_r_py, out_i_py = ComplexMatmul2dFunction.apply(xr, xi, wr, wi)
    loss_py = (out_r_py ** 2).sum() + (out_i_py ** 2).sum()
    loss_py.backward()
    xr_grad_py = xr.grad.clone(); xi_grad_py = xi.grad.clone()
    wr_grad_py = wr.grad.clone(); wi_grad_py = wi.grad.clone()

    # Reset
    xr.grad = None; xi.grad = None; wr.grad = None; wi.grad = None

    # C++ version
    out_r_cpp, out_i_cpp = ComplexMatmul2dCpp.apply(xr, xi, wr, wi)
    loss_cpp = (out_r_cpp ** 2).sum() + (out_i_cpp ** 2).sum()
    loss_cpp.backward()
    xr_grad_cpp = xr.grad.clone(); xi_grad_cpp = xi.grad.clone()
    wr_grad_cpp = wr.grad.clone(); wi_grad_cpp = wi.grad.clone()

    diffs = [
        ('dx_real',  xr_grad_py, xr_grad_cpp),
        ('dx_imag',  xi_grad_py, xi_grad_cpp),
        ('dw_real',  wr_grad_py, wr_grad_cpp),
        ('dw_imag',  wi_grad_py, wi_grad_cpp),
    ]

    all_ok = True
    for name, g_py, g_cpp in diffs:
        diff = (g_py - g_cpp).abs().max().item()
        status = "OK" if diff < 1e-6 else "FAIL"
        if diff >= 1e-6:
            all_ok = False
        print(f"  {name}: max diff = {diff:.2e}  [{status}]")

    if all_ok:
        print(f"  [OK] All gradients match within tolerance")
    else:
        print(f"  [FAIL] Gradient mismatch detected")
    print()


def test_04_forward_3d(cpp_ok: bool = True):
    """Compare C++ and Python forward outputs for 3D."""
    print("=" * 60)
    print("Test 4: 3D Forward — C++ vs Python")

    if not cpp_ok:
        print("  [SKIP] C++ extension not available")
        print()
        return

    xr = torch.randn(1, 2, 4, 4, 4)
    xi = torch.randn(1, 2, 4, 4, 4)
    wr = torch.randn(2, 3, 4, 4, 4)
    wi = torch.randn(2, 3, 4, 4, 4)

    out_r_py, out_i_py = ComplexMatmul3dFunction.apply(xr, xi, wr, wi)
    out_r_cpp, out_i_cpp = ComplexMatmul3dCpp.apply(xr, xi, wr, wi)

    err_r = (out_r_py - out_r_cpp).abs().max().item()
    err_i = (out_i_py - out_i_cpp).abs().max().item()

    print(f"  Python output:  shape {list(out_r_py.shape)}")
    print(f"  C++ output:     shape {list(out_r_cpp.shape)}")
    print(f"  Max diff real:  {err_r:.2e}")
    print(f"  Max diff imag:  {err_i:.2e}")
    if max(err_r, err_i) < 1e-6:
        print(f"  [OK] 3D Forward outputs match")
    else:
        print(f"  [FAIL] 3D Forward outputs mismatch")
    print()


def test_05_performance(cpp_ok: bool = True):
    """Compare C++ vs Python execution time."""
    print("=" * 60)
    print("Test 5: Performance — C++ vs Python")

    if not cpp_ok:
        print("  [SKIP] C++ extension not available")
        print()
        return

    xr = torch.randn(4, 16, 16, 16)
    xi = torch.randn(4, 16, 16, 16)
    wr = torch.randn(16, 16, 16, 16)
    wi = torch.randn(16, 16, 16, 16)

    # Warm-up
    for _ in range(10):
        ComplexMatmul2dFunction.apply(xr, xi, wr, wi)
        ComplexMatmul2dCpp.apply(xr, xi, wr, wi)

    # Benchmark Python
    n_runs = 100
    t0 = time.perf_counter()
    for _ in range(n_runs):
        ComplexMatmul2dFunction.apply(xr, xi, wr, wi)
    t_py = (time.perf_counter() - t0) / n_runs * 1000

    # Benchmark C++
    t0 = time.perf_counter()
    for _ in range(n_runs):
        ComplexMatmul2dCpp.apply(xr, xi, wr, wi)
    t_cpp = (time.perf_counter() - t0) / n_runs * 1000

    print(f"  Python (autograd.Function):  {t_py:.3f} ms/call")
    print(f"  C++    (torch.extension):    {t_cpp:.3f} ms/call")
    speedup = t_py / t_cpp if t_cpp > 0 else float('inf')
    print(f"  Speedup:                     {speedup:.2f}x")
    print(f"  Note: C++ uses ATen ops (same as Python). "
          f"On GPU/SUPA, further acceleration expected.")
    print()


if __name__ == '__main__':
    cpp_ok = test_01_cpp_availability()
    test_02_forward_2d(cpp_ok)
    test_03_backward_2d(cpp_ok)
    test_04_forward_3d(cpp_ok)
    test_05_performance(cpp_ok)

    print("=" * 60)
    if cpp_ok:
        print("All C++ extension tests completed!")
    else:
        print("C++ extension tests skipped — build with: cd cpp && python setup.py install")
