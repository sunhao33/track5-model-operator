"""
SpectralConv2d correctness tests & performance benchmarks.

Tests:
  1. Forward output shape
  2. Relative error (vs manual frequency-domain computation)
  3. Gradient backpropagation
  4. 3D version
  5. Performance benchmark (64x64, 128x128, 256x256)
"""

import torch
import time
import sys
sys.path.insert(0, '.')

from spectral_conv2d import SpectralConv2d, SpectralConv3d


def test_forward_shape():
    print("=" * 60)
    print("Test 1: Forward output shape")
    conv = SpectralConv2d(in_channels=3, out_channels=8, modes1=12, modes2=12)
    x = torch.randn(2, 3, 64, 64)
    y = conv(x)
    assert y.shape == (2, 8, 64, 64), f"Expected (2,8,64,64), got {y.shape}"
    print(f"  Input:  {x.shape} -> Output: {y.shape}  [OK]")


def test_relative_error():
    print("=" * 60)
    print("Test 2: Relative error vs manual computation")

    torch.manual_seed(42)
    B, C_in, C_out, H, W = 1, 2, 3, 32, 32
    modes1, modes2 = 8, 8

    conv = SpectralConv2d(C_in, C_out, modes1, modes2)
    x = torch.randn(B, C_in, H, W)

    # Manual: RFFT2 -> truncate -> complex matmul -> IRFFT2
    x_ft = torch.fft.rfft2(x)
    x_ft_trunc = x_ft[:, :, :modes1, :modes2]

    # Match the layer's complex matmul formula — 广播乘 + sum over C_in
    # xr: (B, C_in, M1, M2), wr: (C_in, C_out, M1, M2), contract over C_in
    xr, xi = x_ft_trunc.real, x_ft_trunc.imag
    wr, wi = conv.weights_real, conv.weights_imag
    wr_t = wr.permute(1, 0, 2, 3).unsqueeze(0)  # (1, C_out, C_in, M1, M2)
    wi_t = wi.permute(1, 0, 2, 3).unsqueeze(0)
    fr = ((xr.unsqueeze(1) * wr_t).sum(dim=2) -
          (xi.unsqueeze(1) * wi_t).sum(dim=2))
    fi = ((xr.unsqueeze(1) * wi_t).sum(dim=2) +
          (xi.unsqueeze(1) * wr_t).sum(dim=2))

    y_ft_manual = torch.zeros(B, C_out, H, W // 2 + 1, dtype=torch.complex64)
    y_ft_manual[:, :, :modes1, :modes2] = torch.complex(fr, fi)
    y_manual = torch.fft.irfft2(y_ft_manual, s=(H, W))

    y_conv = conv(x)
    rel_error = (y_conv - y_manual).norm() / y_manual.norm()

    print(f"  Relative error: {rel_error.item():.6e}")
    assert rel_error.item() < 1e-4, f"Error {rel_error.item():.2e} exceeds 1e-4!"
    print("  [OK] Within tolerance (1e-4)")


def test_backward():
    print("=" * 60)
    print("Test 3: Gradient backpropagation")
    conv = SpectralConv2d(3, 8, 10, 10)
    x = torch.randn(2, 3, 48, 48, requires_grad=True)
    y = conv(x)
    loss = y.sum()
    loss.backward()

    assert x.grad is not None, "x.grad is None"
    assert conv.weights_real.grad is not None, "weights_real.grad is None"
    assert conv.weights_imag.grad is not None, "weights_imag.grad is None"
    print(f"  x.grad norm:      {x.grad.norm().item():.4f}")
    print(f"  w_real.grad norm: {conv.weights_real.grad.norm().item():.4f}")
    print(f"  w_imag.grad norm: {conv.weights_imag.grad.norm().item():.4f}")
    print("  [OK] Backward passes correctly")


def test_3d_forward():
    print("=" * 60)
    print("Test 4: 3D SpectralConv3d forward")
    conv = SpectralConv3d(2, 4, modes1=4, modes2=4, modes3=4)
    x = torch.randn(1, 2, 16, 16, 16)
    y = conv(x)
    assert y.shape == (1, 4, 16, 16, 16), f"Expected (1,4,16,16,16), got {y.shape}"
    print(f"  Input:  {x.shape} -> Output: {y.shape}  [OK]")


def benchmark(sizes=None):
    if sizes is None:
        sizes = [(64, 64), (128, 128), (256, 256)]

    print("=" * 60)
    print("Test 5: Performance benchmark")
    print(f"{'Size':<14} {'Forward (ms)':<15} {'Backward (ms)':<15} {'Mem (MB)':<12}")
    print("-" * 56)

    conv = SpectralConv2d(16, 16, modes1=16, modes2=16)
    for H, W in sizes:
        x = torch.randn(4, 16, H, W)

        # Warmup
        for _ in range(5):
            y = conv(x)
            y.sum().backward()

        # Forward timing
        t0 = time.perf_counter()
        for _ in range(20):
            y = conv(x)
        t_fwd = (time.perf_counter() - t0) / 20 * 1000

        # Backward timing
        t0 = time.perf_counter()
        for _ in range(20):
            y = conv(x)
            y.sum().backward()
        t_bwd = (time.perf_counter() - t0) / 20 * 1000 - t_fwd

        # Memory estimate
        mem = x.element_size() * x.numel() * 3 / 1024 / 1024

        print(f"{f'{H}x{W}':<14} {t_fwd:<15.3f} {t_bwd:<15.3f} {mem:<12.1f}")


if __name__ == '__main__':
    test_forward_shape()
    test_relative_error()
    test_backward()
    test_3d_forward()
    benchmark()
    print("\n" + "=" * 60)
    print("All tests completed!")
