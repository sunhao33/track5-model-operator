"""
SpectralConv2d / SpectralConv3d correctness tests & performance benchmarks.

Tests:
  1. 2D Forward output shape
  2. 2D Relative error (vs independent einsum reference) + non-square modes
  3. 2D Gradient backpropagation + gradcheck
  4. 3D SpectralConv3d: forward, backward, gradcheck, edge cases
     (batch=1, modes=1, modes=D//2, non-cubic, large-C, einsum ref)
  4b. 2D SpectralConv2d edge cases (batch=1, modes=1, Nyquist,
      non-power-of-2, large-C, single-channel, ChannelSplitIrfft2 path)
  5. Kernel backend coverage (python/matmul/supa/cpp/pruned)
  6. Pruned DFT accuracy (forward+inverse vs rfft2/irfft2 reference)
  7. Performance benchmark (64x64, 128x128, 256x256)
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
    print("Test 2: Relative error vs independent einsum reference")

    torch.manual_seed(42)
    B, C_in, C_out, H, W = 1, 2, 3, 32, 32
    modes1, modes2 = 8, 8

    conv = SpectralConv2d(C_in, C_out, modes1, modes2)
    x = torch.randn(B, C_in, H, W)

    # Build frequency-domain reference using torch.einsum (independent of broadcast-mul path)
    x_ft = torch.fft.rfft2(x)
    xc = x_ft[:, :, :modes1, :modes2]
    wc = torch.complex(conv.weights_real, conv.weights_imag)
    ref_ft = torch.einsum('bimn,iomn->bomn', xc, wc)

    y_ft_ref = torch.zeros(B, C_out, H, W // 2 + 1, dtype=torch.complex64)
    y_ft_ref[:, :, :modes1, :modes2] = ref_ft
    y_ref = torch.fft.irfft2(y_ft_ref, s=(H, W))

    y_conv = conv(x)
    rel_error = (y_conv - y_ref).norm() / y_ref.norm()

    print(f"  Relative error vs einsum reference: {rel_error.item():.6e}")
    assert rel_error.item() < 1e-4, f"Error {rel_error.item():.2e} exceeds 1e-4!"
    print("  [OK] Within tolerance (1e-4)")
    print()

    # Also verify with non-square modes to catch dimension-swap bugs
    B2, C_in2, C_out2, H2, W2 = 1, 2, 3, 40, 48
    m1, m2 = 6, 8
    conv2 = SpectralConv2d(C_in2, C_out2, m1, m2)
    x2 = torch.randn(B2, C_in2, H2, W2)
    x2_ft = torch.fft.rfft2(x2)
    xc2 = x2_ft[:, :, :m1, :m2]
    wc2 = torch.complex(conv2.weights_real, conv2.weights_imag)
    ref2 = torch.einsum('bimn,iomn->bomn', xc2, wc2)
    y2_ref_ft = torch.zeros(B2, C_out2, H2, W2 // 2 + 1, dtype=torch.complex64)
    y2_ref_ft[:, :, :m1, :m2] = ref2
    y2_ref = torch.fft.irfft2(y2_ref_ft, s=(H2, W2))
    y2_conv = conv2(x2)
    err2 = (y2_conv - y2_ref).norm() / y2_ref.norm()
    print(f"  Non-square modes ({m1}x{m2}) error: {err2.item():.6e}")
    assert err2.item() < 1e-4
    print("  [OK] Non-square modes pass")


def test_backward():
    print("=" * 60)
    print("Test 3: Gradient backpropagation + numerical verification")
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
    print()

    # Numerical gradient verification via torch.autograd.gradcheck
    print("  gradcheck (float64, ComplexMatmulFunction):")
    from spectral_conv2d import ComplexMatmulFunction
    xr = torch.randn(2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    xi = torch.randn(2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    wr = torch.randn(3, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    wi = torch.randn(3, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(
        ComplexMatmulFunction.apply, (xr, xi, wr, wi),
        eps=1e-6, atol=1e-4, rtol=1e-3)
    assert ok, "gradcheck failed!"
    print("  [OK] gradcheck passed")


def test_3d():
    print("=" * 60)
    print("Test 4: 3D SpectralConv3d")

    # 4a. Forward shape
    print("  4a. Forward shape:")
    conv = SpectralConv3d(2, 4, modes1=4, modes2=4, modes3=4)
    x = torch.randn(1, 2, 16, 16, 16)
    y = conv(x)
    assert y.shape == (1, 4, 16, 16, 16), f"Expected (1,4,16,16,16), got {y.shape}"
    print(f"    Input:  {x.shape} -> Output: {y.shape}  [OK]")

    # 4b. Backward propagation
    print("  4b. Gradient backpropagation:")
    torch.manual_seed(42)
    conv = SpectralConv3d(3, 5, modes1=4, modes2=4, modes3=4)
    x = torch.randn(2, 3, 12, 12, 12, requires_grad=True)
    y = conv(x)
    loss = y.sum()
    loss.backward()
    assert x.grad is not None, "x.grad is None"
    assert conv.weights_real.grad is not None, "weights_real.grad is None"
    assert conv.weights_imag.grad is not None, "weights_imag.grad is None"
    assert not torch.isnan(x.grad).any(), "x.grad contains NaN"
    assert not torch.isnan(conv.weights_real.grad).any(), "w_real.grad contains NaN"
    print(f"    x.grad norm:      {x.grad.norm().item():.4f}")
    print(f"    w_real.grad norm: {conv.weights_real.grad.norm().item():.4f}")
    print(f"    w_imag.grad norm: {conv.weights_imag.grad.norm().item():.4f}")
    print("    [OK] Backward passes, no NaN")

    # 4c. gradcheck on ComplexMatmulFunction (3D path, 5D tensors)
    print("  4c. gradcheck (float64, ComplexMatmulFunction 3D):")
    from spectral_conv2d import ComplexMatmulFunction
    xr = torch.randn(1, 2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    xi = torch.randn(1, 2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    wr = torch.randn(2, 3, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    wi = torch.randn(2, 3, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(
        ComplexMatmulFunction.apply, (xr, xi, wr, wi),
        eps=1e-6, atol=1e-4, rtol=1e-3)
    assert ok, "3D gradcheck failed!"
    print("    [OK] 3D gradcheck passed")

    # 4d. Edge case: batch=1
    print("  4d. Edge case — batch=1:")
    conv = SpectralConv3d(2, 3, modes1=4, modes2=4, modes3=4)
    x = torch.randn(1, 2, 8, 8, 8, requires_grad=True)
    y = conv(x)
    assert y.shape == (1, 3, 8, 8, 8)
    y.sum().backward()
    assert x.grad is not None
    print(f"    batch=1 shape: {list(y.shape)}  [OK]")

    # 4e. Edge case: modes=1 (single frequency mode)
    print("  4e. Edge case — modes=1:")
    conv = SpectralConv3d(2, 3, modes1=1, modes2=1, modes3=1)
    x = torch.randn(2, 2, 8, 8, 8, requires_grad=True)
    y = conv(x)
    assert y.shape == (2, 3, 8, 8, 8)
    y.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()
    print(f"    modes=1 shape: {list(y.shape)}  [OK]")

    # 4f. Edge case: modes=H//2 (max frequency modes, Nyquist)
    print("  4f. Edge case — modes=D//2:")
    conv = SpectralConv3d(2, 3, modes1=4, modes2=4, modes3=4)
    x = torch.randn(2, 2, 8, 8, 8, requires_grad=True)
    y = conv(x)
    assert y.shape == (2, 3, 8, 8, 8)
    y.sum().backward()
    assert x.grad is not None
    print(f"    modes=H//2 shape: {list(y.shape)}  [OK]")

    # 4g. Edge case: non-cubic spatial dimensions
    print("  4g. Edge case — non-cubic (8×12×16):")
    conv = SpectralConv3d(2, 3, modes1=4, modes2=5, modes3=6)
    x = torch.randn(2, 2, 8, 12, 16, requires_grad=True)
    y = conv(x)
    assert y.shape == (2, 3, 8, 12, 16)
    y.sum().backward()
    assert x.grad is not None
    print(f"    non-cubic shape: {list(y.shape)}  [OK]")

    # 4h. Edge case: large channel count
    print("  4h. Edge case — large channels (C=16→32):")
    conv = SpectralConv3d(16, 32, modes1=4, modes2=4, modes3=4)
    x = torch.randn(1, 16, 8, 8, 8, requires_grad=True)
    y = conv(x)
    assert y.shape == (1, 32, 8, 8, 8)
    y.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()
    print(f"    large-C shape: {list(y.shape)}  [OK]")

    # 4i. Relative error vs einsum reference (3D)
    print("  4i. Relative error vs einsum reference:")
    torch.manual_seed(42)
    conv = SpectralConv3d(2, 3, modes1=3, modes2=4, modes3=5)
    x = torch.randn(1, 2, 8, 10, 12)
    x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))
    xc = x_ft[:, :, :3, :4, :5]
    wc = torch.complex(conv.weights_real, conv.weights_imag)
    ref_ft = torch.einsum('bimno,ijmno->bjmno', xc, wc)
    ref_ft_pad = torch.zeros(1, 3, 8, 10, 6, dtype=torch.complex64)
    ref_ft_pad[:, :, :3, :4, :5] = ref_ft
    y_ref = torch.fft.irfftn(ref_ft_pad, s=(8, 10, 12), dim=(-3, -2, -1))
    y_conv = conv(x)
    rel_error = (y_conv - y_ref).norm() / y_ref.norm()
    print(f"    3D rel error vs einsum: {rel_error.item():.6e}")
    assert rel_error.item() < 1e-4, f"3D error {rel_error.item():.2e} exceeds 1e-4"
    print("    [OK] 3D matches reference")


def test_kernel_backends():
    """Test all available kernel backends (python, supa, cpp)."""
    print("=" * 60)
    print("Test 5: Kernel backend coverage")

    torch.manual_seed(42)
    B, C_in, C_out, H, W = 1, 2, 3, 32, 32
    modes1, modes2 = 8, 8

    backends = {
        'python': True,
        'matmul': True,  # always available (pure PyTorch)
        'pruned': True,  # always available (pure PyTorch, requires H,W)
        'supa': False,
        'cpp': False,
    }

    # Detect SUPA availability
    try:
        import torch_br.supa as supa
        if supa.is_available():
            backends['supa'] = True
    except ImportError:
        pass

    # Detect C++ extension availability
    try:
        from cpp.complex_matmul_wrapper import cpp_available
        backends['cpp'] = cpp_available()
    except ImportError:
        pass

    for kernel_name, available in backends.items():
        if not available:
            print(f"  kernel='{kernel_name}': SKIP (not available)")
            continue
        try:
            kwargs = {}
            if kernel_name == 'pruned':
                kwargs = {'H': H, 'W': W}
            conv = SpectralConv2d(C_in, C_out, modes1, modes2, kernel=kernel_name, **kwargs)
            x = torch.randn(B, C_in, H, W)
            y = conv(x)
            assert y.shape == (B, C_out, H, W), f"Shape mismatch: {y.shape}"
            loss = y.sum()
            loss.backward()
            assert conv.weights_real.grad is not None, "weights_real.grad is None"
            print(f"  kernel='{kernel_name}': [OK] fwd+bwd passed, shape={y.shape}")
        except Exception as e:
            print(f"  kernel='{kernel_name}': FAIL - {e}")
            raise

    print(f"  Coverage: {sum(1 for v in backends.values() if v)}/{len(backends)} backends tested")


def test_2d_boundary():
    """2D SpectralConv2d edge cases — mirrors 3D boundary coverage."""
    print("=" * 60)
    print("Test 4b: 2D SpectralConv2d edge cases")

    # Edge case 1: batch=1
    print("  1. batch=1:")
    conv = SpectralConv2d(3, 4, modes1=8, modes2=8)
    x = torch.randn(1, 3, 32, 32, requires_grad=True)
    y = conv(x)
    assert y.shape == (1, 4, 32, 32)
    y.sum().backward()
    assert x.grad is not None
    print(f"     shape={list(y.shape)}  [OK]")

    # Edge case 2: modes=1 (single frequency mode)
    print("  2. modes=1:")
    conv = SpectralConv2d(3, 4, modes1=1, modes2=1)
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    y = conv(x)
    assert y.shape == (2, 4, 32, 32)
    y.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()
    print(f"     shape={list(y.shape)}  [OK]")

    # Edge case 3: modes=H//2 (Nyquist limit)
    print("  3. modes=H//2 (Nyquist):")
    conv = SpectralConv2d(2, 3, modes1=8, modes2=8)
    x = torch.randn(2, 2, 16, 16, requires_grad=True)
    y = conv(x)
    assert y.shape == (2, 3, 16, 16)
    y.sum().backward()
    assert x.grad is not None
    print(f"     shape={list(y.shape)}  [OK]")

    # Edge case 4: non-power-of-2 spatial (e.g. 30×40)
    print("  4. non-power-of-2 (30×40):")
    conv = SpectralConv2d(2, 3, modes1=5, modes2=6)
    x = torch.randn(2, 2, 30, 40, requires_grad=True)
    y = conv(x)
    assert y.shape == (2, 3, 30, 40)
    y.sum().backward()
    assert x.grad is not None
    print(f"     shape={list(y.shape)}  [OK]")

    # Edge case 5: large channels (16→32)
    print("  5. large channels (16→32):")
    conv = SpectralConv2d(16, 32, modes1=8, modes2=8)
    x = torch.randn(1, 16, 32, 32, requires_grad=True)
    y = conv(x)
    assert y.shape == (1, 32, 32, 32)
    y.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()
    print(f"     shape={list(y.shape)}  [OK]")

    # Edge case 6: single channel in/out
    print("  6. single channel (1→1):")
    conv = SpectralConv2d(1, 1, modes1=4, modes2=4)
    x = torch.randn(2, 1, 16, 16, requires_grad=True)
    y = conv(x)
    assert y.shape == (2, 1, 16, 16)
    y.sum().backward()
    assert x.grad is not None
    print(f"     shape={list(y.shape)}  [OK]")

    # Edge case 7: triggers ChannelSplitIrfft2 path (C_out>16, H*W>=256*256)
    print("  7. ChannelSplitIrfft2 path (C=8→32, 256×256):")
    conv = SpectralConv2d(8, 32, modes1=12, modes2=12)
    x = torch.randn(1, 8, 256, 256, requires_grad=True)
    y = conv(x)
    assert y.shape == (1, 32, 256, 256)
    y.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()
    print(f"     shape={list(y.shape)}  [OK]")

    print("  All 2D boundary tests passed\n")


def test_pruned_dft_accuracy():
    """Verify pruned DFT matrices match rfft2/irfft2 reference."""
    print("=" * 60)
    print("Test 6: Pruned DFT accuracy (forward + inverse vs rfft2/irfft2)")

    torch.manual_seed(42)
    B, C, H, W = 1, 2, 64, 64
    modes1, modes2 = 12, 12

    from spectral_conv2d import _build_pruned_dft_matrices, _pruned_rfft2, _pruned_irfft2
    D1, D2, I1, I2 = _build_pruned_dft_matrices(H, W, modes1, modes2)

    x = torch.randn(B, C, H, W)

    # Forward: pruned DFT vs rfft2
    x_ft_ref = torch.fft.rfft2(x)[:, :, :modes1, :modes2]
    x_ft_pruned = _pruned_rfft2(x, D1, D2)
    fwd_error = (x_ft_pruned - x_ft_ref).abs().max().item()
    fwd_rel = (x_ft_pruned - x_ft_ref).norm() / x_ft_ref.norm()
    print(f"  Forward DFT:  max_abs_err={fwd_error:.2e}, rel_err={fwd_rel.item():.2e}")
    assert fwd_rel.item() < 1e-4, f"Forward DFT error {fwd_rel.item():.2e} exceeds 1e-4"

    # Inverse: pruned IDFT vs irfft2
    y_ref = torch.fft.irfft2(x_ft_ref, s=(H, W))
    y_pruned = _pruned_irfft2(x_ft_pruned, I1, I2, H, W)
    inv_error = (y_pruned - y_ref).abs().max().item()
    inv_rel = (y_pruned - y_ref).norm() / y_ref.norm()
    print(f"  Inverse DFT:  max_abs_err={inv_error:.2e}, rel_err={inv_rel.item():.2e}")
    assert inv_rel.item() < 1e-4, f"Inverse DFT error {inv_rel.item():.2e} exceeds 1e-4"

    # End-to-end: pruned rfft2 → complex matmul → pruned irfft2 vs full FFT path
    conv_ref = SpectralConv2d(C, 3, modes1, modes2, kernel='python')
    conv_p = SpectralConv2d(C, 3, modes1, modes2, kernel='pruned', H=H, W=W)
    conv_p.weights_real.data.copy_(conv_ref.weights_real.data)
    conv_p.weights_imag.data.copy_(conv_ref.weights_imag.data)

    y_ref = conv_ref(x)
    y_p = conv_p(x)
    e2e_rel = (y_p - y_ref).norm() / y_ref.norm()
    print(f"  End-to-end:   rel_err vs FFT path = {e2e_rel.item():.2e}")
    assert e2e_rel.item() < 1e-4, f"End-to-end error {e2e_rel.item():.2e} exceeds 1e-4"
    print("  [OK] Pruned DFT matches reference within tolerance\n")


def benchmark(sizes=None):
    if sizes is None:
        sizes = [(64, 64), (128, 128), (256, 256)]

    print("=" * 60)
    print("Test 7: Performance benchmark")
    print(f"{'Config':<18} {'Size':<10} {'Forward (ms)':<15} {'Backward (ms)':<15} {'Mem (MB)':<12}")
    print("-" * 70)

    configs = [
        ('default (16→16)', 16, 16, 16, False),
        ('official (32→64)', 32, 64, 16, False),
        ('pruned (16→16)', 16, 16, 16, True),
    ]

    for label, cin, cout, modes, use_pruned in configs:
        for H, W in sizes:
            kwargs = {}
            if use_pruned:
                kwargs = {'kernel': 'pruned', 'H': H, 'W': W}
            conv = SpectralConv2d(cin, cout, modes1=modes, modes2=modes, **kwargs)
            try:
                x = torch.randn(4, cin, H, W)

                # Warmup
                for _ in range(5):
                    y = conv(x)
                    y.sum().backward()

                # Forward timing (median of 20)
                fwd_times = []
                for _ in range(20):
                    t0 = time.perf_counter()
                    y = conv(x)
                    fwd_times.append((time.perf_counter() - t0) * 1000)
                fwd_times.sort()
                t_fwd = fwd_times[len(fwd_times) // 2]

                # Backward timing (median of 20)
                bwd_times = []
                for _ in range(20):
                    y = conv(x)
                    t0 = time.perf_counter()
                    y.sum().backward()
                    bwd_times.append((time.perf_counter() - t0) * 1000)
                bwd_times.sort()
                t_bwd = bwd_times[len(bwd_times) // 2]

                # Memory estimate
                mem = x.element_size() * x.numel() * 3 / 1024 / 1024

                print(f"{label:<18} {f'{H}x{W}':<10} {t_fwd:<15.3f} {t_bwd:<15.3f} {mem:<12.1f}")
            except Exception as e:
                print(f"{label:<18} {f'{H}x{W}':<10} SKIP: {e}")


if __name__ == '__main__':
    test_forward_shape()
    test_relative_error()
    test_backward()
    test_3d()
    test_2d_boundary()
    test_kernel_backends()
    test_pruned_dft_accuracy()
    benchmark()
    print("\n" + "=" * 60)
    print("All tests completed!")
