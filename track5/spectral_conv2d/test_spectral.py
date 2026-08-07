"""
SpectralConv2d / SpectralConv3d correctness tests & performance benchmarks.

Tests:
  1. 2D Forward output shape
  2. 2D Relative error (vs einsum reference) + non-square modes
  3. 2D Gradient backpropagation + gradcheck
  4. 3D SpectralConv3d: forward, backward, gradcheck, 6 edge cases, einsum ref
  5. 2D SpectralConv2d edge cases (batch=1, modes=1, Nyquist,
     non-power-of-2, large-C, single-channel, ChannelSplitIrfft2 path)
  6. Kernel backend coverage (python/matmul/pruned/supa/cpp)
  7. Pruned DFT accuracy (forward+inverse vs rfft2/irfft2 reference)
  8. Performance benchmark (64×64, 128×128, 256×256)

Usage:
  python test_spectral.py          # full suite
  python test_spectral.py --quick  # skip 256×256 benchmark
"""

import torch
import time
import sys
sys.path.insert(0, '.')
from spectral_conv2d import SpectralConv2d, SpectralConv3d


# ============================================================
# Test 1: Forward output shape
# ============================================================
def test_forward_shape():
    print("=" * 60)
    print("Test 1: 2D Forward output shape")
    conv = SpectralConv2d(in_channels=3, out_channels=8, modes1=12, modes2=12)
    x = torch.randn(2, 3, 64, 64)
    y = conv(x)
    assert y.shape == (2, 8, 64, 64), f"Expected (2,8,64,64), got {y.shape}"
    print(f"  Input:  {x.shape} -> Output: {y.shape}  [OK]")


# ============================================================
# Test 2: Relative error vs einsum reference
# ============================================================
def test_relative_error():
    print("=" * 60)
    print("Test 2: 2D Relative error vs einsum reference")

    torch.manual_seed(42)
    B, C_in, C_out, H, W = 1, 2, 3, 32, 32
    modes1, modes2 = 8, 8

    conv = SpectralConv2d(C_in, C_out, modes1, modes2)
    x = torch.randn(B, C_in, H, W)

    x_ft = torch.fft.rfft2(x)                           # (B, C_in, H, W//2+1)
    wc1 = torch.complex(conv.weights1_real, conv.weights1_imag)
    wc2 = torch.complex(conv.weights2_real, conv.weights2_imag)

    # Region 1: positive frequencies [:modes1, :modes2]
    xc1 = x_ft[:, :, :modes1, :modes2]
    ref1 = torch.einsum('bimn,iomn->bomn', xc1, wc1)

    # Region 2: negative frequencies [-modes1:, :modes2]
    xc2 = x_ft[:, :, -modes1:, :modes2]
    ref2 = torch.einsum('bimn,iomn->bomn', xc2, wc2)

    y_ft_ref = torch.zeros(B, C_out, H, W // 2 + 1, dtype=torch.complex64)
    y_ft_ref[:, :, :modes1, :modes2] = ref1
    y_ft_ref[:, :, -modes1:, :modes2] = ref2
    y_ref = torch.fft.irfft2(y_ft_ref, s=(H, W))

    y_conv = conv(x)
    rel_error = (y_conv - y_ref).norm() / y_ref.norm()

    print(f"  Relative error vs einsum reference: {rel_error.item():.6e}")
    assert rel_error.item() < 1e-4, f"Error {rel_error.item():.2e} exceeds 1e-4!"
    print("  [OK] Within tolerance (1e-4)")

    # Non-square modes
    B2, C_in2, C_out2, H2, W2 = 1, 2, 3, 40, 48
    m1, m2 = 6, 8
    conv2 = SpectralConv2d(C_in2, C_out2, m1, m2)
    x2 = torch.randn(B2, C_in2, H2, W2)
    x2_ft = torch.fft.rfft2(x2)
    w2c1 = torch.complex(conv2.weights1_real, conv2.weights1_imag)
    w2c2 = torch.complex(conv2.weights2_real, conv2.weights2_imag)
    ref2a = torch.einsum('bimn,iomn->bomn', x2_ft[:, :, :m1, :m2], w2c1)
    ref2b = torch.einsum('bimn,iomn->bomn', x2_ft[:, :, -m1:, :m2], w2c2)
    y2_ref_ft = torch.zeros(B2, C_out2, H2, W2 // 2 + 1, dtype=torch.complex64)
    y2_ref_ft[:, :, :m1, :m2] = ref2a
    y2_ref_ft[:, :, -m1:, :m2] = ref2b
    y2_ref = torch.fft.irfft2(y2_ref_ft, s=(H2, W2))
    y2_conv = conv2(x2)
    err2 = (y2_conv - y2_ref).norm() / y2_ref.norm()
    print(f"  Non-square modes ({m1}x{m2}) error: {err2.item():.6e}")
    assert err2.item() < 1e-4
    print("  [OK] Non-square modes pass")


# ============================================================
# Test 3: Gradient backpropagation + gradcheck
# ============================================================
def test_backward():
    print("=" * 60)
    print("Test 3: 2D Gradient backpropagation + gradcheck")
    conv = SpectralConv2d(3, 8, 10, 10)
    x = torch.randn(2, 3, 48, 48, requires_grad=True)
    y = conv(x)
    loss = y.sum()
    loss.backward()

    assert x.grad is not None, "x.grad is None"
    assert conv.weights1_real.grad is not None, "weights1_real.grad is None"
    assert conv.weights1_imag.grad is not None, "weights1_imag.grad is None"
    assert conv.weights2_real.grad is not None, "weights2_real.grad is None"
    assert conv.weights2_imag.grad is not None, "weights2_imag.grad is None"
    print(f"  x.grad norm:        {x.grad.norm().item():.4f}")
    print(f"  w1_real.grad norm:  {conv.weights1_real.grad.norm().item():.4f}")
    print(f"  w1_imag.grad norm:  {conv.weights1_imag.grad.norm().item():.4f}")
    print(f"  w2_real.grad norm:  {conv.weights2_real.grad.norm().item():.4f}")
    print(f"  w2_imag.grad norm:  {conv.weights2_imag.grad.norm().item():.4f}")
    print("  [OK] Backward passes correctly")

    # gradcheck on ComplexMatmulFunction
    print("  gradcheck (float64, ComplexMatmulFunction 2D):")
    from spectral_conv2d import ComplexMatmulFunction
    xr = torch.randn(2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    xi = torch.randn(2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    wr = torch.randn(3, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    wi = torch.randn(3, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(
        ComplexMatmulFunction.apply, (xr, xi, wr, wi),
        eps=1e-6, atol=1e-4, rtol=1e-3)
    assert ok, "2D gradcheck failed!"
    print("  [OK] gradcheck passed")


# ============================================================
# Test 4: 3D SpectralConv3d
# ============================================================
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
    assert conv.weights1_real.grad is not None, "weights1_real.grad is None"
    assert conv.weights1_imag.grad is not None, "weights1_imag.grad is None"
    assert not torch.isnan(x.grad).any(), "x.grad contains NaN"
    assert not torch.isnan(conv.weights1_real.grad).any(), "w1_real.grad contains NaN"
    print(f"    x.grad norm:        {x.grad.norm().item():.4f}")
    print(f"    w1_real.grad norm:  {conv.weights1_real.grad.norm().item():.4f}")
    print(f"    w1_imag.grad norm:  {conv.weights1_imag.grad.norm().item():.4f}")
    print("    [OK] Backward passes, no NaN")

    # 4c. gradcheck (3D path, 5D tensors)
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

    # 4d—4h: Edge cases
    edges = [
        ("batch=1",         1, 2, 3, 4, 4, 4, 8, 8, 8),
        ("modes=1",         2, 2, 3, 1, 1, 1, 8, 8, 8),
        ("modes=D//2",      2, 2, 3, 4, 4, 4, 8, 8, 8),
        ("non-cubic",       2, 2, 3, 4, 5, 6, 8, 12, 16),
        ("large-C 16→32",   1, 16, 32, 4, 4, 4, 8, 8, 8),
    ]
    for name, B, cin, cout, m1, m2, m3, D, H, W in edges:
        print(f"  4. Edge case — {name}:")
        conv = SpectralConv3d(cin, cout, modes1=m1, modes2=m2, modes3=m3)
        x = torch.randn(B, cin, D, H, W, requires_grad=True)
        y = conv(x)
        assert y.shape == (B, cout, D, H, W)
        y.sum().backward()
        assert x.grad is not None and not torch.isnan(x.grad).any()
        print(f"    shape={list(y.shape)}  [OK]")

    # 4i. Relative error vs einsum reference
    print("  4i. Relative error vs einsum reference:")
    torch.manual_seed(42)
    conv = SpectralConv3d(2, 3, modes1=3, modes2=4, modes3=5)
    x = torch.randn(1, 2, 8, 10, 12)
    x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))

    wc1 = torch.complex(conv.weights1_real, conv.weights1_imag)
    wc2 = torch.complex(conv.weights2_real, conv.weights2_imag)
    wc3 = torch.complex(conv.weights3_real, conv.weights3_imag)
    wc4 = torch.complex(conv.weights4_real, conv.weights4_imag)

    ref1 = torch.einsum('bimno,ijmno->bjmno', x_ft[:, :, :3, :4, :5], wc1)
    ref2 = torch.einsum('bimno,ijmno->bjmno', x_ft[:, :, -3:, :4, :5], wc2)
    ref3 = torch.einsum('bimno,ijmno->bjmno', x_ft[:, :, :3, -4:, :5], wc3)
    ref4 = torch.einsum('bimno,ijmno->bjmno', x_ft[:, :, -3:, -4:, :5], wc4)

    ref_ft_pad = torch.zeros(1, 3, 8, 10, 6, dtype=torch.complex64)
    ref_ft_pad[:, :, :3, :4, :5] = ref1
    ref_ft_pad[:, :, -3:, :4, :5] = ref2
    ref_ft_pad[:, :, :3, -4:, :5] = ref3
    ref_ft_pad[:, :, -3:, -4:, :5] = ref4
    y_ref = torch.fft.irfftn(ref_ft_pad, s=(8, 10, 12), dim=(-3, -2, -1))
    y_conv = conv(x)
    rel_error = (y_conv - y_ref).norm() / y_ref.norm()
    print(f"    3D rel error vs einsum: {rel_error.item():.6e}")
    assert rel_error.item() < 1e-4, f"3D error {rel_error.item():.2e} exceeds 1e-4"
    print("    [OK] 3D matches reference")


# ============================================================
# Test 5: 2D boundary cases
# ============================================================
def test_2d_boundary():
    """2D SpectralConv2d edge cases — mirrors 3D boundary coverage."""
    print("=" * 60)
    print("Test 5: 2D SpectralConv2d edge cases")

    edges = [
        ("batch=1",          1, 3, 4,  8,  8,  32,  32),
        ("modes=1",          2, 3, 4,  1,  1,  32,  32),
        ("modes=H//2",       2, 2, 3,  8,  8,  16,  16),
        ("non-power-of-2",   2, 2, 3,  5,  6,  30,  40),
        ("large-C 16→32",    1, 16, 32, 8, 8,  32,  32),
        ("single-C 1→1",     2, 1, 1,  4,  4,  16,  16),
    ]
    for name, B, cin, cout, m1, m2, H, W in edges:
        print(f"  {name}:")
        conv = SpectralConv2d(cin, cout, modes1=m1, modes2=m2)
        x = torch.randn(B, cin, H, W, requires_grad=True)
        y = conv(x)
        assert y.shape == (B, cout, H, W)
        y.sum().backward()
        assert x.grad is not None and not torch.isnan(x.grad).any()
        print(f"    shape={list(y.shape)}  [OK]")

    # ChannelSplitIrfft2 path — requires C_out > 16 and H*W >= 256*256
    print("  ChannelSplitIrfft2 path (C=8→32, 256×256):")
    conv = SpectralConv2d(8, 32, modes1=12, modes2=12)
    x = torch.randn(1, 8, 256, 256, requires_grad=True)
    y = conv(x)
    assert y.shape == (1, 32, 256, 256)
    y.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()
    print(f"    shape={list(y.shape)}  [OK]")

    print("  All 2D boundary tests passed")


# ============================================================
# Test 6: Kernel backend coverage
# ============================================================
def test_kernel_backends():
    print("=" * 60)
    print("Test 6: Kernel backend coverage")

    torch.manual_seed(42)
    B, C_in, C_out, H, W = 1, 2, 3, 32, 32
    modes1, modes2 = 8, 8

    backends = {
        'python': True,
        'matmul': True,
        'pruned': True,
        'supa': False,
        'cpp': False,
    }
    try:
        import torch_br.supa as supa
        if supa.is_available():
            backends['supa'] = True
    except ImportError:
        pass
    try:
        from cpp.complex_matmul_wrapper import cpp_available
        backends['cpp'] = cpp_available()
    except ImportError:
        pass

    tested = 0
    for kernel_name, available in backends.items():
        if not available:
            print(f"  kernel='{kernel_name}': SKIP (not available)")
            continue
        try:
            kwargs = {'H': H, 'W': W} if kernel_name == 'pruned' else {}
            conv = SpectralConv2d(C_in, C_out, modes1, modes2, kernel=kernel_name, **kwargs)
            x = torch.randn(B, C_in, H, W)
            y = conv(x)
            assert y.shape == (B, C_out, H, W), f"Shape mismatch: {y.shape}"
            loss = y.sum()
            loss.backward()
            assert conv.weights1_real.grad is not None, "weights1_real.grad is None"
            print(f"  kernel='{kernel_name}': [OK] fwd+bwd passed, shape={y.shape}")
            tested += 1
        except Exception as e:
            print(f"  kernel='{kernel_name}': FAIL - {e}")
            raise

    print(f"  Coverage: {tested}/{len(backends)} backends tested")


# ============================================================
# Test 7: Pruned DFT accuracy
# ============================================================
def test_pruned_dft_accuracy():
    print("=" * 60)
    print("Test 7: Pruned DFT accuracy (forward + inverse vs rfft2/irfft2)")

    torch.manual_seed(42)
    B, C, H, W = 1, 2, 64, 64
    modes1, modes2 = 12, 12

    from spectral_conv2d import _build_pruned_dft_matrices, _pruned_rfft2, _pruned_irfft2
    D1, D2, _D1_neg, I1, I2, _I1_neg = _build_pruned_dft_matrices(H, W, modes1, modes2)

    x = torch.randn(B, C, H, W)

    x_ft_ref = torch.fft.rfft2(x)[:, :, :modes1, :modes2]
    x_ft_pruned = _pruned_rfft2(x, D1, D2)
    fwd_rel = (x_ft_pruned - x_ft_ref).norm() / x_ft_ref.norm()
    print(f"  Forward DFT:  rel_err={fwd_rel.item():.2e}")
    assert fwd_rel.item() < 1e-4

    y_ref = torch.fft.irfft2(x_ft_ref, s=(H, W))
    y_pruned = _pruned_irfft2(x_ft_pruned, I1, I2, H, W)
    inv_rel = (y_pruned - y_ref).norm() / y_ref.norm()
    print(f"  Inverse DFT:  rel_err={inv_rel.item():.2e}")
    assert inv_rel.item() < 1e-4

    conv_ref = SpectralConv2d(C, 3, modes1, modes2, kernel='python')
    conv_p = SpectralConv2d(C, 3, modes1, modes2, kernel='pruned', H=H, W=W)
    conv_p.weights1_real.data.copy_(conv_ref.weights1_real.data)
    conv_p.weights1_imag.data.copy_(conv_ref.weights1_imag.data)
    conv_p.weights2_real.data.copy_(conv_ref.weights2_real.data)
    conv_p.weights2_imag.data.copy_(conv_ref.weights2_imag.data)
    y_ref = conv_ref(x)
    y_p = conv_p(x)
    e2e_rel = (y_p - y_ref).norm() / y_ref.norm()
    print(f"  End-to-end:   rel_err vs FFT path = {e2e_rel.item():.2e}")
    assert e2e_rel.item() < 1e-4
    print("  [OK] Pruned DFT matches reference within tolerance")


# ============================================================
# Test 8: Performance benchmark
# ============================================================
def benchmark(sizes=None, quick=False):
    if sizes is None:
        sizes = [(64, 64), (128, 128)] if quick else [(64, 64), (128, 128), (256, 256)]

    warmup_n = 3
    repeat_n = 15

    print("=" * 60)
    mode = "quick" if quick else "full"
    print(f"Test 8: Performance benchmark ({mode}, w={warmup_n} r={repeat_n})")
    print(f"{'Config':<22} {'Size':<10} {'Fwd (ms)':<12} {'Bwd (ms)':<12} {'Mem':<10}")
    print("-" * 68)

    configs = [
        ('default (16→16)', 16, 16, 16, False),
        ('official (32→64)', 32, 64, 16, False),
        ('pruned (16→16)', 16, 16, 16, True),
    ]

    for label, cin, cout, modes, use_pruned in configs:
        for H, W in sizes:
            kwargs = {'kernel': 'pruned', 'H': H, 'W': W} if use_pruned else {}
            conv = SpectralConv2d(cin, cout, modes1=modes, modes2=modes, **kwargs)
            try:
                x = torch.randn(4, cin, H, W)

                # Warmup
                for _ in range(warmup_n):
                    y = conv(x)
                    y.sum().backward()
                    conv.zero_grad()

                # Forward (no_grad — clean measurement, no graph build overhead)
                fwd_times = []
                for _ in range(repeat_n):
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        y = conv(x)
                    fwd_times.append((time.perf_counter() - t0) * 1000)
                fwd_times.sort()
                t_fwd = fwd_times[len(fwd_times) // 2]

                # Backward
                bwd_times = []
                for _ in range(repeat_n):
                    y = conv(x)
                    t0 = time.perf_counter()
                    y.sum().backward()
                    bwd_times.append((time.perf_counter() - t0) * 1000)
                    conv.zero_grad()
                bwd_times.sort()
                t_bwd = bwd_times[len(bwd_times) // 2]

                mem_mb = x.element_size() * x.numel() * 3 / (1024 * 1024)
                print(f"{label:<22} {f'{H}x{W}':<10} {t_fwd:<12.3f} {t_bwd:<12.3f} {mem_mb:<10.1f}")
            except Exception as e:
                print(f"{label:<22} {f'{H}x{W}':<10} SKIP: {e}")


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    quick = '--quick' in sys.argv

    test_forward_shape()
    test_relative_error()
    test_backward()
    test_3d()
    test_2d_boundary()
    test_kernel_backends()
    test_pruned_dft_accuracy()
    benchmark(quick=quick)

    print("\n" + "=" * 60)
    print(f"All tests completed! ({'quick' if quick else 'full'} mode)")
