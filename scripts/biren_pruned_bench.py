"""Pruned DFT kernel benchmark on BIREN — official config C=32->64."""
import torch
import time
from spectral_conv2d import SpectralConv2d

sizes = [(64, 64), (128, 128), (256, 256)]

print("=" * 60)
print("Pruned DFT Benchmark — Official Config (C=32->64, modes=16, B=4)")
print("=" * 60)
print(f"{'Size':<12} {'Forward (ms)':<16} {'Backward (ms)':<16}")
print("-" * 44)

for H, W in sizes:
    conv = SpectralConv2d(32, 64, 16, 16, kernel='pruned', H=H, W=W)
    x = torch.randn(4, 32, H, W)

    # Warmup
    for _ in range(5):
        y = conv(x)
        y.backward(torch.ones_like(y))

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
        y.backward(torch.ones_like(y))
        bwd_times.append((time.perf_counter() - t0) * 1000)
    bwd_times.sort()
    t_bwd = bwd_times[len(bwd_times) // 2]

    print(f"{f'{H}x{W}':<12} {t_fwd:<16.3f} {t_bwd:<16.3f}")

print()
print("For comparison — FFT path (official 32->64, from BIREN test_spectral.py Test 7 today):")
print("  64x64:   fwd=1.197ms   bwd=1.510ms")
print("  128x128: fwd=2.360ms   bwd=1.800ms")
print("  256x256: fwd=191.776ms bwd=102.096ms (FFT CPU fallback bottleneck)")
