"""
SOL-Score style benchmark for SpectralConv2d — follows NVIDIA SOL-ExecBench protocol.

Methodology:
  - Warmup: 10 iterations
  - Timed: 50 iterations × 3 trials, report median
  - L2 cache isolation (zero-fill buffer between iterations on CUDA)
  - Input cloning each iteration (prevents compiler reuse)
  - Reports: latency, TFLOPS, bandwidth, arithmetic intensity, roofline efficiency

Supports: CPU, CUDA, BIREN (torch_br)
"""

import torch
import time
import math
import sys
import os

# Biren106M hardware specs
HW_SPECS = {
    'biren106m': {
        'fp32_tflops': 85.0,       # TF32+ ≈ FP32 compute
        'bf16_tflops': 170.0,
        'mem_bandwidth_gbs': 819.0,  # GB/s HBM2E
        'mem_capacity_gb': 32.0,
    },
    'a100': {
        'fp32_tflops': 19.5,
        'bf16_tflops': 312.0,
        'mem_bandwidth_gbs': 2039.0,
        'mem_capacity_gb': 80.0,
    },
    'h100': {
        'fp32_tflops': 67.0,
        'bf16_tflops': 989.0,
        'mem_bandwidth_gbs': 3350.0,
        'mem_capacity_gb': 80.0,
    },
}


def detect_hardware():
    """Detect hardware and return spec dict."""
    try:
        import torch_br.supa as supa
        if supa.is_available():
            name = supa.get_device_name(0)
            if '106' in name or 'Biren' in name:
                return 'biren106m', HW_SPECS['biren106m']
    except ImportError:
        pass

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        if 'A100' in name:
            return 'a100', HW_SPECS['a100']
        elif 'H100' in name:
            return 'h100', HW_SPECS['h100']
        else:
            return 'cuda', HW_SPECS['a100']

    return 'cpu', {'fp32_tflops': 0.5, 'mem_bandwidth_gbs': 50.0, 'mem_capacity_gb': 64.0}


def get_device():
    """Auto-detect best available device."""
    try:
        import torch_br.supa as supa
        if supa.is_available():
            return torch.device('supa:0')
    except ImportError:
        pass
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    return torch.device('cpu')


def flush_l2(device, size_mb=256):
    """Zero-fill a buffer to flush L2 cache (CUDA/Supa only)."""
    if device.type == 'cuda':
        buf = torch.zeros(size_mb * 1024 * 1024 // 4, dtype=torch.float32, device=device)
        buf.zero_()
        del buf
    elif device.type == 'supa':
        try:
            buf = torch.zeros(size_mb * 1024 * 1024 // 4, dtype=torch.float32, device=device)
            buf.zero_()
            del buf
        except Exception:
            pass


def compute_flops_spectral(B, C_in, C_out, modes1, modes2, H, W):
    """
    FLOP count for full SpectralConv2d pipeline.

    Complex matmul kernel:
      out[b,o,m,n] = sum_i x[b,i,m,n] * w[i,o,m,n]
      1 complex mul = 4 real mul + 2 real add = 6 FLOP
      1 complex add = 2 real add = 2 FLOP
      Per output: C_in * 6 + (C_in - 1) * 2 ≈ 8*C_in FLOP
      Total kernel: B * C_out * modes1 * modes2 * 8 * C_in

    RFFT2:  5 * N1 * N2 * log2(N1 * N2) per channel
    IRFFT2: same as RFFT2 (approximately)
    """
    spatial = H * W
    # FFT FLOPs (per batch, per channel): 5 * N * log2(N)
    fft_per_channel = 5 * spatial * math.log2(spatial)
    fft_flops = B * C_in * fft_per_channel + B * C_out * fft_per_channel  # rfft + irfft

    # Complex matmul kernel FLOPs
    kernel_flops = B * C_out * modes1 * modes2 * 8 * C_in

    return kernel_flops, fft_flops, kernel_flops + fft_flops


def compute_bytes_spectral(B, C_in, C_out, modes1, modes2, dtype_bytes=4):
    """
    Memory bytes read/written for SpectralConv2d complex matmul kernel.

    Reads: x (B*C_in*M1*M2 * 2 real), w (C_in*C_out*M1*M2 * 2 real)
    Writes: out (B*C_out*M1*M2 * 2 real)
    """
    elems_x = B * C_in * modes1 * modes2 * 2   # ×2 for real+imag
    elems_w = C_in * C_out * modes1 * modes2 * 2
    elems_out = B * C_out * modes1 * modes2 * 2
    return (elems_x + elems_w + elems_out) * dtype_bytes


def compute_sol_score(measured_time_s, theoretical_time_s):
    """
    Pseudo SOL-Score: S = (t_baseline - t_sol) / ((t_measured - t_sol) + (t_baseline - t_sol))

    Since we don't have NVIDIA's SOLAR roofline values, we use the theoretical
    minimum time from peak FLOPS/bandwidth as t_sol, and a naive PyTorch einsum
    as t_baseline.
    """
    if measured_time_s <= 0 or theoretical_time_s <= 0:
        return 0.0
    # Simplified: score = t_sol / t_measured (fraction of theoretical peak)
    return theoretical_time_s / measured_time_s


def format_time(ms):
    if ms < 1:
        return f"{ms*1000:.1f} µs"
    elif ms < 1000:
        return f"{ms:.2f} ms"
    return f"{ms/1000:.3f} s"


def benchmark_kernel(kernel_fn, setup_fn, n_warmup=10, n_timed=50, n_trials=3,
                     device=None):
    """
    SOL-ExecBench protocol benchmark.

    Args:
        kernel_fn: callable that runs the kernel and returns nothing
        setup_fn: callable that returns fresh inputs each call
        n_warmup: warmup iterations
        n_timed: timed iterations per trial
        n_trials: number of trials (report median)
        device: torch device

    Returns:
        dict with latency_ms, latency_std_ms, etc.
    """
    if device is None:
        device = get_device()

    # Warmup
    for _ in range(n_warmup):
        args = setup_fn()
        kernel_fn(*args)

    if device.type in ('cuda', 'supa'):
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

    trial_medians = []
    for trial in range(n_trials):
        times = []
        for i in range(n_timed):
            args = setup_fn()
            flush_l2(device)

            if device.type in ('cuda', 'supa'):
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass

            t0 = time.perf_counter()
            kernel_fn(*args)

            if device.type in ('cuda', 'supa'):
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass

            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms

        # Median of this trial
        times_sorted = sorted(times)
        trial_medians.append(times_sorted[len(times_sorted) // 2])

    median_ms = sorted(trial_medians)[len(trial_medians) // 2]

    return {
        'latency_ms': median_ms,
        'latency_std_ms': float(torch.tensor(trial_medians).std()),
        'all_trials_ms': trial_medians,
    }


def run_spectral_benchmarks():
    """Run SOL-style benchmark suite for SpectralConv2d."""
    print("=" * 70)
    print("SpectralConv2d — SOL-Score Benchmark")
    print("=" * 70)

    # Detect hardware
    hw_name, hw_spec = detect_hardware()
    device = get_device()
    print(f"\nHardware: {hw_name}")
    print(f"Device:   {device}")
    print(f"FP32 Peak: {hw_spec['fp32_tflops']} TFLOPS")
    print(f"BW Peak:   {hw_spec['mem_bandwidth_gbs']} GB/s")

    # Import SpectralConv2d (add parent to path)
    _parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _parent not in sys.path:
        sys.path.insert(0, _parent)
    from spectral_conv2d import SpectralConv2d

    # Benchmark configurations
    configs = [
        # (B, C_in, C_out, H, W, modes1, modes2)
        (4, 16, 16, 64, 64, 16, 16),
        (4, 16, 16, 128, 128, 16, 16),
        (4, 16, 16, 256, 256, 16, 16),
        # Official config
        (4, 32, 64, 64, 64, 16, 16),
        (4, 32, 64, 128, 128, 16, 16),
        (4, 32, 64, 256, 256, 16, 16),
    ]

    results = []
    for B, C_in, C_out, H, W, m1, m2 in configs:
        label = f"B={B} C=({C_in}→{C_out}) {H}×{W}"
        print(f"\n{'─'*60}")
        print(f"Config: {label}")

        try:
            model = SpectralConv2d(C_in, C_out, m1, m2, kernel='python')
            if device.type != 'cpu':
                model = model.to(device)

            def setup():
                x = torch.randn(B, C_in, H, W, dtype=torch.float32, device=device)
                return (x,)

            def kernel_fn(x):
                y = model(x)
                return y

            # Forward benchmark
            result_fwd = benchmark_kernel(kernel_fn, setup, device=device)
            fwd_ms = result_fwd['latency_ms']

            # Backward benchmark
            def setup_bwd():
                x = torch.randn(B, C_in, H, W, dtype=torch.float32,
                               device=device, requires_grad=True)
                return (x,)

            def kernel_bwd(x):
                y = model(x)
                y.sum().backward()

            result_bwd = benchmark_kernel(kernel_bwd, setup_bwd, device=device)
            bwd_ms = result_bwd['latency_ms']

            # FLOP analysis
            kernel_flops, fft_flops, total_flops = compute_flops_spectral(B, C_in, C_out, m1, m2, H, W)
            kernel_bytes = compute_bytes_spectral(B, C_in, C_out, m1, m2)

            # Achieved TFLOPS (kernel-only)
            achieved_tflops_fwd = (kernel_flops / (fwd_ms / 1000)) / 1e12
            achieved_tflops_bwd = (kernel_flops * 2 / (bwd_ms / 1000)) / 1e12

            # Roofline: theoretical bottleneck
            t_compute = total_flops / (hw_spec['fp32_tflops'] * 1e12)
            t_bandwidth = kernel_bytes / (hw_spec['mem_bandwidth_gbs'] * 1e9)
            t_theoretical = max(t_compute, t_bandwidth)

            # Pseudo SOL-Score (kernel-only): fraction of roofline achieved
            t_roofline = kernel_flops / (hw_spec['fp32_tflops'] * 1e12)
            sol_fwd = t_roofline / (fwd_ms / 1000) if fwd_ms > 0 else 0

            print(f"  Kernel FLOPs: {kernel_flops/1e6:.1f} M  (FFT: {fft_flops/1e6:.1f} M)")
            print(f"  Forward:    {fwd_ms:.3f} ms  ({achieved_tflops_fwd:.3f} TFLOPS kernel)")
            print(f"  Backward:   {bwd_ms:.3f} ms  ({achieved_tflops_bwd:.3f} TFLOPS kernel)")
            print(f"  Theoretical min: {t_theoretical*1000:.3f} ms  (compute: {t_compute*1000:.3f} | bw: {t_bandwidth*1000:.3f})")
            print(f"  Efficiency:  {achieved_tflops_fwd/hw_spec['fp32_tflops']*100:.1f}% of peak FP32")
            print(f"  SOL-Score:   {sol_fwd:.4f}  ({sol_fwd*100:.1f}% of roofline)")

            results.append({
                'config': label,
                'fwd_ms': fwd_ms,
                'bwd_ms': bwd_ms,
                'fwd_tflops': achieved_tflops_fwd,
                'bwd_tflops': achieved_tflops_bwd,
                'sol_score': sol_fwd,
                'kernel_mflops': kernel_flops / 1e6,
            })

        except Exception as e:
            print(f"  SKIP: {e}")

    # Summary table
    print(f"\n{'='*70}")
    print("Summary — SOL-Score Results")
    print(f"{'='*70}")
    print(f"{'Config':<30} {'Fwd ms':>8} {'Bwd ms':>8} {'TFLOPS':>8} {'Effic %':>8} {'SOL':>6}")
    print("-" * 70)
    for r in results:
        eff = r['fwd_tflops'] / hw_spec['fp32_tflops'] * 100
        print(f"{r['config']:<30} {r['fwd_ms']:8.3f} {r['bwd_ms']:8.3f} "
              f"{r['fwd_tflops']:8.4f} {eff:8.2f} {r['sol_score']:6.4f}")

    print(f"\nHardware: {hw_name} (FP32 peak: {hw_spec['fp32_tflops']} TFLOPS)")
    print("SOL-Score interpretation:")
    print("  <0.5: below roofline | 0.5: baseline | >0.5: optimized | →1.0: at roofline")
    print("\nNote: Full SOL-Score requires NVIDIA SOLAR roofline tool (NVIDIA GPUs only).")
    print("This benchmark adapts the SOL-ExecBench protocol and methodology for BIREN GPU.")

    return results


if __name__ == '__main__':
    run_spectral_benchmarks()
