"""
Auto-tune SpectralConv2d parameters for optimal throughput.

Grid search over modes, batch size, resolution, and kernel backend.
Supports BIREN (supa), CUDA, and CPU. Reports latency per config.
Usage: python tune.py
"""

import torch
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_conv2d import SpectralConv2d

# Detect available device and backends
def _detect_device():
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
        from biren.compat import get_device, has_supa
        dev = get_device()
    except ImportError:
        dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    return dev

DEVICE = _detect_device()


def _detect_kernels():
    kernels = ['python', 'matmul', 'pruned']  # matmul/pruned always available (pure PyTorch)
    try:
        import torch_br.supa as supa
        if supa.is_available():
            kernels.append('supa')
    except ImportError:
        pass
    try:
        from cpp.complex_matmul_wrapper import cpp_available
        if cpp_available():
            kernels.append('cpp')
    except ImportError:
        pass
    return kernels


def measure(model, x, warmup=5, repeats=20):
    """Measure forward + backward latency (ms), returns median."""
    for _ in range(warmup):
        y = model(x)
        y.backward(torch.ones_like(y))

    if DEVICE.type in ('cuda', 'supa'):
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        try:
            import torch_br.supa as supa
            supa.synchronize()
        except Exception:
            pass

    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        y = model(x)
        y.backward(torch.ones_like(y))
        if DEVICE.type in ('cuda', 'supa'):
            if DEVICE.type == 'cuda':
                torch.cuda.synchronize()
            try:
                import torch_br.supa as supa
                supa.synchronize()
            except Exception:
                pass
        timings.append((time.perf_counter() - t0) * 1000)

    timings.sort()
    median_ms = timings[len(timings) // 2]

    mem_mb = 0
    if DEVICE.type == 'cuda':
        mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()

    return median_ms, mem_mb


def main():
    print("=" * 64)
    print("SpectralConv2d Auto-Tune — Parameter Grid Search")
    print("=" * 64)
    print(f"Device:  {DEVICE}")
    print(f"PyTorch: {torch.__version__}")

    kernels = _detect_kernels()
    print(f"Kernels: {kernels}")

    # Search grid
    channels_in = [4, 8]
    channels_out = [8, 16]
    modes_list = [12, 16, 20]
    batch_list = [4, 8, 16]
    resolutions = [64, 128, 256]

    results = []

    for hw in resolutions:
        for b in batch_list:
            for cin in channels_in:
                for cout in channels_out:
                    for modes in modes_list:
                        if modes > hw // 2:
                            continue
                        for kernel_name in kernels:
                            try:
                                kwargs = {}
                                if kernel_name == 'pruned':
                                    kwargs = {'H': hw, 'W': hw}
                                model = SpectralConv2d(
                                    cin, cout, modes, modes,
                                    kernel=kernel_name, **kwargs,
                                ).to(DEVICE)
                                x = torch.randn(b, cin, hw, hw, device=DEVICE)

                                latency, mem = measure(model, x)
                                results.append({
                                    'H': hw, 'B': b, 'C_in': cin, 'C_out': cout,
                                    'modes': modes, 'kernel': kernel_name,
                                    'latency_ms': latency, 'mem_mb': mem,
                                })
                                mem_str = f"{mem:.1f} MB" if mem > 0 else "N/A"
                                print(f"  H={hw:3d} B={b:2d} C=({cin:2d}->{cout:2d}) "
                                      f"modes={modes:2d} kernel={kernel_name:<6s} | "
                                      f"{latency:.2f} ms | mem: {mem_str}")
                            except Exception as e:
                                print(f"  H={hw:3d} B={b:2d} C=({cin:2d}->{cout:2d}) "
                                      f"modes={modes:2d} kernel={kernel_name:<6s} | "
                                      f"SKIP: {e}")

    if results:
        print("\n" + "=" * 64)
        print("Top 5 — Lowest Latency")
        print("=" * 64)
        best = sorted(results, key=lambda r: r['latency_ms'])[:5]
        for r in best:
            print(f"  H={r['H']} B={r['B']} C=({r['C_in']}->{r['C_out']}) "
                  f"modes={r['modes']} kernel={r['kernel']:<6s} | "
                  f"{r['latency_ms']:.2f} ms")

        # Best per resolution
        print("\n" + "=" * 64)
        print("Best Config Per Resolution")
        print("=" * 64)
        for hw in resolutions:
            per_res = [r for r in results if r['H'] == hw]
            if per_res:
                r = min(per_res, key=lambda x: x['latency_ms'])
                print(f"  {hw}×{hw}: B={r['B']} C=({r['C_in']}->{r['C_out']}) "
                      f"modes={r['modes']} kernel={r['kernel']:<6s} | "
                      f"{r['latency_ms']:.2f} ms")

        # Kernel comparison (if multiple backends available)
        if len(kernels) > 1:
            print("\n" + "=" * 64)
            print("Kernel Backend Comparison (median latency, all configs)")
            print("=" * 64)
            for kn in kernels:
                k_results = [r for r in results if r['kernel'] == kn]
                if k_results:
                    median_lat = sorted(r['latency_ms'] for r in k_results)[len(k_results) // 2]
                    print(f"  kernel='{kn}': median {median_lat:.2f} ms "
                          f"({len(k_results)} configs)")


if __name__ == '__main__':
    main()
