"""
Auto-tune SpectralConv2d parameters for optimal throughput.

Grid search over modes, batch size, and resolution.
Reports forward/backward latency and peak memory per configuration.
Usage: python tune.py
"""

import torch
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_conv2d import SpectralConv2d


def measure(model, x, warmup=5, repeats=20):
    """Measure forward + backward latency (ms)."""
    # Warmup
    for _ in range(warmup):
        y = model(x)
        loss = y.sum()
        loss.backward()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(repeats):
        y = model(x)
        loss = y.sum()
        loss.backward()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / repeats * 1000  # ms

    # Peak memory (CUDA only; CPU reports 0)
    mem_mb = 0
    if torch.cuda.is_available():
        mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()

    return elapsed, mem_mb


def main():
    print("=" * 64)
    print("SpectralConv2d Auto-Tune — Parameter Grid Search")
    print("=" * 64)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")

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

                        model = SpectralConv2d(cin, cout, modes, modes).to(device)
                        x = torch.randn(b, cin, hw, hw, device=device)

                        try:
                            latency, mem = measure(model, x)
                            results.append({
                                'H': hw, 'B': b, 'C_in': cin, 'C_out': cout,
                                'modes': modes, 'latency_ms': latency, 'mem_mb': mem,
                            })
                            mem_str = f"{mem:.1f} MB" if mem > 0 else "N/A"
                            print(f"  H={hw:3d} B={b:2d} C=({cin:2d}->{cout:2d}) "
                                  f"modes={modes:2d}  |  {latency:.2f} ms  |  mem: {mem_str}")
                        except Exception as e:
                            print(f"  H={hw:3d} B={b:2d} C=({cin:2d}->{cout:2d}) "
                                  f"modes={modes:2d}  |  FAIL: {e}")

    # Best configs
    if results:
        print("\n" + "=" * 64)
        print("Top 5 — Lowest Latency")
        print("=" * 64)
        best = sorted(results, key=lambda r: r['latency_ms'])[:5]
        for r in best:
            print(f"  H={r['H']} B={r['B']} C=({r['C_in']}->{r['C_out']}) "
                  f"modes={r['modes']}  |  {r['latency_ms']:.2f} ms")

        print("\nRecommended config (balanced):")
        mid = sorted(results, key=lambda r: abs(r['latency_ms'] -
                     sorted(results, key=lambda x: x['latency_ms'])[len(results)//2]['latency_ms']))[0]
        print(f"  H={mid['H']} B={mid['B']} C=({mid['C_in']}->{mid['C_out']}) "
              f"modes={mid['modes']}  |  {mid['latency_ms']:.2f} ms")


if __name__ == '__main__':
    main()
