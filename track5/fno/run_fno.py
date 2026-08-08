"""
FNO end-to-end: Navier-Stokes inference + throughput benchmark.

Usage:
    python run_fno.py                     # full benchmark (64/128/256)
    python run_fno.py --quick             # single-resolution smoke test
    python run_fno.py --kernel pruned     # compare backends
    python run_fno.py --train             # train on synthetic NS data
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import time
import math
import argparse

from fno.fno_model import FNO2d


# ============================================================
# Synthetic Navier-Stokes data generator
# ============================================================

def generate_synthetic_ns(B: int, H: int, W: int, T_in: int = 10,
                          T_out: int = 1, device='cpu'):
    """
    Generate synthetic 2D turbulence-like fields.
    Uses sum of random Fourier modes to approximate 2D turbulence spectrum.
    """
    x = torch.linspace(0, 2 * math.pi, H, device=device)
    y = torch.linspace(0, 2 * math.pi, W, device=device)
    Y, X = torch.meshgrid(y, x, indexing='ij')

    field = torch.zeros(B, T_in, H, W, device=device)
    for b in range(B):
        for t in range(T_in):
            for k in range(1, 6):
                kx = torch.randint(1, 6, (1,)).item()
                ky = torch.randint(1, 6, (1,)).item()
                amp = torch.randn(1, device=device).item() / k
                phase = torch.rand(1, device=device).item() * 2 * math.pi
                field[b, t] += amp * torch.sin(kx * X + ky * Y + phase)

    field = field / field.std(dim=(-1, -2), keepdim=True)
    target = torch.roll(field[:, -1:], shifts=1, dims=-1) + \
             0.1 * torch.randn_like(field[:, -1:])
    return field, target


# ============================================================
# FNO training
# ============================================================

def train_fno(model, device='cpu', epochs=50, lr=1e-3, resolution=64):
    """Train FNO on synthetic NS data for one epoch-equivalent."""
    model.train()
    model = model.to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs)

    print(f"\n{'='*60}")
    print(f"FNO Training — synthetic NS, {resolution}x{resolution}, {epochs} epochs")
    print(f"{'='*60}")

    for epoch in range(epochs):
        x, y = generate_synthetic_ns(8, resolution, resolution, device=device)
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = torch.nn.functional.mse_loss(pred, y)
        optim.zero_grad()
        loss.backward()
        optim.step()
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}  loss={loss.item():.4e}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

    return model


# ============================================================
# Throughput benchmark
# ============================================================

def benchmark_throughput(model, resolution: int, batch: int = 4,
                         n_warmup: int = 10, n_timed: int = 50,
                         device='cpu'):
    """
    Measure FNO inference throughput in grid_points/s.

    Follows SOL-ExecBench protocol: warmup + median of 3 trials.
    """
    if isinstance(device, str):
        device = torch.device(device)
    model.eval()
    model = model.to(device)
    x = torch.randn(batch, 10, resolution, resolution, device=device)

    # Warmup
    for _ in range(n_warmup):
        with torch.no_grad():
            _ = model(x)

    if device.type in ('cuda', 'supa'):
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

    # Timed trials
    trial_medians = []
    for _ in range(3):
        times = []
        for _ in range(n_timed):
            if device.type in ('cuda', 'supa'):
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass

            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(x)
            if device.type in ('cuda', 'supa'):
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

        times.sort()
        trial_medians.append(times[len(times) // 2])

    median_ms = sorted(trial_medians)[len(trial_medians) // 2]
    grid_points = batch * resolution * resolution
    throughput = grid_points / (median_ms / 1000)

    return {
        'latency_ms': median_ms,
        'grid_points': grid_points,
        'throughput': throughput,
        'throughput_str': f"{throughput:,.0f} grid_points/s",
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='FNO End-to-End Benchmark')
    parser.add_argument('--quick', action='store_true',
                        help='Single-resolution smoke test')
    parser.add_argument('--train', action='store_true',
                        help='Run training loop')
    parser.add_argument('--kernel', type=str, default='matmul',
                        choices=['python', 'matmul', 'pruned'],
                        help='SpectralConv2d kernel backend')
    parser.add_argument('--device', type=str, default=None,
                        help='Device override (cpu/cuda/supa:0)')
    args = parser.parse_args()

    # Device detection
    if args.device:
        device = torch.device(args.device)
    else:
        try:
            import torch_br.supa as supa
            if supa.is_available():
                device = torch.device('supa:0')
            else:
                raise ImportError()
        except ImportError:
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print("FNO — Fourier Neural Operator (Li et al., 2021)")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Kernel: {args.kernel}")

    # Model config (H,W needed only for pruned kernel)
    fno_kwargs = dict(in_channels=10, out_channels=1, hidden=32,
                      modes1=12, modes2=12, n_layers=4, kernel=args.kernel)
    if args.kernel == 'pruned':
        fno_kwargs.update(H=64, W=64)

    model = FNO2d(**fno_kwargs)
    params = model.count_params()
    print(f"Model: 4-layer FNO2d")
    print(f"Params: {params['trainable']:,} trainable / {params['total']:,} total")

    # Sanity check
    with torch.no_grad():
        x_test = torch.randn(2, 10, 64, 64, device=device)
        y_test = model(x_test)
        print(f"Sanity: input {list(x_test.shape)} -> output {list(y_test.shape)} OK")

    # Training
    if args.train:
        train_fno(model, device=device, epochs=50,
                  resolution=128 if not args.quick else 64)

    # Throughput benchmark
    resolutions = [64] if args.quick else [64, 128, 256]
    batches = [1, 4]
    print(f"\n{'='*60}")
    print("FNO Inference Throughput Benchmark")
    print(f"{'='*60}")
    print(f"{'Resolution':<12} {'Batch':<8} {'Latency':<12} {'Throughput':<24}")
    print("-" * 60)

    results = []
    for res in resolutions:
        for B in batches:
            r = benchmark_throughput(model, res, batch=B, device=device)
            results.append({**r, 'resolution': res, 'batch': B})
            print(f"{f'{res}x{res}':<12} {B:<8} "
                  f"{r['latency_ms']:.2f} ms   {r['throughput_str']:<24}")

    # Best result
    best = max(results, key=lambda r: r['throughput'])
    print(f"\nPeak throughput: {best['throughput_str']} "
          f"(resolution={best['resolution']}, batch={best['batch']})")

    # Comparison to thomasWts baseline
    print("\n--- Comparison ---")
    print("thomasWts (FNO-4, 200 traj, NS): 2,256,766 grid_points/s")
    if best['throughput'] > 0:
        ratio = best['throughput'] / 2256766 * 100
        print(f"This FNO:                         {best['throughput_str']} "
              f"({ratio:.1f}% of thomasWts)")

    print("\nFNO end-to-end pipeline complete.")
    return results


if __name__ == '__main__':
    main()
