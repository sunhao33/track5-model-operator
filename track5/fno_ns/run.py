"""
FNO-NS end-to-end: Navier-Stokes vorticity prediction on BIREN GPU.

Demonstrates the full pipeline:
  1. Spectral-method synthetic NS data generation
  2. FNO2d model (SpectralConv2d + pointwise conv skip + GELU)
  3. Training loop with relative L2 loss
  4. Inference + error reporting

Usage:
  python run.py                 # CPU quick test (small data)
  python run.py --full          # CPU full training
  python run.py --biren         # BIREN GPU (requires SUPA)
"""

import torch
import sys
import os
import time

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from model import FNO2d
from data import generate_ns_synthetic, NSDataLoader
from train import train, evaluate, relative_l2


def detect_device():
    """Auto-detect BIREN/CUDA/CPU."""
    try:
        import torch_br.supa as supa
        if supa.is_available():
            return 'supa:0'
    except ImportError:
        pass
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def main():
    quick = '--quick' in sys.argv
    full = '--full' in sys.argv
    biren = '--biren' in sys.argv

    device = detect_device() if biren else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    if biren and 'supa' not in device:
        print("BIREN not available, falling back to CPU")
        device = 'cpu'

    # Config
    n_train = 500 if full else 64
    n_val = 50 if full else 16
    resolution = 64
    modes = 12
    hidden = 32
    batch_size = 16
    epochs = 100 if full else 10

    print("=" * 60)
    print("FNO-NS — Navier-Stokes Vorticity Prediction")
    print("=" * 60)
    print(f"Device:     {device}")
    print(f"Resolution: {resolution}×{resolution}")
    print(f"Samples:    {n_train} train / {n_val} val")
    print(f"Model:      FNO2d (hidden={hidden}, modes={modes}, layers=4)")
    print(f"Training:   {epochs} epochs, batch={batch_size}")
    print()

    # 1. Generate synthetic NS data
    print("--- Generating NS data (spectral solver) ---")
    t0 = time.perf_counter()
    x_raw, y_raw = generate_ns_synthetic(
        n_samples=n_train + n_val, resolution=resolution,
        nu=1e-4, delta_t=0.05, n_substeps=10, device='cpu'
    )
    print(f"  Generated {len(x_raw)} samples in {time.perf_counter() - t0:.1f}s")
    print(f"  x range: [{x_raw.min().item():.4f}, {x_raw.max().item():.4f}]")
    print(f"  y range: [{y_raw.min().item():.4f}, {y_raw.max().item():.4f}]")

    # Split train/val
    train_x, val_x = x_raw[:n_train], x_raw[n_train:]
    train_y, val_y = y_raw[:n_train], y_raw[n_train:]

    # 2. Build model
    model = FNO2d(in_channels=1, out_channels=1, hidden=hidden,
                  modes1=modes, modes2=modes, n_layers=4, grid=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Model params: {n_params:,}")

    # 3. Quick forward pass check
    print("\n--- Forward pass check ---")
    x_test = train_x[:4].to(device)
    model = model.to(device)
    with torch.no_grad():
        y_pred = model(x_test)
    print(f"  Input:  {list(x_test.shape)}")
    print(f"  Output: {list(y_pred.shape)}")
    print(f"  L2 vs noise: {relative_l2(y_pred, torch.randn_like(y_pred)).item():.3f}")
    print("  [OK] Forward pass works")

    # 4. Training
    print(f"\n--- Training ({epochs} epochs) ---")
    model, history = train(
        model, train_x, train_y, val_x, val_y,
        epochs=epochs, batch_size=batch_size, lr=1e-3, device=device,
        log_interval=max(1, epochs // 5)
    )

    # 5. Final evaluation
    print("\n--- Final Evaluation ---")
    model.load_state_dict(torch.load('fno_ns_best.pt', weights_only=True))
    model = model.to(device)
    val_l2 = evaluate(model, val_x, val_y, device, batch_size)

    # Inference throughput
    model.eval()
    x_bench = val_x[:4].to(device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(x_bench)
        t0 = time.perf_counter()
        for _ in range(20):
            _ = model(x_bench)
        t_infer = (time.perf_counter() - t0) / 20 * 1000

    print(f"  Validation L2:        {val_l2:.4e}")
    print(f"  Inference (bs=4):     {t_infer:.2f} ms/sample")
    print(f"  Inference throughput: {4000 / t_infer:.1f} samples/s")

    # 6. BIREN compatibility
    if biren or 'supa' in device:
        from spectral_conv2d.spectral_conv2d import has_supa
        print(f"\n  BIREN SUPA:          {'active' if has_supa() else 'fallback'}")

    print("\n" + "=" * 60)
    print("FNO-NS pipeline complete.")
    print(f"Model saved: fno_ns_best.pt")


if __name__ == '__main__':
    main()
