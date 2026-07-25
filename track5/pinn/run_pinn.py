"""
Train PINN for 2D steady-state heat conduction and generate results.

Usage: python run_pinn.py
"""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import PINN
from train import train_pinn, relative_l2_error
from visualize import plot_results


def main():
    print("=" * 60)
    print("PINN: 2D Steady-State Heat Conduction (Laplace Equation)")
    print("=" * 60)

    # Two-phase training
    # Phase 1: Adam with moderate LR
    print("\n--- Phase 1: Adam (lr=2e-3, 3000 epochs) ---")
    t0 = time.time()
    model, history1 = train_pinn(
        hidden_layers=6,
        neurons=128,
        activation='tanh',
        n_interior=8000,
        n_boundary=100,
        epochs=3000,
        lr=2e-3,
        w_pde=1.0,
        w_bc=10.0,
        lr_schedule=True,
        log_every=500,
    )
    print(f"  Phase 1 time: {time.time() - t0:.1f}s")

    # Phase 2: Fine-tune with lower LR
    print("\n--- Phase 2: Fine-tune (lr=5e-4, 2000 epochs) ---")
    t0 = time.time()
    model, history2 = train_pinn(
        model=model,
        hidden_layers=6,
        neurons=128,
        activation='tanh',
        n_interior=12000,
        n_boundary=100,
        epochs=2000,
        lr=5e-4,
        w_pde=1.0,
        w_bc=20.0,
        lr_schedule=True,
        log_every=500,
    )
    print(f"  Phase 2 time: {time.time() - t0:.1f}s")

    # Merge histories
    history = {
        'epoch': history1['epoch'] + [e + 3000 for e in history2['epoch']],
        'loss': history1['loss'] + history2['loss'],
        'pde_loss': history1['pde_loss'] + history2['pde_loss'],
        'bc_loss': history1['bc_loss'] + history2['bc_loss'],
        'l2_error': history1['l2_error'] + history2['l2_error'],
    }

    # Final evaluation
    final_l2 = relative_l2_error(model)
    print(f"\nFinal Relative L2 Error: {final_l2:.6f}")
    target = 0.01
    if final_l2 <= target:
        print(f"[PASS] Error <= {target*100:.0f}% requirement met!")
    else:
        print(f"[WARN] Error > {target*100:.0f}%, may need more training")

    # Generate plots
    save_dir = os.path.dirname(os.path.abspath(__file__))
    print("\nGenerating visualizations...")
    plot_results(model, history, save_dir)

    # Save model
    import torch
    model_path = os.path.join(save_dir, 'pinn_model.pt')
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved: {model_path}")

    return model, history, final_l2


if __name__ == '__main__':
    main()
