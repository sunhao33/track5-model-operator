"""
Train PINN for 2D steady-state heat conduction and generate results.

Two-phase training: Adam (sin) + L-BFGS fine-tune.
Usage: python run_pinn.py
"""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

# Reproducibility: fixed seed for deterministic training
torch.manual_seed(42)

from model import PINN
from train import train_pinn, finetune_lbfgs, relative_l2_error
from visualize import plot_results


def main():
    print("=" * 60)
    print("PINN: 2D Steady-State Heat Conduction (Laplace Equation)")
    print("=" * 60)

    t_start = time.time()

    # Phase 1: Adam with sin activation
    print("\n--- Phase 1: Adam (sin, lr=1e-3, 3000 epochs) ---")
    t0 = time.time()
    model, h1 = train_pinn(
        hidden_layers=5,
        neurons=128,
        activation='sin',
        n_interior=5000,
        n_boundary=100,
        epochs=3000,
        lr=1e-3,
        w_pde=1.0,
        w_bc=10.0,
        lr_schedule=True,
        log_every=300,
    )
    t1 = time.time() - t0
    adam_l2 = h1['l2_error'][-1]
    print(f"  Phase 1 done in {t1:.0f}s,  L2 = {adam_l2:.4e}")

    # Phase 2: L-BFGS fine-tune
    print("\n--- Phase 2: L-BFGS (max 150 iter) ---")
    t0 = time.time()
    try:
        model, h2 = finetune_lbfgs(
            model,
            n_interior=10000,
            n_boundary=100,
            w_pde=1.0,
            w_bc=10.0,
            max_iter=150,
            log_every=25,
        )
        t2 = time.time() - t0
        lbfgs_l2 = h2['l2_error'][-1]
        print(f"  Phase 2 done in {t2:.0f}s,  L2 = {lbfgs_l2:.4e}")

        history = {
            'epoch': h1['epoch'] + [e + 3000 for e in h2['epoch']],
            'loss': h1['loss'] + h2['loss'],
            'pde_loss': h1['pde_loss'] + h2['pde_loss'],
            'bc_loss': h1['bc_loss'] + h2['bc_loss'],
            'l2_error': h1['l2_error'] + h2['l2_error'],
        }
    except Exception as e:
        print(f"  L-BFGS failed: {e}, using Adam-only results.")
        history = h1

    total_time = time.time() - t_start
    final_l2 = relative_l2_error(model)
    print(f"\nTotal time: {total_time:.0f}s")
    print(f"Final Relative L2 Error: {final_l2:.6f}")
    if final_l2 <= 0.01:
        print(f"[PASS] Error = {final_l2*100:.3f}% <= 1% requirement met!")
    else:
        print(f"[WARN] Error = {final_l2*100:.3f}% > 1%")

    # Generate plots
    save_dir = os.path.dirname(os.path.abspath(__file__))
    print("\nGenerating visualizations...")
    plot_results(model, history, save_dir)

    # Save model
    model_path = os.path.join(save_dir, 'pinn_model.pt')
    torch.save(model.state_dict(), model_path)
    print(f"Model saved: {model_path}")

    return model, history, final_l2


if __name__ == '__main__':
    main()
