"""
Visualization for PINN heat conduction results.

Generates 4 figures:
  1. temperature_field.png    — prediction vs exact vs error (contourf)
  2. temperature_profiles.png — T(x) curves at y = 0.25, 0.5, 0.75
  3. summary_card.png         — training loss + L2 error curves
  4. pde_residual.png         — nabla^2 T residual field + histogram
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train import analytical_solution


def plot_pde_residual(model, save_dir: str = '.', n_grid: int = 200):
    """Plot PDE residual field nabla^2 T_pred on evaluation grid."""
    import math as _math
    model.eval()
    device = next(model.parameters()).device

    x = torch.linspace(0, 1, n_grid, device=device)
    y = torch.linspace(0, 1, n_grid, device=device)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    x_flat = X.reshape(-1, 1).requires_grad_(True)
    y_flat = Y.reshape(-1, 1).requires_grad_(True)

    # Compute laplacian via autograd backend
    laplacian = model.compute_laplacian(x_flat, y_flat, backend='autograd')
    residual = laplacian.detach().reshape(n_grid, n_grid).cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: residual field
    vmax = max(abs(residual.min()), abs(residual.max()))
    im0 = axes[0].contourf(X.cpu().numpy(), Y.cpu().numpy(), residual,
                           levels=80, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    axes[0].set_title(r'PDE Residual $\nabla^2 T_{pred}$', fontsize=13)
    axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
    cbar = plt.colorbar(im0, ax=axes[0])
    cbar.set_label(r'$\nabla^2 T$')

    # Right: histogram of residuals
    axes[1].hist(residual.ravel(), bins=100, density=True, color='steelblue',
                 edgecolor='white', alpha=0.85)
    axes[1].axvline(x=0, color='k', linestyle='--', linewidth=1)
    axes[1].set_xlabel(r'$\nabla^2 T$ residual')
    axes[1].set_ylabel('Density')
    axes[1].set_title(f'Residual Distribution (std={residual.std():.2e})', fontsize=13)
    axes[1].grid(True, alpha=0.3)

    # Annotate boundary spikes
    bound_mask = ((X.cpu().numpy() < 0.05) | (X.cpu().numpy() > 0.95) |
                   (Y.cpu().numpy() < 0.05) | (Y.cpu().numpy() > 0.95))
    interior = residual[~bound_mask]
    axes[1].text(0.95, 0.92,
                 f'interior std={interior.std():.2e}\nboundary std={residual[bound_mask].std():.2e}',
                 transform=axes[1].transAxes, ha='right', va='top',
                 fontsize=9, family='monospace',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.savefig(f'{save_dir}/pde_residual.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_dir}/pde_residual.png")


def plot_results(model, history, save_dir: str = '.'):
    """Generate all visualization plots."""
    model.eval()
    device = next(model.parameters()).device

    # ---- 1. Temperature field comparison ----
    n_grid = 200
    x = torch.linspace(0, 1, n_grid, device=device)
    y = torch.linspace(0, 1, n_grid, device=device)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    x_flat = X.reshape(-1)
    y_flat = Y.reshape(-1)

    with torch.no_grad():
        T_pred = model(x_flat, y_flat).reshape(n_grid, n_grid).cpu().numpy()
    T_exact = analytical_solution(x_flat, y_flat).reshape(n_grid, n_grid).cpu().numpy()
    T_error = np.abs(T_pred - T_exact)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Predicted
    im0 = axes[0].contourf(X.numpy(), Y.numpy(), T_pred, levels=50, cmap='hot')
    axes[0].set_title('PINN Prediction T(x,y)')
    axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
    plt.colorbar(im0, ax=axes[0], label='T')

    # Exact
    im1 = axes[1].contourf(X.numpy(), Y.numpy(), T_exact, levels=50, cmap='hot')
    axes[1].set_title('Analytical Solution T(x,y)')
    axes[1].set_xlabel('x'); axes[1].set_ylabel('y')
    plt.colorbar(im1, ax=axes[1], label='T')

    # Error
    im2 = axes[2].contourf(X.numpy(), Y.numpy(), T_error, levels=50, cmap='Reds')
    axes[2].set_title('Absolute Error |T_pred - T_exact|')
    axes[2].set_xlabel('x'); axes[2].set_ylabel('y')
    plt.colorbar(im2, ax=axes[2])

    plt.tight_layout()
    plt.savefig(f'{save_dir}/temperature_field.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_dir}/temperature_field.png")

    # ---- 2. Temperature profiles ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    y_slices = [0.25, 0.5, 0.75]

    for idx, y_val in enumerate(y_slices):
        x_line = torch.linspace(0, 1, 200, device=device)
        y_line = y_val * torch.ones_like(x_line)
        with torch.no_grad():
            T_line_pred = model(x_line, y_line).squeeze().cpu().numpy()
        T_line_exact = analytical_solution(x_line, y_line).squeeze().cpu().numpy()

        axes[idx].plot(x_line.cpu().numpy(), T_line_pred, 'r-', label='PINN', linewidth=2)
        axes[idx].plot(x_line.cpu().numpy(), T_line_exact, 'b--', label='Exact', linewidth=2)
        axes[idx].set_title(f'Temperature at y = {y_val}')
        axes[idx].set_xlabel('x'); axes[idx].set_ylabel('T')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/temperature_profiles.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_dir}/temperature_profiles.png")

    # ---- 3. Training curves ----
    if history and history['epoch']:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].semilogy(history['epoch'], history['loss'], 'k-', label='Total Loss')
        axes[0].semilogy(history['epoch'], history['pde_loss'], 'r--', label='PDE Loss')
        axes[0].semilogy(history['epoch'], history['bc_loss'], 'b--', label='BC Loss')
        axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
        axes[0].set_title('Training Loss')
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        axes[1].semilogy(history['epoch'], history['l2_error'], 'g-', linewidth=2)
        axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Relative L2 Error')
        axes[1].set_title('Relative L2 Error')
        axes[1].grid(True, alpha=0.3)
        axes[1].axhline(y=0.01, color='r', linestyle='--', label='1% threshold')
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(f'{save_dir}/summary_card.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_dir}/summary_card.png")

    # ---- 4. PDE residual field ----
    plot_pde_residual(model, save_dir)
