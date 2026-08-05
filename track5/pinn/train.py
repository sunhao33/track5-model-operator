"""
PINN training for 2D steady-state heat conduction.

Laplace:  nabla^2 T = 0          (source_fn=None)
Poisson:  nabla^2 T = f(x,y)     (source_fn=callable)

Default BC: T(x,0)=sin(πx), T(x,1)=0, T(0,y)=0, T(1,y)=0
Analytical solution: T(x,y) = sin(πx)·sinh(π(1-y))/sinh(π)
"""

import torch
import math
from model import PINN


def analytical_solution(x, y):
    """Exact solution for the Laplace equation with given BCs."""
    return (torch.sin(math.pi * x) *
            torch.sinh(math.pi * (1.0 - y)) / math.sinh(math.pi))


def sample_boundary(n_pts_per_edge: int = 100):
    """Sample points on the 4 edges of [0, 1] x [0, 1]."""
    t = torch.linspace(0, 1, n_pts_per_edge + 1)[:-1]  # exclude duplicate corners

    # Bottom edge: y=0, x in [0,1]
    x_bottom = t
    y_bottom = torch.zeros_like(t)
    T_bottom = analytical_solution(x_bottom, y_bottom)

    # Top edge: y=1, x in [0,1]
    x_top = t
    y_top = torch.ones_like(t)
    T_top = analytical_solution(x_top, y_top)

    # Left edge: x=0, y in [0,1]
    y_left = t
    x_left = torch.zeros_like(t)
    T_left = analytical_solution(x_left, y_left)

    # Right edge: x=1, y in [0,1]
    y_right = t
    x_right = torch.ones_like(t)
    T_right = analytical_solution(x_right, y_right)

    x = torch.cat([x_bottom, x_top, x_left, x_right])
    y = torch.cat([y_bottom, y_top, y_left, y_right])
    T = torch.cat([T_bottom, T_top, T_left, T_right])

    return x.unsqueeze(-1), y.unsqueeze(-1), T.unsqueeze(-1)


def sample_interior(n_pts: int = 10000):
    """Sample interior collocation points using uniform random sampling."""
    x = torch.rand(n_pts)
    y = torch.rand(n_pts)
    return x.unsqueeze(-1), y.unsqueeze(-1)


def relative_l2_error(model, n_test: int = 20000):
    """Compute relative L2 error on a uniform grid."""
    device = next(model.parameters()).device
    n_side = int(math.sqrt(n_test))
    x = torch.linspace(0, 1, n_side, device=device)
    y = torch.linspace(0, 1, n_side, device=device)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    x_flat = X.reshape(-1)
    y_flat = Y.reshape(-1)

    with torch.no_grad():
        T_pred = model(x_flat, y_flat).squeeze()
        T_exact = analytical_solution(x_flat, y_flat).squeeze()
        error = torch.norm(T_pred - T_exact) / torch.norm(T_exact)
    return error.item()


def train_pinn(
    hidden_layers: int = 5,
    neurons: int = 128,
    activation: str = 'sin',
    n_interior: int = 5000,
    n_boundary: int = 100,
    epochs: int = 3000,
    lr: float = 1e-3,
    w_pde: float = 1.0,
    w_bc: float = 10.0,
    lr_schedule: bool = True,
    log_every: int = 300,
    source_fn=None,
    model=None,
):
    """
    Train a PINN to solve the 2D Laplace or Poisson equation.

    Laplace:  nabla^2 T = 0          (source_fn=None)
    Poisson:  nabla^2 T = f(x,y)     (source_fn=callable)

    Args:
        source_fn: f(x,y) for Poisson equation, or None for Laplace.
                   Signature: (x: (N,1), y: (N,1)) -> (N,1).
        model: existing PINN to continue training (creates new if None)

    Returns:
        model: trained PINN
        history: dict with loss and error logs
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if model is None:
        model = PINN(hidden_layers, neurons, activation).to(device)
    else:
        model = model.to(device)

    # Sample boundary points (fixed)
    x_bc, y_bc, T_bc = sample_boundary(n_boundary)
    x_bc, y_bc, T_bc = x_bc.to(device), y_bc.to(device), T_bc.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if lr_schedule:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {'epoch': [], 'loss': [], 'pde_loss': [], 'bc_loss': [], 'l2_error': []}

    for epoch in range(1, epochs + 1):
        # Sample fresh interior points each epoch
        x_int, y_int = sample_interior(n_interior)
        x_int, y_int = x_int.to(device), y_int.to(device)

        x_int.requires_grad_(True)
        y_int.requires_grad_(True)

        # PDE residual loss
        laplacian = model.compute_laplacian(x_int, y_int)
        residual = laplacian if source_fn is None else laplacian - source_fn(x_int, y_int)
        pde_loss = torch.mean(residual ** 2)

        # Boundary condition loss
        T_bc_pred = model(x_bc, y_bc)
        bc_loss = torch.mean((T_bc_pred - T_bc) ** 2)

        # Total loss
        loss = w_pde * pde_loss + w_bc * bc_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if lr_schedule:
            scheduler.step()

        if epoch % log_every == 0 or epoch == 1:
            l2_err = relative_l2_error(model)
            history['epoch'].append(epoch)
            history['loss'].append(loss.item())
            history['pde_loss'].append(pde_loss.item())
            history['bc_loss'].append(bc_loss.item())
            history['l2_error'].append(l2_err)
            print(f"Epoch {epoch:6d} | Loss: {loss.item():.4e} | "
                  f"PDE: {pde_loss.item():.4e} | BC: {bc_loss.item():.4e} | "
                  f"L2 error: {l2_err:.4e}")

    return model, history


def finetune_lbfgs(model, n_interior=10000, n_boundary=100,
                   w_pde=1.0, w_bc=10.0, max_iter=150,
                   tolerance_grad=1e-7, tolerance_change=1e-9,
                   log_every=25, source_fn=None):
    """
    Fine-tune PINN with L-BFGS for high-precision convergence.

    L-BFGS uses a fixed, larger collocation set and is the standard
    approach in PINN literature for achieving <1% error.

    Args:
        source_fn: f(x,y) for Poisson equation, or None for Laplace.
    """
    device = next(model.parameters()).device

    # Fixed large collocation set
    x_int, y_int = sample_interior(n_interior)
    x_int, y_int = x_int.to(device), y_int.to(device)
    x_bc, y_bc, T_bc = sample_boundary(n_boundary)
    x_bc, y_bc, T_bc = x_bc.to(device), y_bc.to(device), T_bc.to(device)

    x_int.requires_grad_(True)
    y_int.requires_grad_(True)

    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=20,
        max_eval=25,
        tolerance_grad=tolerance_grad,
        tolerance_change=tolerance_change,
        history_size=50,
        line_search_fn='strong_wolfe',
    )

    history = {'epoch': [], 'loss': [], 'pde_loss': [], 'bc_loss': [], 'l2_error': []}

    def closure():
        optimizer.zero_grad()
        x_int.requires_grad_(True)
        y_int.requires_grad_(True)
        laplacian = model.compute_laplacian(x_int, y_int)
        residual = laplacian if source_fn is None else laplacian - source_fn(x_int, y_int)
        pde_loss = torch.mean(residual ** 2)
        T_bc_pred = model(x_bc, y_bc)
        bc_loss = torch.mean((T_bc_pred - T_bc) ** 2)
        loss = w_pde * pde_loss + w_bc * bc_loss
        loss.backward()
        return loss

    for iteration in range(1, max_iter + 1):
        loss = optimizer.step(closure)

        if iteration % log_every == 0 or iteration == 1:
            x_int.requires_grad_(True)
            y_int.requires_grad_(True)
            with torch.no_grad():
                T_bc_pred = model(x_bc, y_bc)
                bc_loss = torch.mean((T_bc_pred - T_bc) ** 2).item()
            laplacian = model.compute_laplacian(x_int, y_int)
            residual = laplacian if source_fn is None else laplacian - source_fn(x_int, y_int)
            pde_loss = torch.mean(residual ** 2).item()
            l2_err = relative_l2_error(model)
            history['epoch'].append(iteration)
            history['loss'].append(loss.item())
            history['pde_loss'].append(pde_loss)
            history['bc_loss'].append(bc_loss)
            history['l2_error'].append(l2_err)
            print(f"LBFGS {iteration:4d} | Loss: {loss.item():.4e} | "
                  f"PDE: {pde_loss:.4e} | BC: {bc_loss:.4e} | "
                  f"L2 error: {l2_err:.4e}")

    return model, history
