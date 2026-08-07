"""
PINN for 2D steady-state heat conduction.

Solves: nabla^2 T = 0 (Laplace) or nabla^2 T = f(x,y) (Poisson)
Domain: [0,1]×[0,1], Dirichlet BC.  MLP ≥ 4 layers, ≥ 64 neurons.

Laplacian backends (multi-kernel dispatch):
  - autograd:  double torch.autograd.grad — scattered training points
  - stencil:   LaplacianStencilFunction (torch.autograd.Function) — grid eval
  - cpp:       C++/ATen 5-point stencil (torch.extension) — BIREN/CUDA
  - supa:      SupaLaplacianKernel → supa.autograd.batched_hessian
"""

import os as _os
import sys as _sys
import math as _math
import torch
import torch.nn as nn
import torch.nn.functional as F

_PARENT_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PARENT_DIR not in _sys.path:
    _sys.path.insert(0, _PARENT_DIR)

try:
    from biren.compat import SupaLaplacianKernel, has_supa
    _USE_SUPA_LAPLACIAN = has_supa()
except ImportError:
    SupaLaplacianKernel = None
    _USE_SUPA_LAPLACIAN = False

# Lazy-loaded C++ extension
_laplacian_cpp = None


def _get_cpp_laplacian():
    """Lazy-load the C++ Laplacian extension. Returns None if unavailable."""
    global _laplacian_cpp
    if _laplacian_cpp is not None:
        return _laplacian_cpp
    try:
        _cpp_dir = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'cpp')
        if _os.path.isdir(_cpp_dir):
            _sys.path.insert(0, _cpp_dir)
        import laplacian as _lap
        _laplacian_cpp = _lap
    except ImportError:
        _laplacian_cpp = False
    return _laplacian_cpp if _laplacian_cpp is not False else None


# ============================================================
# LaplacianStencilFunction — 5-point stencil ∇² on regular 2D grid
# ============================================================

_STENCIL_KERNEL = None  # cached (1,1,3,3) conv weight


def _stencil_weight(dtype, device):
    """5-point Laplacian stencil: [[0,1,0],[1,-4,1],[0,1,0]] as conv2d weight."""
    global _STENCIL_KERNEL
    if _STENCIL_KERNEL is None or _STENCIL_KERNEL.device != device:
        w = torch.tensor([[[[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]]],
                         dtype=dtype, device=device)
        _STENCIL_KERNEL = w
    return _STENCIL_KERNEL


class LaplacianStencilFunction(torch.autograd.Function):
    """
    2D Laplacian on a regular grid via 5-point central-difference stencil.

    Input T is a (N,) or (N,1) vector sampled on a regular n×n grid,
    row-major. Internally reshaped to (1,1,n,n) and convolved with the
    5-point stencil kernel.  Result is ∇²T at interior points only
    (zero-padded edges).

    Forward:   (T, n) → ∇²T via conv2d with fixed kernel / h²
    Backward:  the Laplacian stencil is self-adjoint — same stencil
               applied to grad_output.
    """

    @staticmethod
    def forward(ctx, T, n):
        """
        Args:
            T: (n*n,) or (n*n, 1) — temperature on n×n grid (row-major)
            n: grid size (side length)
        Returns:
            laplacian: (n*n, 1) — ∇²T at each grid point
        """
        h = 1.0 / (n - 1)  # grid spacing
        h2 = h * h

        T_view = T.reshape(1, 1, n, n).contiguous()
        kernel = _stencil_weight(T.dtype, T.device)

        # conv2d with 1-pixel padding (replicates zero Dirichlet BC)
        lap = F.conv2d(T_view, kernel, padding=1) / h2

        ctx.save_for_backward(kernel)
        ctx.h2 = h2
        ctx.n = n

        return lap.reshape(n * n, 1)

    @staticmethod
    def backward(ctx, grad_output):
        """
        The 5-point Laplacian stencil is self-adjoint under the L2 inner
        product (discrete, with zero-Dirichlet boundary).  The backward
        applies the same stencil to grad_output.
        """
        n = ctx.n
        h2 = ctx.h2
        kernel, = ctx.saved_tensors

        go = grad_output.reshape(1, 1, n, n).contiguous()
        grad_T = F.conv2d(go, kernel, padding=1) / h2
        return grad_T.reshape(n * n, 1), None


class LaplacianKernel:
    """
    nabla^2 T = d^2T/dx^2 + d^2T/dy^2

    通过双重 torch.autograd.grad 实现，等价于 SUPA batched_hessian.
    create_graph=True 自动构建高阶计算图，无需手写 backward.
    """

    @staticmethod
    def compute(T: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ones = torch.ones_like(T)

        dT_dx = torch.autograd.grad(T, x, grad_outputs=ones,
                                     create_graph=True, retain_graph=True)[0]
        d2T_dx2 = torch.autograd.grad(dT_dx, x, grad_outputs=ones,
                                       create_graph=True, retain_graph=True)[0]

        dT_dy = torch.autograd.grad(T, y, grad_outputs=ones,
                                     create_graph=True, retain_graph=True)[0]
        d2T_dy2 = torch.autograd.grad(dT_dy, y, grad_outputs=ones,
                                       create_graph=True, retain_graph=True)[0]

        return d2T_dx2 + d2T_dy2


class PINN(nn.Module):
    """
    MLP for PINN temperature field prediction.

    Args:
        hidden_layers: number of hidden layers (default 5, >= 4 required)
        neurons: neurons per hidden layer (default 128, >= 64 required)
        activation: 'tanh' or 'sin'
    """

    def __init__(self, hidden_layers: int = 5, neurons: int = 128,
                 activation: str = 'sin'):
        super().__init__()

        layers = [nn.Linear(2, neurons)]
        for _ in range(hidden_layers):
            layers.append(nn.Linear(neurons, neurons))
        layers.append(nn.Linear(neurons, 1))

        self.layers = nn.ModuleList(layers)
        self.activation = torch.sin if activation == 'sin' else torch.tanh
        self.act_name = activation

        self._init_weights()

    def _init_weights(self):
        for m in self.layers:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N,) or (N, 1) x-coordinates
            y: (N,) or (N, 1) y-coordinates
        Returns:
            T: (N, 1) predicted temperature
        """
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        inp = torch.cat([x, y], dim=-1)

        h = inp
        for layer in self.layers[:-1]:
            h = self.activation(layer(h))
        return self.layers[-1](h)

    def compute_laplacian(self, x: torch.Tensor, y: torch.Tensor,
                           backend: str = 'autograd') -> torch.Tensor:
        """
        Compute nabla^2 T = d^2T/dx^2 + d^2T/dy^2.

        Multi-backend dispatch:
          - 'autograd': double autograd.grad (scattered training points)
          - 'stencil':  LaplacianStencilFunction on regular grid (custom Function)
          - 'cpp':      C++ ATen 5-point stencil extension
          - 'supa':     SupaLaplacianKernel → supa.autograd.batched_hessian
          - 'auto':     autograd for scattered, stencil for regular grid

        Args:
            x: (N, 1) collocation points, requires_grad=True (autograd mode)
            y: (N, 1) collocation points, requires_grad=True (autograd mode)
            backend: one of 'autograd' | 'stencil' | 'cpp' | 'supa' | 'auto'
        Returns:
            laplacian: (N, 1)
        """
        N = x.shape[0]

        # Detect if inputs form a regular n×n grid
        _grid_n = None
        if backend in ('stencil', 'cpp', 'auto'):
            _n = int(_math.isqrt(N))
            if _n * _n == N:
                _grid_n = _n

        # Auto-select: stencil for regular grid, autograd for scattered
        if backend == 'auto':
            backend = 'stencil' if _grid_n is not None else 'autograd'

        # Grid-based backends (stencil / cpp)
        if backend in ('stencil', 'cpp') and _grid_n is not None:
            with torch.no_grad():
                T = self.forward(x, y)  # (N, 1)

            if backend == 'cpp':
                cpp_lap = _get_cpp_laplacian()
                if cpp_lap is not None:
                    return cpp_lap.laplacian_stencil_2d(T, _grid_n)

            return LaplacianStencilFunction.apply(T, _grid_n)

        # Analytical backends (autograd / supa)
        T = self.forward(x, y)
        if backend == 'supa' and _USE_SUPA_LAPLACIAN and SupaLaplacianKernel is not None:
            return SupaLaplacianKernel.compute(T, x, y)
        return LaplacianKernel.compute(T, x, y)

    def compute_laplacian_grid(self, n_grid: int = 100) -> torch.Tensor:
        """
        Compute ∇²T on a regular n×n grid using the stencil kernel.

        This is a convenience method that uses LaplacianStencilFunction
        for fast grid evaluation (inference/visualization).

        Args:
            n_grid: grid resolution (side length)
        Returns:
            laplacian: (n_grid*n_grid, 1)
        """
        h = 1.0 / (n_grid - 1)
        x = torch.linspace(0, 1, n_grid, device=self._device())
        y = torch.linspace(0, 1, n_grid, device=self._device())
        X, Y = torch.meshgrid(x, y, indexing='ij')

        x_flat = X.reshape(-1, 1)
        y_flat = Y.reshape(-1, 1)

        with torch.no_grad():
            T = self.forward(x_flat, y_flat)

        cpp_lap = _get_cpp_laplacian()
        if cpp_lap is not None:
            try:
                return cpp_lap.laplacian_stencil_2d(T, n_grid)
            except Exception:
                pass

        return LaplacianStencilFunction.apply(T, n_grid)

    def _device(self):
        return next(self.parameters()).device
