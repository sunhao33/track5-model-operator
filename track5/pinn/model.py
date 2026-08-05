"""
PINN for 2D steady-state heat conduction.

Solves: nabla^2 T = 0 (Laplace) or nabla^2 T = f(x,y) (Poisson)
Domain: [0,1]×[0,1], Dirichlet BC.  MLP ≥ 4 layers, ≥ 64 neurons.
"""

import os as _os
import sys as _sys
import torch
import torch.nn as nn

_PARENT_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PARENT_DIR not in _sys.path:
    _sys.path.insert(0, _PARENT_DIR)

try:
    from biren.compat import SupaLaplacianKernel, has_supa
    _USE_SUPA_LAPLACIAN = has_supa()
except ImportError:
    SupaLaplacianKernel = None
    _USE_SUPA_LAPLACIAN = False


# ============================================================
# LaplacianKernel — 二阶导数算子 (autograd.grad / SUPA batched_hessian)
# ============================================================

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

    def compute_laplacian(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute nabla^2 T = d^2T/dx^2 + d^2T/dy^2.

        Dispatches to SupaLaplacianKernel (SUPA batched_hessian) when
        BIREN GPU is available; falls back to LaplacianKernel (double
        autograd.grad) on CPU/CUDA.

        Args:
            x: (N, 1) interior collocation points, requires_grad=True
            y: (N, 1) interior collocation points, requires_grad=True
        Returns:
            laplacian: (N, 1)
        """
        T = self.forward(x, y)
        if _USE_SUPA_LAPLACIAN and SupaLaplacianKernel is not None:
            return SupaLaplacianKernel.compute(T, x, y)
        return LaplacianKernel.compute(T, x, y)
