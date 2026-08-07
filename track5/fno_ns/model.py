"""
FNO2d — 2D Fourier Neural Operator for Navier-Stokes.

Reference: Li et al. "Fourier Neural Operator for Parametric PDEs" (ICLR 2021)

Architecture:  P → F1 → F2 → F3 → F4 → Q
  P:  1×1 conv lifting   (input_channels → hidden_channels)
  Fi: Fourier2d + W       (SpectralConv2d + 1×1 conv skip) + GELU
  Q:  1×1 conv projection (hidden_channels → output_channels)
"""

import torch
import torch.nn as nn
import sys
import os
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
from spectral_conv2d.spectral_conv2d import SpectralConv2d


class Fourier2d(nn.Module):
    """Single FNO Fourier layer: SpectralConv2d + pointwise skip connection + GELU."""

    def __init__(self, channels: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = SpectralConv2d(channels, channels, modes1, modes2)
        self.skip = nn.Conv2d(channels, channels, 1)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.spectral(x) + self.skip(x))


class FNO2d(nn.Module):
    """
    2D FNO for vorticity prediction on regular grids.

    Args:
        in_channels:   input channels (e.g. 1 for vorticity + 2 for grid coords = 3)
        out_channels:  output channels (e.g. 1 for vorticity)
        hidden:        hidden channel width
        modes1, modes2: Fourier mode truncation
        n_layers:      number of Fourier layers
        grid:          append (x, y) coordinate grids to input
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 hidden: int = 32, modes1: int = 12, modes2: int = 12,
                 n_layers: int = 4, grid: bool = True):
        super().__init__()
        self.grid = grid
        effective_in = in_channels + 2 if grid else in_channels

        self.lifting = nn.Conv2d(effective_in, hidden, 1)
        self.layers = nn.ModuleList([
            Fourier2d(hidden, modes1, modes2) for _ in range(n_layers)
        ])
        self.projection = nn.Conv2d(hidden, out_channels, 1)

    def _append_grid(self, x):
        """Append (x, y) coordinate grids as additional channels."""
        B, _, H, W = x.shape
        device = x.device
        y_grid = torch.linspace(0, 1, H, device=device).view(1, 1, H, 1).expand(B, 1, H, W)
        x_grid = torch.linspace(0, 1, W, device=device).view(1, 1, 1, W).expand(B, 1, H, W)
        return torch.cat([x, y_grid, x_grid], dim=1)

    def forward(self, x):
        if self.grid:
            x = self._append_grid(x)
        x = self.lifting(x)
        for layer in self.layers:
            x = layer(x)
        return self.projection(x)

    def extra_repr(self):
        return (f"in={self.lifting.in_channels - (2 if self.grid else 0)}, "
                f"out={self.projection.out_channels}, "
                f"hidden={self.projection.in_channels}, "
                f"layers={len(self.layers)}, grid={self.grid}")
