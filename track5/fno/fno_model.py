"""
FNO (Fourier Neural Operator) — Li et al., 2021.

Architecture:
  Input(x) [B, T_in, H, W]
    -> FC [T_in -> hidden]
    -> [SpectralConv2d + SkipConnection + GELU] x N_layers
    -> FC [hidden -> T_out]
    -> Output [B, T_out, H, W]
"""

import torch
import torch.nn as nn
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spectral_conv2d.spectral_conv2d import SpectralConv2d, SpectralConv3d


class FNOBlock2d(nn.Module):
    """Single FNO block: SpectralConv + Linear skip + GELU."""

    def __init__(self, channels: int, modes1: int, modes2: int,
                 kernel: str = 'matmul', H: int = 0, W: int = 0):
        super().__init__()
        kwargs = {'H': H, 'W': W} if kernel == 'pruned' else {}
        self.spectral = SpectralConv2d(channels, channels, modes1, modes2,
                                       kernel=kernel, **kwargs)
        self.skip = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(self.spectral(x) + self.skip(x))


class FNO2d(nn.Module):
    """
    2D FNO for rectangular grids (e.g. Navier-Stokes, Darcy Flow).

    Args:
        in_channels:  input features (T_in for time-stepping)
        out_channels: output features (T_out)
        hidden:       internal channel width
        modes1, modes2: Fourier mode count per spatial dim
        n_layers:     number of FNO blocks (default 4, per Li et al.)
        kernel:       backend for SpectralConv2d
        H, W:         spatial dims (required only for kernel='pruned')
    """

    def __init__(self, in_channels: int = 10, out_channels: int = 1,
                 hidden: int = 32, modes1: int = 12, modes2: int = 12,
                 n_layers: int = 4, kernel: str = 'matmul',
                 H: int = 0, W: int = 0):
        super().__init__()
        self.H, self.W = H, W
        self.fc_in = nn.Linear(in_channels, hidden)
        self.blocks = nn.ModuleList([
            FNOBlock2d(hidden, modes1, modes2, kernel, H=H, W=W)
            for _ in range(n_layers)
        ])
        self.fc_out = nn.Linear(hidden, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_in, H, W) input field
        Returns:
            (B, C_out, H, W) output field
        """
        B, _, H, W = x.shape
        x = x.permute(0, 2, 3, 1)               # (B, H, W, C)
        x = self.fc_in(x)                        # (B, H, W, hidden)
        x = x.permute(0, 3, 1, 2)                # (B, hidden, H, W)

        for block in self.blocks:
            x = block(x) + x                     # residual

        x = x.permute(0, 2, 3, 1)                # (B, H, W, hidden)
        x = self.fc_out(x)                        # (B, H, W, C_out)
        return x.permute(0, 3, 1, 2)              # (B, C_out, H, W)

    def count_params(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable}


class FNOBlock3d(nn.Module):
    """3D FNO block."""

    def __init__(self, channels: int, modes1: int, modes2: int, modes3: int,
                 kernel: str = 'python'):
        super().__init__()
        self.spectral = SpectralConv3d(channels, channels, modes1, modes2,
                                       modes3, kernel=kernel)
        self.skip = nn.Conv3d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(self.spectral(x) + self.skip(x))


class FNO3d(nn.Module):
    """3D FNO for volumetric data."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1,
                 hidden: int = 16, modes1: int = 8, modes2: int = 8,
                 modes3: int = 8, n_layers: int = 4, kernel: str = 'python'):
        super().__init__()
        self.fc_in = nn.Linear(in_channels, hidden)
        self.blocks = nn.ModuleList([
            FNOBlock3d(hidden, modes1, modes2, modes3, kernel)
            for _ in range(n_layers)
        ])
        self.fc_out = nn.Linear(hidden, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, D, H, W = x.shape
        x = x.permute(0, 2, 3, 4, 1)
        x = self.fc_in(x)
        x = x.permute(0, 4, 1, 2, 3)
        for block in self.blocks:
            x = block(x) + x
        x = x.permute(0, 2, 3, 4, 1)
        x = self.fc_out(x)
        return x.permute(0, 4, 1, 2, 3)

    def count_params(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable}
