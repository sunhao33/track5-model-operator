"""
NS data pipeline — synthetic generator + loader for FNO Navier-Stokes.

Generates 2D vorticity fields using a spectral method solver
(Crank-Nicolson diffusion + RK4 advection), producing physically
consistent input-output pairs without external dependencies.
"""

import torch
import numpy as np


def _solve_poisson(omega, dx):
    """Spectral Poisson solve: Δψ = -ω → ψ = F^{-1}[F[ω] / |k|²]."""
    B, C, H, W = omega.shape
    kx = torch.fft.fftfreq(H, d=dx, device=omega.device) * 2 * torch.pi
    ky = torch.fft.rfftfreq(W, d=dx, device=omega.device) * 2 * torch.pi
    Kx, Ky = torch.meshgrid(kx, ky, indexing='ij')
    k2 = Kx**2 + Ky**2
    k2[0, 0] = 1.0
    omega_hat = torch.fft.rfft2(omega)
    psi_hat = omega_hat / k2.unsqueeze(0).unsqueeze(0)
    return torch.fft.irfft2(psi_hat, s=(H, W))


def _velocity_from_streamfunction(psi, dx):
    """u = ∂ψ/∂y, v = -∂ψ/∂x via spectral differentiation."""
    B, C, H, W = psi.shape
    kx = torch.fft.fftfreq(H, d=dx, device=psi.device) * 2 * torch.pi
    ky = torch.fft.rfftfreq(W, d=dx, device=psi.device) * 2 * torch.pi
    Kx, Ky = torch.meshgrid(kx, ky, indexing='ij')
    psi_hat = torch.fft.rfft2(psi)
    u = torch.fft.irfft2(1j * Ky.unsqueeze(0).unsqueeze(0) * psi_hat, s=(H, W))
    v = torch.fft.irfft2(-1j * Kx.unsqueeze(0).unsqueeze(0) * psi_hat, s=(H, W))
    return u.real, v.real


def _advection_rhs(omega, u, v, dx):
    """∂ω/∂t = -(u·∇)ω via spectral gradients."""
    B, C, H, W = omega.shape
    kx = torch.fft.fftfreq(H, d=dx, device=omega.device) * 2 * torch.pi
    ky = torch.fft.rfftfreq(W, d=dx, device=omega.device) * 2 * torch.pi
    Kx, Ky = torch.meshgrid(kx, ky, indexing='ij')
    omega_hat = torch.fft.rfft2(omega)
    omega_x = torch.fft.irfft2(1j * Kx.unsqueeze(0).unsqueeze(0) * omega_hat, s=(H, W))
    omega_y = torch.fft.irfft2(1j * Ky.unsqueeze(0).unsqueeze(0) * omega_hat, s=(H, W))
    return -(u.real * omega_x.real + v.real * omega_y.real)


def _diffusion_step(omega, nu, dt, dx):
    """Crank-Nicolson diffusion: ω_{t+dt} = F^{-1}[(1 - 0.5ν|k|²dt) / (1 + 0.5ν|k|²dt) · F[ω]]."""
    B, C, H, W = omega.shape
    kx = torch.fft.fftfreq(H, d=dx, device=omega.device) * 2 * torch.pi
    ky = torch.fft.rfftfreq(W, d=dx, device=omega.device) * 2 * torch.pi
    Kx, Ky = torch.meshgrid(kx, ky, indexing='ij')
    k2 = Kx**2 + Ky**2
    factor = (1 - 0.5 * nu * k2 * dt) / (1 + 0.5 * nu * k2 * dt)
    omega_hat = torch.fft.rfft2(omega)
    return torch.fft.irfft2(factor.unsqueeze(0).unsqueeze(0) * omega_hat, s=(H, W))


def _rk4_step(omega, nu, dt, dx):
    """RK4 advection + Crank-Nicolson diffusion operator splitting."""
    def rhs(w):
        psi = _solve_poisson(w, dx)
        u, v = _velocity_from_streamfunction(psi, dx)
        return _advection_rhs(w, u, v, dx)

    k1 = rhs(omega)
    k2 = rhs(omega + 0.5 * dt * k1)
    k3 = rhs(omega + 0.5 * dt * k2)
    k4 = rhs(omega + dt * k3)
    omega_adv = omega + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return _diffusion_step(omega_adv, nu, dt, dx)


def generate_ns_synthetic(n_samples: int = 256, resolution: int = 64,
                          nu: float = 1e-4, delta_t: float = 0.05,
                          n_substeps: int = 10, device: str = 'cpu'):
    """Generate 2D vorticity fields via spectral NS solver.

    Initializes random Fourier-mode vorticity fields, then evolves them
    with a pseudo-spectral NS solver (RK4 advection + Crank-Nicolson
    diffusion) to create physically consistent input-output pairs.

    Args:
        n_samples:   number of samples to generate
        resolution:  spatial grid resolution (H=W)
        nu:          kinematic viscosity
        delta_t:     time step between input and output
        n_substeps:  solver substeps per delta_t for accuracy
        device:      torch device

    Returns:
        x: (n_samples, 1, H, W) — input vorticity
        y: (n_samples, 1, H, W) — target vorticity after delta_t
    """
    H = W = resolution
    dx = 2.0 * torch.pi / H
    dt_sub = delta_t / n_substeps

    k = torch.arange(H, dtype=torch.float32, device=device)
    kx, ky = torch.meshgrid(k, k, indexing='ij')
    kk = (kx - H / 2) ** 2 + (ky - H / 2) ** 2
    kk[0, 0] = 1.0

    x_list, y_list = [], []

    for i in range(n_samples):
        # Random Fourier-mode superposition as initial vorticity
        coeff = torch.randn(1, 1, H, H, dtype=torch.float32, device=device)
        coeff_hat = torch.fft.rfft2(coeff)
        omega_hat = coeff_hat / (1 + kk.unsqueeze(0).unsqueeze(0)[:, :, :, :H // 2 + 1])
        omega = torch.fft.irfft2(omega_hat, s=(H, W))
        omega = omega / omega.std()

        x_list.append(omega.squeeze(0).clone())  # (1, H, W)

        # Evolve to target time
        for _ in range(n_substeps):
            omega = _rk4_step(omega, nu, dt_sub, dx)

        y_list.append(omega.squeeze(0).clone())  # (1, H, W)

        if (i + 1) % 50 == 0:
            print(f"  NS synthetic: {i + 1}/{n_samples} samples generated")

    return torch.stack(x_list), torch.stack(y_list)


class NSDataLoader:
    """Batched data iterator for FNO-NS training."""

    def __init__(self, x, y, batch_size: int = 16, shuffle: bool = True):
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n = len(x)

    def __iter__(self):
        idx = torch.randperm(self.n) if self.shuffle else torch.arange(self.n)
        for i in range(0, self.n, self.batch_size):
            batch_idx = idx[i:i + self.batch_size]
            yield self.x[batch_idx], self.y[batch_idx]

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size
