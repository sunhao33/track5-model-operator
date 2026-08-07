"""BIREN optimization exploration — 1D FFT decomposition + channel splits.

Tests the new optimized path in spectral_conv2d.py:
  - 1D ifft(n=H) + irfft(n=W) vs torch.zeros + safe_irfft2
  - Channel-split group sizes for the 1D decomposition path
  - matmul kernel comparison (python autograd.Function vs einsum)
  - Full pipeline breakdown
"""
import torch
import time

torch.manual_seed(42)
B, C_in, C_out, H, W = 4, 32, 64, 256, 256
modes = 16
n_iter = 20

x = torch.randn(B, C_in, H, W)

print("=" * 60)
print("BIREN Optimization — 1D FFT Decomposition + Channel Split")
print("=" * 60)
print(f"Config: B={B}, C={C_in}->{C_out}, H={H}, W={W}, modes={modes}")
print()

# --- Prep: compute frequency-domain data ---
x_ft = torch.fft.rfft2(x)
x_ft_trunc = x_ft[:, :, :modes, :modes]
wr = torch.randn(C_in, C_out, modes, modes) * 0.01
wi = torch.randn(C_in, C_out, modes, modes) * 0.01
xr, xi = x_ft_trunc.real, x_ft_trunc.imag
perm = (1, 0, 2, 3)
wr_t = wr.permute(*perm).unsqueeze(0)
wi_t = wi.permute(*perm).unsqueeze(0)
or_py = (xr.unsqueeze(1) * wr_t).sum(dim=2) - (xi.unsqueeze(1) * wi_t).sum(dim=2)
oi_py = (xr.unsqueeze(1) * wi_t).sum(dim=2) + (xi.unsqueeze(1) * wr_t).sum(dim=2)
out_ft_trunc = torch.complex(or_py, oi_py)

print("=== 1. Old path: torch.zeros + safe_irfft2 (baseline) ===")
for g_size in [12, 16, 20, 24]:
    for _ in range(5):
        parts = []
        for g in range(0, C_out, g_size):
            g_end = min(g + g_size, C_out)
            gs = g_end - g
            chunk_padded = torch.zeros(B, gs, H, W // 2 + 1, dtype=torch.complex64)
            chunk_padded[:, :, :modes, :modes] = out_ft_trunc[:, g:g_end, :, :]
            parts.append(torch.fft.irfft2(chunk_padded, s=(H, W)))
        y = torch.cat(parts, dim=1)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        parts = []
        for g in range(0, C_out, g_size):
            g_end = min(g + g_size, C_out)
            gs = g_end - g
            chunk_padded = torch.zeros(B, gs, H, W // 2 + 1, dtype=torch.complex64)
            chunk_padded[:, :, :modes, :modes] = out_ft_trunc[:, g:g_end, :, :]
            parts.append(torch.fft.irfft2(chunk_padded, s=(H, W)))
        y = torch.cat(parts, dim=1)
    t = (time.perf_counter() - t0) / n_iter * 1000
    n_g = (C_out + g_size - 1) // g_size
    print(f"  C={g_size:2d} ({n_g} groups, padded irfft2): {t:.1f}ms")

print()
print("=== 2. New path: 1D ifft(n=H) + irfft(n=W) — no explicit pad ===")
for g_size in [12, 16, 20, 24, 32]:
    for _ in range(5):
        parts = []
        for g in range(0, C_out, g_size):
            g_end = min(g + g_size, C_out)
            chunk = out_ft_trunc[:, g:g_end, :, :]
            temp = torch.fft.ifft(chunk, dim=-2, n=H)
            parts.append(torch.fft.irfft(temp, dim=-1, n=W))
        y = torch.cat(parts, dim=1)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        parts = []
        for g in range(0, C_out, g_size):
            g_end = min(g + g_size, C_out)
            chunk = out_ft_trunc[:, g:g_end, :, :]
            temp = torch.fft.ifft(chunk, dim=-2, n=H)
            parts.append(torch.fft.irfft(temp, dim=-1, n=W))
        y = torch.cat(parts, dim=1)
    t = (time.perf_counter() - t0) / n_iter * 1000
    n_g = (C_out + g_size - 1) // g_size
    print(f"  C={g_size:2d} ({n_g} groups, 1D decomp): {t:.1f}ms")

print()
print("=== 3. Complex matmul kernel comparison ===")
# python autograd.Function
for _ in range(5):
    wr_t = wr.permute(1, 0, 2, 3).unsqueeze(0)
    wi_t = wi.permute(1, 0, 2, 3).unsqueeze(0)
    or0 = (xr.unsqueeze(1) * wr_t).sum(dim=2) - (xi.unsqueeze(1) * wi_t).sum(dim=2)
    oi0 = (xr.unsqueeze(1) * wi_t).sum(dim=2) + (xi.unsqueeze(1) * wr_t).sum(dim=2)
t0 = time.perf_counter()
for _ in range(n_iter):
    wr_t = wr.permute(1, 0, 2, 3).unsqueeze(0)
    wi_t = wi.permute(1, 0, 2, 3).unsqueeze(0)
    or0 = (xr.unsqueeze(1) * wr_t).sum(dim=2) - (xi.unsqueeze(1) * wi_t).sum(dim=2)
    oi0 = (xr.unsqueeze(1) * wi_t).sum(dim=2) + (xi.unsqueeze(1) * wr_t).sum(dim=2)
t_py = (time.perf_counter() - t0) / n_iter * 1000
print(f"  python autograd.Function: {t_py:.1f}ms")

# einsum complex
xc = torch.view_as_complex(torch.stack([xr, xi], dim=-1))
wc = torch.view_as_complex(torch.stack([wr, wi], dim=-1))
for _ in range(5):
    out = torch.einsum('bimn,iomn->bomn', xc, wc)
t0 = time.perf_counter()
for _ in range(n_iter):
    out = torch.einsum('bimn,iomn->bomn', xc, wc)
t_ei = (time.perf_counter() - t0) / n_iter * 1000
print(f"  einsum complex:         {t_ei:.1f}ms")

# einsum 4x real
for _ in range(5):
    or_ei = torch.einsum('bimn,iomn->bomn', xr, wr) - torch.einsum('bimn,iomn->bomn', xi, wi)
    oi_ei = torch.einsum('bimn,iomn->bomn', xr, wi) + torch.einsum('bimn,iomn->bomn', xi, wr)
t0 = time.perf_counter()
for _ in range(n_iter):
    or_ei = torch.einsum('bimn,iomn->bomn', xr, wr) - torch.einsum('bimn,iomn->bomn', xi, wi)
    oi_ei = torch.einsum('bimn,iomn->bomn', xr, wi) + torch.einsum('bimn,iomn->bomn', xi, wr)
t_ei2 = (time.perf_counter() - t0) / n_iter * 1000
print(f"  einsum 4x real:         {t_ei2:.1f}ms")

print()
print("=== 4. Full pipeline: SpectralConv2d (new code path) ===")
from spectral_conv2d import SpectralConv2d

# Test with python kernel (autograd.Function)
for kernel in ['python', 'matmul']:
    conv = SpectralConv2d(C_in, C_out, modes, modes, kernel=kernel)
    for _ in range(5):
        y = conv(x)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        y = conv(x)
    t = (time.perf_counter() - t0) / n_iter * 1000
    print(f"  kernel='{kernel}': {t:.1f}ms")

print()
print("=== 5. FFT-only cost (no matmul, no weights) ===")
# Full rfft2 + irfft2 roundtrip
for _ in range(5):
    xf = torch.fft.rfft2(x)
    xf_pad = torch.zeros(4, 64, 256, 129, dtype=torch.complex64)
    xf_pad[:, :, :16, :16] = xf[:, :, :16, :16]
    yf = torch.fft.irfft2(xf_pad, s=(256, 256))
t0 = time.perf_counter()
for _ in range(n_iter):
    xf = torch.fft.rfft2(x)
    xf_pad = torch.zeros(4, 64, 256, 129, dtype=torch.complex64)
    xf_pad[:, :, :16, :16] = xf[:, :, :16, :16]
    yf = torch.fft.irfft2(xf_pad, s=(256, 256))
t_full = (time.perf_counter() - t0) / n_iter * 1000
print(f"  Full rfft2 + pad + irfft2 (C=64): {t_full:.1f}ms")

# 1D decomp with channel split
for _ in range(5):
    xf = torch.fft.rfft2(x)
    parts = []
    for g in range(0, 64, 24):
        g_end = min(g + 24, 64)
        chunk = xf[:, g:g_end, :16, :16]
        temp = torch.fft.ifft(chunk, dim=-2, n=256)
        parts.append(torch.fft.irfft(temp, dim=-1, n=256))
    yf = torch.cat(parts, dim=1)
t0 = time.perf_counter()
for _ in range(n_iter):
    xf = torch.fft.rfft2(x)
    parts = []
    for g in range(0, 64, 24):
        g_end = min(g + 24, 64)
        chunk = xf[:, g:g_end, :16, :16]
        temp = torch.fft.ifft(chunk, dim=-2, n=256)
        parts.append(torch.fft.irfft(temp, dim=-1, n=256))
    yf = torch.cat(parts, dim=1)
t_1d = (time.perf_counter() - t0) / n_iter * 1000
print(f"  1D decomp + C=24 split (no pad):    {t_1d:.1f}ms")

print()
print("=== 6. Backward pass ===")
conv = SpectralConv2d(C_in, C_out, modes, modes, kernel='python')
for _ in range(5):
    y = conv(x)
    y.backward(torch.ones_like(y))
t0 = time.perf_counter()
for _ in range(n_iter):
    y = conv(x)
    y.backward(torch.ones_like(y))
t_bwd = (time.perf_counter() - t0) / n_iter * 1000
print(f"  Full forward+backward: {t_bwd:.1f}ms")
