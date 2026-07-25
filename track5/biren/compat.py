"""
BIREN GPU compatibility layer.

Provides environment detection and FFT fallback for running
SpectralConv2d and PINN on walling BIREN GPU (br_pytorch + SUPA).

Usage:
    from biren.compat import get_device, safe_rfft2, safe_irfft2
"""

import torch


def is_biren_available() -> bool:
    """Check if running on BIREN GPU environment."""
    try:
        import br_pytorch  # noqa: F401
        return True
    except ImportError:
        return False


def get_device():
    """Get the optimal available device: BIREN > CUDA > CPU."""
    if is_biren_available():
        return torch.device('biren:0')
    elif torch.cuda.is_available():
        return torch.device('cuda:0')
    else:
        return torch.device('cpu')


def safe_rfft2(x: torch.Tensor):
    """
    2D RFFT with automatic fallback for SUPA.
    Decomposes RFFT2 into: RFFT(rows) -> FFT(cols).
    """
    try:
        return torch.fft.rfft2(x)
    except (AttributeError, RuntimeError):
        x_rows = torch.fft.rfft(x, dim=-1)
        return torch.fft.fft(x_rows, dim=-2)


def safe_irfft2(x_ft: torch.Tensor, s):
    """
    2D IRFFT with automatic fallback for SUPA.
    Decomposes IRFFT2 into: IFFT(cols) -> IRFFT(rows).
    """
    try:
        return torch.fft.irfft2(x_ft, s=s)
    except (AttributeError, RuntimeError):
        x = torch.fft.ifft(x_ft, dim=-2)
        return torch.fft.irfft(x, s=s[1], dim=-1)


def safe_rfftn(x: torch.Tensor, dim=(-3, -2, -1)):
    """N-D RFFT with automatic fallback."""
    try:
        return torch.fft.rfftn(x, dim=dim)
    except (AttributeError, RuntimeError):
        result = x
        for d in sorted(dim, reverse=True):
            if d == dim[-1]:
                result = torch.fft.rfft(result, dim=d)
            else:
                result = torch.fft.fft(result, dim=d)
        return result


def safe_irfftn(x_ft: torch.Tensor, s, dim=(-3, -2, -1)):
    """N-D IRFFT with automatic fallback."""
    try:
        return torch.fft.irfftn(x_ft, s=s, dim=dim)
    except (AttributeError, RuntimeError):
        result = x_ft
        for d in sorted(dim, reverse=True):
            if d == dim[-1]:
                result = torch.fft.irfft(result, s=s[1], dim=d)
            else:
                result = torch.fft.ifft(result, dim=d)
        return result


def check_compatibility():
    """Run compatibility diagnostics."""
    print("BIREN GPU Compatibility Check")
    print(f"  BIREN available: {is_biren_available()}")
    print(f"  CUDA available:  {torch.cuda.is_available()}")
    print(f"  Device:          {get_device()}")

    # Test FFT compatibility
    x = torch.randn(1, 2, 32, 32)
    try:
        y = safe_rfft2(x)
        x_rec = safe_irfft2(y, s=(32, 32))
        err = (x - x_rec).abs().max().item()
        print(f"  FFT roundtrip error: {err:.2e}")
        print(f"  FFT: OK" if err < 1e-4 else f"  FFT: WARN (high error)")
    except Exception as e:
        print(f"  FFT: FAIL - {e}")


if __name__ == '__main__':
    check_compatibility()
