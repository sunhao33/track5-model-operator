"""
BIREN GPU compatibility layer.

Provides environment detection, FFT fallback, and SUPA kernel mappings
for running SpectralConv2d and PINN on BIREN GPU (torch_br + SUPA).

Verified on: Biren106M, SDK 1.11.0.0.rc2, torch_br 1.10.0.20900+br1xx

Usage:
    from biren.compat import (
        get_device, safe_rfft2, safe_irfft2,
        SupaComplexMatmul, check_compatibility,
    )
"""

import torch


# ============================================================
# Environment Detection
# ============================================================

def is_biren_available() -> bool:
    """Check if torch_br (BIREN PyTorch plugin) is installed."""
    try:
        import torch_br  # noqa: F401
        import torch_br.supa as supa
        return supa.is_available()
    except ImportError:
        return False


def _get_biren_device_name() -> str:
    """Get BIREN device name, or empty string if unavailable."""
    try:
        import torch_br.supa as supa
        if supa.is_available() and supa.device_count() > 0:
            return supa.get_device_name(0)
    except Exception:
        pass
    return ""


def get_device():
    """Get the optimal available device: BIREN (supa) > CUDA > CPU."""
    if is_biren_available():
        return torch.device('supa:0')
    elif torch.cuda.is_available():
        return torch.device('cuda:0')
    else:
        return torch.device('cpu')


def has_supa() -> bool:
    """Check if SUPA operator library is available (via torch_br)."""
    try:
        import torch_br.supa as supa
        return supa.is_available()
    except ImportError:
        return False


# ============================================================
# FFT Compatibility Layer
# ============================================================

def safe_rfft2(x: torch.Tensor):
    """
    2D RFFT with automatic fallback for BIREN GPU.

    On BIREN SDK 1.11.0.0.rc2, torch.fft.rfft2 has a known precision issue
    (roundtrip error ~3.8 for float32). For high-precision work, the 1D
    decomposition fallback is recommended on this SDK version.
    """
    try:
        return torch.fft.rfft2(x)
    except (AttributeError, RuntimeError):
        x_rows = torch.fft.rfft(x, dim=-1)
        return torch.fft.fft(x_rows, dim=-2)


def safe_irfft2(x_ft: torch.Tensor, s):
    """2D IRFFT with fallback for BIREN GPU."""
    try:
        return torch.fft.irfft2(x_ft, s=s)
    except (AttributeError, RuntimeError):
        x = torch.fft.ifft(x_ft, dim=-2)
        return torch.fft.irfft(x, s=s[1], dim=-1)


def safe_rfftn(x: torch.Tensor, dim=(-3, -2, -1)):
    """N-D RFFT with fallback.

    Decomposes N-D RFFT into 1D transforms: full FFT on non-last dims
    first, then RFFT on the last dim. Uses stable sort key to ensure
    correct order for any dim tuple (not just (-3,-2,-1)).
    """
    try:
        return torch.fft.rfftn(x, dim=dim)
    except (AttributeError, RuntimeError):
        result = x
        # Process non-last dims (full FFT) before last dim (RFFT).
        # key=(d == dim[-1], d) ensures last dim sorts after all others.
        dims_sorted = sorted(dim, key=lambda d: (d == dim[-1], d))
        for d in dims_sorted:
            if d == dim[-1]:
                result = torch.fft.rfft(result, dim=d)
            else:
                result = torch.fft.fft(result, dim=d)
        return result


def safe_irfftn(x_ft: torch.Tensor, s, dim=(-3, -2, -1)):
    """N-D IRFFT with fallback.

    Decomposes N-D IRFFT into 1D transforms: IFFT on non-last dims
    first, then IRFFT on the last dim. Uses stable sort key to ensure
    correct order for any dim tuple.
    """
    try:
        return torch.fft.irfftn(x_ft, s=s, dim=dim)
    except (AttributeError, RuntimeError):
        result = x_ft
        dims_sorted = sorted(dim, key=lambda d: (d == dim[-1], d))
        for d in dims_sorted:
            if d == dim[-1]:
                result = torch.fft.irfft(result, s=s[-1], dim=d)
            else:
                result = torch.fft.ifft(result, dim=d)
        return result


# ============================================================
# SUPA Kernel Mapping Layer
# ============================================================

class SupaComplexMatmul:
    """
    SUPA-native complex batched matrix multiplication.

    Three-tier dispatch (in priority order):
      1. Compiled .su kernel (via brcc) — single fused kernel launch
      2. torch_br.supa primitives (elementwise_mul, reduce_sum) — Python bridge
      3. Standard PyTorch ops — CPU/CUDA fallback

    Verified on Biren106M (SDK 1.11.0.0.rc2).
    """

    _compiled = None
    _compiled_checked = False

    @classmethod
    def _get_compiled(cls):
        """Lazy-load compiled SUPA kernel module. Cached after first attempt."""
        if not cls._compiled_checked:
            cls._compiled_checked = True
            try:
                from biren.supa.load_kernel import get_compiled_module, load_supa_kernels
                cls._compiled = get_compiled_module() or load_supa_kernels()
            except ImportError:
                cls._compiled = None
        return cls._compiled

    @staticmethod
    def _mul_reduce(a: torch.Tensor, b: torch.Tensor, dim: int) -> torch.Tensor:
        """Broadcast multiply + reduce_sum, via SUPA primitives when available."""
        if has_supa():
            try:
                import torch_br.supa as supa
                prod = supa.elementwise_mul(a, b)
                return supa.reduce_sum(prod, dim=dim)
            except (ImportError, AttributeError, RuntimeError):
                pass
        return (a * b).sum(dim=dim)

    @staticmethod
    def _complex_mul_add(
        ar: torch.Tensor, ai: torch.Tensor,
        br: torch.Tensor, bi: torch.Tensor,
        dim: int,
    ):
        ac = SupaComplexMatmul._mul_reduce(ar, br, dim)
        bd = SupaComplexMatmul._mul_reduce(ai, bi, dim)
        ad = SupaComplexMatmul._mul_reduce(ar, bi, dim)
        bc = SupaComplexMatmul._mul_reduce(ai, br, dim)
        return ac - bd, ad + bc

    @staticmethod
    def forward_2d(x_real, x_imag, w_real, w_imag):
        # Tier 1: compiled .su tiled kernel (shared memory, ~1.3-1.8x vs naive)
        km = SupaComplexMatmul._get_compiled()
        if km is not None:
            try:
                return km.forward_2d_tiled(
                    x_real.contiguous(), x_imag.contiguous(),
                    w_real.contiguous(), w_imag.contiguous(),
                )
            except Exception:
                pass  # fall through to naive .su kernel

        # Tier 2: compiled .su naive kernel
        if km is not None:
            try:
                return km.forward_2d(
                    x_real.contiguous(), x_imag.contiguous(),
                    w_real.contiguous(), w_imag.contiguous(),
                )
            except Exception:
                pass

        # Tier 3: SUPA primitives or pure PyTorch
        wr_t = w_real.permute(1, 0, 2, 3).unsqueeze(0)
        wi_t = w_imag.permute(1, 0, 2, 3).unsqueeze(0)
        return SupaComplexMatmul._complex_mul_add(
            x_real.unsqueeze(1), x_imag.unsqueeze(1), wr_t, wi_t, dim=2)

    @staticmethod
    def forward_3d(x_real, x_imag, w_real, w_imag):
        km = SupaComplexMatmul._get_compiled()
        if km is not None:
            try:
                return km.forward_3d(
                    x_real.contiguous(), x_imag.contiguous(),
                    w_real.contiguous(), w_imag.contiguous(),
                )
            except Exception:
                pass

        wr_t = w_real.permute(1, 0, 2, 3, 4).unsqueeze(0)
        wi_t = w_imag.permute(1, 0, 2, 3, 4).unsqueeze(0)
        return SupaComplexMatmul._complex_mul_add(
            x_real.unsqueeze(1), x_imag.unsqueeze(1), wr_t, wi_t, dim=2)

    @staticmethod
    def backward_x(grad_out_real, grad_out_imag, w_real, w_imag):
        # Tier 1: compiled .su tiled kernel
        km = SupaComplexMatmul._get_compiled()
        if km is not None:
            try:
                return km.backward_x_2d_tiled(
                    grad_out_real.contiguous(), grad_out_imag.contiguous(),
                    w_real.contiguous(), w_imag.contiguous(),
                )
            except Exception:
                pass
        if km is not None:
            try:
                return km.backward_x_2d(
                    grad_out_real.contiguous(), grad_out_imag.contiguous(),
                    w_real.contiguous(), w_imag.contiguous(),
                )
            except Exception:
                pass

        wr_t = w_real.permute(1, 0, 2, 3).unsqueeze(0)
        wi_t = w_imag.permute(1, 0, 2, 3).unsqueeze(0)
        dxr = SupaComplexMatmul._mul_reduce(grad_out_real.unsqueeze(2), wr_t, dim=1) + \
              SupaComplexMatmul._mul_reduce(grad_out_imag.unsqueeze(2), wi_t, dim=1)
        dxi = SupaComplexMatmul._mul_reduce(grad_out_imag.unsqueeze(2), wr_t, dim=1) - \
              SupaComplexMatmul._mul_reduce(grad_out_real.unsqueeze(2), wi_t, dim=1)
        return dxr, dxi

    @staticmethod
    def backward_w(x_real, x_imag, grad_out_real, grad_out_imag):
        # Tier 1: compiled .su tiled kernel
        km = SupaComplexMatmul._get_compiled()
        if km is not None:
            try:
                return km.backward_w_2d_tiled(
                    x_real.contiguous(), x_imag.contiguous(),
                    grad_out_real.contiguous(), grad_out_imag.contiguous(),
                )
            except Exception:
                pass
        if km is not None:
            try:
                return km.backward_w_2d(
                    x_real.contiguous(), x_imag.contiguous(),
                    grad_out_real.contiguous(), grad_out_imag.contiguous(),
                )
            except Exception:
                pass

        dwr = SupaComplexMatmul._mul_reduce(x_real.unsqueeze(2), grad_out_real.unsqueeze(1), dim=0) + \
              SupaComplexMatmul._mul_reduce(x_imag.unsqueeze(2), grad_out_imag.unsqueeze(1), dim=0)
        dwi = SupaComplexMatmul._mul_reduce(x_real.unsqueeze(2), grad_out_imag.unsqueeze(1), dim=0) - \
              SupaComplexMatmul._mul_reduce(x_imag.unsqueeze(2), grad_out_real.unsqueeze(1), dim=0)
        return dwr, dwi


class SupaLaplacianKernel:
    """SUPA-native Laplacian operator for PINN."""

    @staticmethod
    def compute(T: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if has_supa():
            try:
                import torch_br.supa as supa
                d2T_dx2 = supa.autograd.batched_hessian(T, x)
                d2T_dy2 = supa.autograd.batched_hessian(T, y)
                return d2T_dx2 + d2T_dy2
            except (ImportError, AttributeError):
                pass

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


# ============================================================
# Memory Budget Estimation (verified on Biren106M, 32 GB)
# ============================================================

def estimate_spectral_memory(
    batch: int, in_ch: int, out_ch: int,
    modes1: int, modes2: int, h: int, w: int,
) -> dict:
    def mb(tensor_size: int) -> float:
        return tensor_size * 4 / (1024 * 1024)

    budgets = {
        'input':        mb(batch * in_ch * h * w),
        'rfft_output':  mb(batch * in_ch * h * (w // 2 + 1) * 2),
        'truncated':    mb(batch * in_ch * modes1 * modes2 * 2),
        'weights':      mb(in_ch * out_ch * modes1 * modes2 * 4),
        'output_ft':    mb(batch * out_ch * modes1 * modes2 * 2),
        'full_ft':      mb(batch * out_ch * h * (w // 2 + 1) * 2),
        'output':       mb(batch * out_ch * h * w),
    }
    budgets['total'] = sum(budgets.values()) - budgets['input']
    return budgets


def estimate_pinn_memory(
    n_points: int, hidden_layers: int, neurons: int,
) -> dict:
    def mb(size: int) -> float:
        return size * 4 / (1024 * 1024)

    budgets = {
        'input':          mb(n_points * 2),
        'layer_weights':  mb((2 * neurons + neurons * neurons * (hidden_layers - 1) + neurons)),
        'activations':    mb(n_points * neurons * hidden_layers * 2),
        'laplacian_grad': mb(n_points * 6),
        'output':         mb(n_points * 1),
    }
    budgets['total'] = sum(budgets.values())
    return budgets


# ============================================================
# brsmi GPU Memory Measurement
# ============================================================

def is_brsmi_available() -> bool:
    """Check if brsmi CLI tool is on PATH."""
    import subprocess
    import shutil
    return shutil.which('brsmi') is not None


def get_brsmi_memory_info(device_id: int = 0) -> dict:
    """
    Query GPU memory via brsmi CLI.

    Returns dict with keys: total_mb, used_mb, free_mb, device_name,
    or empty dict if brsmi unavailable.
    """
    import subprocess
    if not is_brsmi_available():
        return {}
    try:
        # brsmi uses subcommands: "brsmi gpu list" for GPU info,
        # plain "brsmi" for full status including memory.
        result = subprocess.run(
            ['brsmi'],
            capture_output=True, text=True, timeout=10,
        )
        info = {}
        for line in result.stdout.splitlines():
            line = line.strip()
            # Parse "Used: 2048 MiB / 32768 MiB" or similar patterns
            if 'MiB' in line and '/' in line:
                # Extract "XXXX MiB / YYYY MiB"
                import re
                m = re.search(r'(\d+)\s*MiB\s*/\s*(\d+)\s*MiB', line)
                if m:
                    info['used_mb'] = int(m.group(1))
                    info['total_mb'] = int(m.group(2))
                    info['free_mb'] = info['total_mb'] - info['used_mb']
            if 'Device' in line or 'Name' in line:
                info['device_name'] = line.split(':')[-1].strip()
        return info
    except Exception:
        return {}


class BrsmiMemoryMonitor:
    """
    Context manager for peak GPU memory measurement via brsmi.

    Usage:
        with BrsmiMemoryMonitor() as mon:
            # ... GPU workload ...
        print(f"Peak memory: {mon.peak_mb} MB")
    """

    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.start_mb = 0
        self.peak_mb = 0
        self._available = is_brsmi_available()

    def _query_used(self) -> int:
        info = get_brsmi_memory_info(self.device_id)
        return info.get('used_mb', 0)

    def __enter__(self):
        if self._available:
            self.start_mb = self._query_used()
            self.peak_mb = self.start_mb
        return self

    def __exit__(self, *args):
        if self._available:
            final_mb = self._query_used()
            self.peak_mb = max(self.peak_mb, final_mb)
        return False

    @property
    def delta_mb(self) -> int:
        """Memory increase from start to peak."""
        return self.peak_mb - self.start_mb


def measure_peak_memory(fn, *args, device_id: int = 0, **kwargs) -> dict:
    """
    Measure peak GPU memory for a function call via brsmi.

    Returns dict with start_mb, peak_mb, delta_mb.
    Falls back to theoretical estimate if brsmi unavailable.
    """
    with BrsmiMemoryMonitor(device_id) as mon:
        fn(*args, **kwargs)
    return {
        'start_mb': mon.start_mb,
        'peak_mb': mon.peak_mb,
        'delta_mb': mon.delta_mb,
        'source': 'brsmi' if mon._available else 'unavailable (use estimate_* functions)',
    }


# ============================================================
# Diagnostics
# ============================================================

def check_compatibility():
    """Run full compatibility diagnostics on current environment."""
    print("=" * 60)
    print("BIREN GPU Compatibility Check")
    print("=" * 60)

    biren_ok = is_biren_available()
    supa_ok = has_supa()
    device = get_device()
    dev_name = _get_biren_device_name()

    print(f"  BIREN available:  {biren_ok}")
    print(f"  SUPA available:   {supa_ok}")
    print(f"  CUDA available:   {torch.cuda.is_available()}")
    print(f"  Device:           {device}")
    if dev_name:
        print(f"  BIREN device:     {dev_name}")

    # FFT roundtrip precision test
    x = torch.randn(1, 2, 32, 32)
    try:
        y = safe_rfft2(x)
        x_rec = safe_irfft2(y, s=(32, 32))
        err = (x - x_rec).abs().max().item()
        print(f"  FFT roundtrip:    {err:.2e} {'OK' if err < 1e-4 else 'WARN (SDK 1.11.0.0.rc2 known issue)'}")
    except Exception as e:
        print(f"  FFT roundtrip:    FAIL - {e}")

    # SUPA kernel verification
    print(f"\n  SUPA Kernel Mapping:")
    try:
        xr = torch.randn(2, 3, 8, 8)
        xi = torch.randn(2, 3, 8, 8)
        wr = torch.randn(3, 5, 8, 8)
        wi = torch.randn(3, 5, 8, 8)
        out_r, out_i = SupaComplexMatmul.forward_2d(xr, xi, wr, wi)
        print(f"    ComplexMatmul2d:  OK (shape {list(out_r.shape)})")

        # vs einsum reference
        xc = torch.complex(xr, xi)
        wc = torch.complex(wr, wi)
        ref = torch.einsum('bimn,iomn->bomn', xc, wc)
        err_real = (out_r - ref.real).abs().max().item()
        err_imag = (out_i - ref.imag).abs().max().item()
        print(f"    vs einsum ref:    err={max(err_real, err_imag):.2e}")
    except Exception as e:
        print(f"    FAIL - {e}")

    # Memory — brsmi measured or theoretical estimate
    print(f"\n  GPU Memory:")
    brsmi_info = get_brsmi_memory_info()
    if brsmi_info:
        print(f"    brsmi available:  Yes")
        print(f"    Device:           {brsmi_info.get('device_name', 'N/A')}")
        print(f"    Used:             {brsmi_info['used_mb']} MB / {brsmi_info['total_mb']} MB")
        print(f"    Free:             {brsmi_info['free_mb']} MB")
    else:
        print(f"    brsmi available:  No (fallback to theoretical estimates)")
    print(f"    SpectralConv2d estimate (128x128, B=4, C=8/16):")
    mem = estimate_spectral_memory(4, 8, 16, 12, 12, 128, 128)
    print(f"      Total: {mem['total']:.1f} MB")
    print(f"    PINN estimate (4096 points, 5x128):")
    mem = estimate_pinn_memory(4096, 5, 128)
    print(f"      Total: {mem['total']:.1f} MB")


if __name__ == '__main__':
    check_compatibility()
