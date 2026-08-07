"""
SUPA kernel loader — compiles .su source via brcc and exposes kernels to Python.

The compiled SUPA kernels replace the Python-bridge elementwise_mul/reduce_sum
path with a single fused kernel launch, eliminating intermediate allocations.

Usage:
    from biren.supa.load_kernel import load_supa_kernels, SupaKernelModule

    kernels = load_supa_kernels()          # compile + load
    kernels.forward_2d(xr, xi, wr, wi)     # call SUPA kernel directly

Or transparently via SupaComplexMatmul (compat.py):
    SupaComplexMatmul.forward_2d(xr, xi, wr, wi)
    # → tries compiled .su kernel first, falls back to Python-bridge primitives
"""

import os as _os
import subprocess as _subprocess
import ctypes as _ctypes
import torch


# ============================================================
# Kernel source path resolution
# ============================================================

def _get_kernel_dir():
    """Absolute path to the supa/ directory containing .su source files."""
    return _os.path.dirname(_os.path.abspath(__file__))


def _get_kernel_source():
    """Path to complex_matmul.su."""
    return _os.path.join(_get_kernel_dir(), 'complex_matmul.su')


def _get_compiled_lib():
    """Path where the compiled .so will be placed."""
    return _os.path.join(_get_kernel_dir(), 'libcomplex_matmul_supa.so')


# ============================================================
# brcc detection
# ============================================================

def find_brcc() -> str | None:
    """Locate the brcc (BIREN compiler) binary on PATH or SDK tree."""
    import shutil
    brcc = shutil.which('brcc')
    if brcc:
        return brcc

    # Search common SDK install locations
    candidates = [
        '/usr/local/birensupa/sdk',
        '/opt/birensupa/sdk',
        '/opt/biren',
    ]
    for base in candidates:
        if not _os.path.isdir(base):
            continue
        try:
            versions = sorted(
                [d for d in _os.listdir(base) if d[0].isdigit()],
                reverse=True,
            )
            for ver in versions:
                # brcc may be at sdk/<ver>/brcc/bin/brcc
                for sub in ['brcc/bin/brcc', 'bin/brcc']:
                    brcc_path = _os.path.join(base, ver, sub)
                    if _os.path.isfile(brcc_path):
                        return brcc_path
        except (OSError, PermissionError):
            continue
    return None


def _find_supa_path() -> str | None:
    """Locate SUPA SDK root (containing lib/libsupadevice.*.bc)."""
    # Check SUPA_PATH env var first
    env_path = _os.environ.get('SUPA_PATH')
    if env_path and _os.path.isdir(env_path):
        return env_path

    # Search alongside brcc
    brcc = find_brcc()
    if brcc:
        # brcc is at sdk/<ver>/brcc/bin/brcc → supa is at sdk/<ver>/supa
        sdk_ver = _os.path.dirname(_os.path.dirname(_os.path.dirname(brcc)))
        supa_path = _os.path.join(sdk_ver, 'supa')
        if _os.path.isdir(supa_path):
            return supa_path

    # Fallback search
    for base in ['/usr/local/birensupa/sdk', '/opt/birensupa/sdk']:
        if not _os.path.isdir(base):
            continue
        try:
            versions = sorted(
                [d for d in _os.listdir(base) if d[0].isdigit()],
                reverse=True,
            )
            for ver in versions:
                supa_path = _os.path.join(base, ver, 'supa')
                if _os.path.isdir(supa_path):
                    return supa_path
        except (OSError, PermissionError):
            continue
    return None


def is_brcc_available() -> bool:
    return find_brcc() is not None


# ============================================================
# Compilation
# ============================================================

def compile_supa_kernel(source_path: str = None, output_path: str = None,
                       force_recompile: bool = False) -> str:
    """
    Compile complex_matmul.su → .so via brcc.

    Returns path to the compiled shared library.
    Raises RuntimeError if brcc is not found or compilation fails.
    """
    brcc = find_brcc()
    if not brcc:
        raise RuntimeError(
            "brcc (BIREN compiler) not found. "
            "Install BIREN SDK or set PATH to include brcc."
        )

    source = source_path or _get_kernel_source()
    output = output_path or _get_compiled_lib()

    if not force_recompile and _os.path.isfile(output):
        return output

    if not _os.path.isfile(source):
        raise FileNotFoundError(f"SUPA kernel source not found: {source}")

    # Build brcc environment with SUPA_PATH
    env = _os.environ.copy()
    supa_path = _find_supa_path()
    if supa_path:
        env['SUPA_PATH'] = supa_path

    # Step 1: Compile .su → .o (with -fPIC for shared library)
    obj_file = source + '.o'
    compile_cmd = [brcc, '-fPIC', '-c', '-O2', '-o', obj_file, source]
    result = _subprocess.run(
        compile_cmd, capture_output=True, text=True,
        cwd=_get_kernel_dir(), env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"brcc compilation failed:\n"
            f"  command: {' '.join(compile_cmd)}\n"
            f"  stderr:  {result.stderr.strip()}"
        )

    # Step 2: Link .o → .so (with --supa-link for GPU offload bundles)
    link_cmd = [brcc, '-fPIC', '-shared', '--supa-link', '-o', output, obj_file]
    result = _subprocess.run(
        link_cmd, capture_output=True, text=True,
        cwd=_get_kernel_dir(), env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"brcc linking failed:\n"
            f"  command: {' '.join(link_cmd)}\n"
            f"  stderr:  {result.stderr.strip()}"
        )

    # Clean up intermediate .o
    try:
        _os.remove(obj_file)
    except OSError:
        pass

    return output


# ============================================================
# Kernel wrapper — launches compiled SUPA kernels via ctypes
# ============================================================

class SupaKernelModule:
    """
    Wrapper around a compiled SUPA .so.

    Provides Python-callable methods that:
      1. Validate tensor shapes / devices
      2. Launch the SUPA kernel with correct grid/block dimensions
      3. Synchronize and return output tensors
    """

    BLOCK_SIZE = 256

    def __init__(self, lib_path: str):
        self._lib = _ctypes.CDLL(lib_path)
        self._lib_path = lib_path

    # ---- Grid helpers ----

    @staticmethod
    def _grid_dim(total: int, block: int = 256) -> int:
        return (total + block - 1) // block

    @staticmethod
    def _check_contiguous(*tensors):
        for t in tensors:
            if not t.is_contiguous():
                raise ValueError(
                    f"SUPA kernel requires contiguous tensors, "
                    f"got shape={list(t.shape)} stride={list(t.stride())}"
                )

    # ---- 2D Forward (tiled) ----

    def forward_2d_tiled(self, x_real, x_imag, w_real, w_imag):
        """
        Tiled forward — out[b,o,m,n] = sum_i x[b,i,m,n] * w[i,o,m,n]
        Uses shared memory to eliminate redundant w reads across threads
        sharing the same (m,n) position.
        """
        self._check_contiguous(x_real, x_imag, w_real, w_imag)
        B, C_in, M, N = x_real.shape
        C_out = w_real.shape[1]

        out_real = torch.empty(B, C_out, M, N, dtype=torch.float32,
                               device=x_real.device)
        out_imag = torch.empty_like(out_real)

        total = B * C_out * M * N
        grid = self._grid_dim(total)
        block = self.BLOCK_SIZE

        # Fall back to naive if tiled symbol not found (older .su without tiled)
        try:
            self._lib.complex_matmul_2d_forward_tiled(
                _ctypes.c_void_p(out_real.data_ptr()),
                _ctypes.c_void_p(out_imag.data_ptr()),
                _ctypes.c_void_p(x_real.data_ptr()),
                _ctypes.c_void_p(x_imag.data_ptr()),
                _ctypes.c_void_p(w_real.data_ptr()),
                _ctypes.c_void_p(w_imag.data_ptr()),
                _ctypes.c_int(B), _ctypes.c_int(C_in), _ctypes.c_int(C_out),
                _ctypes.c_int(M), _ctypes.c_int(N),
                block=(block, 1, 1), grid=(grid, 1, 1),
            )
        except AttributeError:
            return self.forward_2d(x_real, x_imag, w_real, w_imag)

        return out_real, out_imag

    # ---- 2D Forward (naive) ----

    def forward_2d(self, x_real, x_imag, w_real, w_imag):
        """
        out[b,o,m,n] = sum_i x[b,i,m,n] * w[i,o,m,n]
        """
        self._check_contiguous(x_real, x_imag, w_real, w_imag)
        B, C_in, M, N = x_real.shape
        C_out = w_real.shape[1]

        out_real = torch.empty(B, C_out, M, N, dtype=torch.float32,
                               device=x_real.device)
        out_imag = torch.empty_like(out_real)

        total = B * C_out * M * N
        grid = self._grid_dim(total)
        block = self.BLOCK_SIZE

        self._lib.complex_matmul_2d_forward(
            _ctypes.c_void_p(out_real.data_ptr()),
            _ctypes.c_void_p(out_imag.data_ptr()),
            _ctypes.c_void_p(x_real.data_ptr()),
            _ctypes.c_void_p(x_imag.data_ptr()),
            _ctypes.c_void_p(w_real.data_ptr()),
            _ctypes.c_void_p(w_imag.data_ptr()),
            _ctypes.c_int(B), _ctypes.c_int(C_in), _ctypes.c_int(C_out),
            _ctypes.c_int(M), _ctypes.c_int(N),
            block=(block, 1, 1), grid=(grid, 1, 1),
        )
        return out_real, out_imag

    # ---- 2D Backward x (tiled) ----

    def backward_x_2d_tiled(self, grad_out_real, grad_out_imag, w_real, w_imag):
        """
        Tiled backward_x — dx[b,i,m,n] = sum_o go[b,o,m,n] * conj(w[i,o,m,n])
        Tiles over C_out with shared memory w cache.
        """
        self._check_contiguous(grad_out_real, grad_out_imag, w_real, w_imag)
        B, C_out, M, N = grad_out_real.shape
        C_in = w_real.shape[0]

        dx_real = torch.empty(B, C_in, M, N, dtype=torch.float32,
                              device=grad_out_real.device)
        dx_imag = torch.empty_like(dx_real)

        total = B * C_in * M * N
        grid = self._grid_dim(total)
        block = self.BLOCK_SIZE

        try:
            self._lib.complex_matmul_2d_backward_x_tiled(
                _ctypes.c_void_p(dx_real.data_ptr()),
                _ctypes.c_void_p(dx_imag.data_ptr()),
                _ctypes.c_void_p(grad_out_real.data_ptr()),
                _ctypes.c_void_p(grad_out_imag.data_ptr()),
                _ctypes.c_void_p(w_real.data_ptr()),
                _ctypes.c_void_p(w_imag.data_ptr()),
                _ctypes.c_int(B), _ctypes.c_int(C_in), _ctypes.c_int(C_out),
                _ctypes.c_int(M), _ctypes.c_int(N),
                block=(block, 1, 1), grid=(grid, 1, 1),
            )
        except AttributeError:
            return self.backward_x_2d(grad_out_real, grad_out_imag, w_real, w_imag)

        return dx_real, dx_imag

    # ---- 2D Backward x (naive) ----

    def backward_x_2d(self, grad_out_real, grad_out_imag, w_real, w_imag):
        self._check_contiguous(grad_out_real, grad_out_imag, w_real, w_imag)
        B, C_out, M, N = grad_out_real.shape
        C_in = w_real.shape[0]

        dx_real = torch.empty(B, C_in, M, N, dtype=torch.float32,
                              device=grad_out_real.device)
        dx_imag = torch.empty_like(dx_real)

        total = B * C_in * M * N
        grid = self._grid_dim(total)
        block = self.BLOCK_SIZE

        self._lib.complex_matmul_2d_backward_x(
            _ctypes.c_void_p(dx_real.data_ptr()),
            _ctypes.c_void_p(dx_imag.data_ptr()),
            _ctypes.c_void_p(grad_out_real.data_ptr()),
            _ctypes.c_void_p(grad_out_imag.data_ptr()),
            _ctypes.c_void_p(w_real.data_ptr()),
            _ctypes.c_void_p(w_imag.data_ptr()),
            _ctypes.c_int(B), _ctypes.c_int(C_in), _ctypes.c_int(C_out),
            _ctypes.c_int(M), _ctypes.c_int(N),
            block=(block, 1, 1), grid=(grid, 1, 1),
        )
        return dx_real, dx_imag

    # ---- 2D Backward w (tiled) ----

    def backward_w_2d_tiled(self, x_real, x_imag, grad_out_real, grad_out_imag):
        """
        Tiled backward_w — dw[i,o,m,n] = sum_b conj(x[b,i,m,n]) * go[b,o,m,n]
        Tiles over B with shared memory x/go cache.
        """
        self._check_contiguous(x_real, x_imag, grad_out_real, grad_out_imag)
        B, C_in, M, N = x_real.shape
        C_out = grad_out_real.shape[1]

        dw_real = torch.empty(C_in, C_out, M, N, dtype=torch.float32,
                              device=x_real.device)
        dw_imag = torch.empty_like(dw_real)

        total = C_in * C_out * M * N
        grid = self._grid_dim(total)
        block = self.BLOCK_SIZE

        try:
            self._lib.complex_matmul_2d_backward_w_tiled(
                _ctypes.c_void_p(dw_real.data_ptr()),
                _ctypes.c_void_p(dw_imag.data_ptr()),
                _ctypes.c_void_p(x_real.data_ptr()),
                _ctypes.c_void_p(x_imag.data_ptr()),
                _ctypes.c_void_p(grad_out_real.data_ptr()),
                _ctypes.c_void_p(grad_out_imag.data_ptr()),
                _ctypes.c_int(B), _ctypes.c_int(C_in), _ctypes.c_int(C_out),
                _ctypes.c_int(M), _ctypes.c_int(N),
                block=(block, 1, 1), grid=(grid, 1, 1),
            )
        except AttributeError:
            return self.backward_w_2d(x_real, x_imag, grad_out_real, grad_out_imag)

        return dw_real, dw_imag

    # ---- 2D Backward w (naive) ----

    def backward_w_2d(self, x_real, x_imag, grad_out_real, grad_out_imag):
        self._check_contiguous(x_real, x_imag, grad_out_real, grad_out_imag)
        B, C_in, M, N = x_real.shape
        C_out = grad_out_real.shape[1]

        dw_real = torch.empty(C_in, C_out, M, N, dtype=torch.float32,
                              device=x_real.device)
        dw_imag = torch.empty_like(dw_real)

        total = C_in * C_out * M * N
        grid = self._grid_dim(total)
        block = self.BLOCK_SIZE

        self._lib.complex_matmul_2d_backward_w(
            _ctypes.c_void_p(dw_real.data_ptr()),
            _ctypes.c_void_p(dw_imag.data_ptr()),
            _ctypes.c_void_p(x_real.data_ptr()),
            _ctypes.c_void_p(x_imag.data_ptr()),
            _ctypes.c_void_p(grad_out_real.data_ptr()),
            _ctypes.c_void_p(grad_out_imag.data_ptr()),
            _ctypes.c_int(B), _ctypes.c_int(C_in), _ctypes.c_int(C_out),
            _ctypes.c_int(M), _ctypes.c_int(N),
            block=(block, 1, 1), grid=(grid, 1, 1),
        )
        return dw_real, dw_imag

    # ---- 3D Forward ----

    def forward_3d(self, x_real, x_imag, w_real, w_imag):
        self._check_contiguous(x_real, x_imag, w_real, w_imag)
        B, C_in, M1, M2, M3 = x_real.shape
        C_out = w_real.shape[1]

        out_real = torch.empty(B, C_out, M1, M2, M3, dtype=torch.float32,
                               device=x_real.device)
        out_imag = torch.empty_like(out_real)

        total = B * C_out * M1 * M2 * M3
        grid = self._grid_dim(total)
        block = self.BLOCK_SIZE

        self._lib.complex_matmul_3d_forward(
            _ctypes.c_void_p(out_real.data_ptr()),
            _ctypes.c_void_p(out_imag.data_ptr()),
            _ctypes.c_void_p(x_real.data_ptr()),
            _ctypes.c_void_p(x_imag.data_ptr()),
            _ctypes.c_void_p(w_real.data_ptr()),
            _ctypes.c_void_p(w_imag.data_ptr()),
            _ctypes.c_int(B), _ctypes.c_int(C_in), _ctypes.c_int(C_out),
            _ctypes.c_int(M1), _ctypes.c_int(M2), _ctypes.c_int(M3),
            block=(block, 1, 1), grid=(grid, 1, 1),
        )
        return out_real, out_imag

    # ---- 3D Backward x ----

    def backward_x_3d(self, grad_out_real, grad_out_imag, w_real, w_imag):
        self._check_contiguous(grad_out_real, grad_out_imag, w_real, w_imag)
        B, C_out, M1, M2, M3 = grad_out_real.shape
        C_in = w_real.shape[0]

        dx_real = torch.empty(B, C_in, M1, M2, M3, dtype=torch.float32,
                              device=grad_out_real.device)
        dx_imag = torch.empty_like(dx_real)

        total = B * C_in * M1 * M2 * M3
        grid = self._grid_dim(total)
        block = self.BLOCK_SIZE

        self._lib.complex_matmul_3d_backward_x(
            _ctypes.c_void_p(dx_real.data_ptr()),
            _ctypes.c_void_p(dx_imag.data_ptr()),
            _ctypes.c_void_p(grad_out_real.data_ptr()),
            _ctypes.c_void_p(grad_out_imag.data_ptr()),
            _ctypes.c_void_p(w_real.data_ptr()),
            _ctypes.c_void_p(w_imag.data_ptr()),
            _ctypes.c_int(B), _ctypes.c_int(C_in), _ctypes.c_int(C_out),
            _ctypes.c_int(M1), _ctypes.c_int(M2), _ctypes.c_int(M3),
            block=(block, 1, 1), grid=(grid, 1, 1),
        )
        return dx_real, dx_imag

    # ---- 3D Backward w ----

    def backward_w_3d(self, x_real, x_imag, grad_out_real, grad_out_imag):
        self._check_contiguous(x_real, x_imag, grad_out_real, grad_out_imag)
        B, C_in, M1, M2, M3 = x_real.shape
        C_out = grad_out_real.shape[1]

        dw_real = torch.empty(C_in, C_out, M1, M2, M3, dtype=torch.float32,
                              device=x_real.device)
        dw_imag = torch.empty_like(dw_real)

        total = C_in * C_out * M1 * M2 * M3
        grid = self._grid_dim(total)
        block = self.BLOCK_SIZE

        self._lib.complex_matmul_3d_backward_w(
            _ctypes.c_void_p(dw_real.data_ptr()),
            _ctypes.c_void_p(dw_imag.data_ptr()),
            _ctypes.c_void_p(x_real.data_ptr()),
            _ctypes.c_void_p(x_imag.data_ptr()),
            _ctypes.c_void_p(grad_out_real.data_ptr()),
            _ctypes.c_void_p(grad_out_imag.data_ptr()),
            _ctypes.c_int(B), _ctypes.c_int(C_in), _ctypes.c_int(C_out),
            _ctypes.c_int(M1), _ctypes.c_int(M2), _ctypes.c_int(M3),
            block=(block, 1, 1), grid=(grid, 1, 1),
        )
        return dw_real, dw_imag

    def __repr__(self) -> str:
        return f"SupaKernelModule({self._lib_path!r})"


# ============================================================
# Top-level loader with caching
# ============================================================

_compiled_module: SupaKernelModule | None = None
_load_attempted: bool = False


def load_supa_kernels(force_recompile: bool = False) -> SupaKernelModule | None:
    """
    Compile (if needed) and load the SUPA complex_matmul kernels.

    Returns a SupaKernelModule on success, or None if brcc is unavailable
    or compilation fails. Results are cached — call with force_recompile=True
    to rebuild.

    The caller should check the return value and fall back to the Python-bridge
    SUPA primitives (SupaComplexMatmul) if None is returned.
    """
    global _compiled_module, _load_attempted

    if _compiled_module is not None and not force_recompile:
        return _compiled_module

    if _load_attempted and not force_recompile:
        return _compiled_module
    _load_attempted = True

    lib_path = _get_compiled_lib()

    # Try to use a pre-compiled .so if it exists
    if _os.path.isfile(lib_path) and not force_recompile:
        try:
            _compiled_module = SupaKernelModule(lib_path)
            return _compiled_module
        except OSError:
            pass  # .so exists but can't be loaded — recompile

    # Compile from source
    if not is_brcc_available():
        return None

    try:
        lib_path = compile_supa_kernel(force_recompile=force_recompile)
        _compiled_module = SupaKernelModule(lib_path)
        return _compiled_module
    except (RuntimeError, FileNotFoundError, OSError):
        return None


def get_compiled_module() -> SupaKernelModule | None:
    """Return the cached module without recompiling. None if not loaded."""
    return _compiled_module


# ============================================================
# smoketest
# ============================================================

def _smoketest():
    """Verify compiled SUPA kernels vs einsum reference (CPU-only check)."""
    kernels = load_supa_kernels()
    if kernels is None:
        print("SUPA kernels not available (brcc not found) — skipping smoketest")
        return

    torch.manual_seed(42)
    B, C_in, C_out, M, N = 2, 3, 5, 8, 8
    xr = torch.randn(B, C_in, M, N)
    xi = torch.randn(B, C_in, M, N)
    wr = torch.randn(C_in, C_out, M, N)
    wi = torch.randn(C_in, C_out, M, N)

    sup_r, sup_i = kernels.forward_2d(xr, xi, wr, wi)

    xc = torch.complex(xr, xi)
    wc = torch.complex(wr, wi)
    ref = torch.einsum('bimn,iomn->bomn', xc, wc)

    err = max(
        (sup_r - ref.real).abs().max().item(),
        (sup_i - ref.imag).abs().max().item(),
    )
    print(f"SUPA kernel forward_2d vs einsum: max error = {err:.2e}")
    assert err < 1e-5, f"SUPA kernel accuracy check failed: {err:.2e}"


if __name__ == '__main__':
    _smoketest()
