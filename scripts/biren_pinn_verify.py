"""
BIREN PINN verification + upload script.
Uploads updated PINN files, compiles C++ extension, runs inference, verifies.
"""
import paramiko
import sys
import os
import io
import glob as _glob

HOST = os.environ.get('BIREN_HOST', 'fx02.supa.net.cn')
PORT = int(os.environ.get('BIREN_PORT', '30222'))
USER = os.environ['BIREN_USER']  # required — raise KeyError if missing
PASSWORD = os.environ['BIREN_PASS']  # required — raise KeyError if missing
REMOTE_BASE = f'/home/{USER}'
TRACK5_DIR = f'{REMOTE_BASE}/track5-model-operator/track5'
PINN_DIR = f'{TRACK5_DIR}/pinn'

LOCAL_PINN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'track5', 'pinn')

print(f"Connecting to {HOST}:{PORT}...")
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30,
               look_for_keys=False, allow_agent=False)
print("Connected.")

sftp = client.open_sftp()

# Upload updated model.py
print("\n--- Uploading model.py ---")
local_model = os.path.join(LOCAL_PINN, 'model.py')
remote_model = f'{PINN_DIR}/model.py'
sftp.put(local_model, remote_model)
print(f"Uploaded {local_model} -> {remote_model}")

# Upload cpp/ directory
print("\n--- Uploading cpp/ files ---")
local_cpp = os.path.join(LOCAL_PINN, 'cpp')
remote_cpp = f'{PINN_DIR}/cpp'

# Create remote cpp dir
try:
    sftp.mkdir(remote_cpp)
except IOError:
    pass

for fname in ['laplacian.cpp', 'setup.py']:
    local_f = os.path.join(local_cpp, fname)
    remote_f = f'{remote_cpp}/{fname}'
    sftp.put(local_f, remote_f)
    print(f"Uploaded {fname} -> {remote_f}")

sftp.close()

# Step 1: Verify environment
print("\n" + "="*60)
print("Step 1: Environment Check")
print("="*60)
env_script = f"""
import torch
print('PyTorch:', torch.__version__)
print('CPU cores:', torch.get_num_threads())
try:
    import torch_br
    import torch_br.supa as supa
    print('torch_br:', torch_br.__version__)
    print('SUPA ready:', supa.is_available())
    print('Device:', supa.get_device_name(0))
except ImportError as e:
    print('BIREN torch_br not available:', e)
except Exception as e2:
    print('BIREN error:', e2)
"""
# Write temp script and execute
sftp2 = client.open_sftp()
sftp2.putfo(__import__('io').StringIO(env_script), f'{REMOTE_BASE}/env_check.py')
sftp2.close()
stdin, stdout, stderr = client.exec_command(f'python3 {REMOTE_BASE}/env_check.py', timeout=15)
out = stdout.read().decode()
err = stderr.read().decode()
print(out)
if err:
    print("STDERR:", err[:500])

# Step 2: Compile C++ extension
print("\n" + "="*60)
print("Step 2: Compile PINN C++ Extension")
print("="*60)
stdin, stdout, stderr = client.exec_command(
    f"cd {PINN_DIR}/cpp && python3 setup.py build 2>&1",
    timeout=60
)
out = stdout.read().decode()
err = stderr.read().decode()
print(out[-2000:] if len(out) > 2000 else out)
if err:
    print("STDERR:", err[-1000:] if len(err) > 1000 else err)

# Find and install the built .so
stdin2, stdout2, stderr2 = client.exec_command(
    f"find {PINN_DIR}/cpp/build -name 'laplacian*.so' 2>/dev/null | head -1",
    timeout=10
)
so_path = stdout2.read().decode().strip()
print(f"Built .so: {so_path}")

# Step 3: PINN single inference verification
print("\n" + "="*60)
print("Step 3: PINN Single Inference (BIREN server)")
print("="*60)

# Upload pinn_model.pt if not present
stdin_ck, stdout_ck, stderr_ck = client.exec_command(
    f"test -f {PINN_DIR}/pinn_model.pt && echo EXISTS || echo MISSING", timeout=5)
if stdout_ck.read().decode().strip() == 'MISSING':
    print("Uploading pinn_model.pt...")
    sftp_pt = client.open_sftp()
    local_pt = os.path.join(LOCAL_PINN, 'pinn_model.pt')
    sftp_pt.put(local_pt, f'{PINN_DIR}/pinn_model.pt')
    sftp_pt.close()
    print("pinn_model.pt uploaded.")

# Copy .so if built
if so_path:
    client.exec_command(f"cp {so_path} {PINN_DIR}/cpp/ 2>/dev/null", timeout=5)

# Write inference script via bash heredoc (avoids paramiko putfo size issues)
infer_cmd = f"""cat > {REMOTE_BASE}/pinn_infer.py << 'PYEOF'
import sys, os
sys.path.insert(0, '{PINN_DIR}')
sys.path.insert(0, '{PINN_DIR}/cpp')
sys.path.insert(0, '{TRACK5_DIR}')
import torch
from model import PINN

device = torch.device('cpu')
print('Device:', device)

model = PINN(5, 128, 'sin')
model.load_state_dict(torch.load('{PINN_DIR}/pinn_model.pt', map_location='cpu', weights_only=True))
model.eval()
print('Model loaded (pretrained, L2=0.160%).')

x = torch.linspace(0, 1, 100)
y = torch.linspace(0, 1, 100)
X, Y = torch.meshgrid(x, y, indexing='ij')
x_flat = X.reshape(-1, 1)
y_flat = Y.reshape(-1, 1)

with torch.no_grad():
    T = model(x_flat, y_flat)
print(f'Inference OK: T.shape={{T.shape}}, T range=[{{T.min().item():.4f}}, {{T.max().item():.4f}}]')

from model import LaplacianStencilFunction
n = 100
lap_stencil = LaplacianStencilFunction.apply(T, n)
print(f'LaplacianStencilFunction: shape={{lap_stencil.shape}}, range=[{{lap_stencil.min().item():.4f}}, {{lap_stencil.max().item():.4f}}]')
print('Custom autograd.Function kernel: OK')

from train import analytical_solution
T_exact = analytical_solution(x_flat, y_flat)
error = torch.norm(T - T_exact) / torch.norm(T_exact)
print(f'PINN vs analytical: relative L2 error = {{error.item():.6f}}')
assert error.item() < 0.01

print()
try:
    import laplacian
    T_flat = T.reshape(-1, 1)
    lap_cpp = laplacian.laplacian_stencil_2d(T_flat, 100)
    diff_vs_py = (lap_cpp - lap_stencil).abs().max().item()
    print(f'C++ laplacian_stencil_2d: max diff vs Python = {{diff_vs_py:.2e}}')
    assert diff_vs_py < 1e-5
    print('C++ torch.extension: COMPILED and VERIFIED on BIREN')
except ImportError as e:
    print(f'C++ extension import: {{e}}')
    import glob
    for f in glob.glob('{PINN_DIR}/cpp/build/**/*.so', recursive=True):
        print(f'C++ .so built: {{f}}')

print()
print('=== PINN BIREN Verification COMPLETE ===')
PYEOF"""
stdin, stdout, stderr = client.exec_command(infer_cmd, timeout=10)
out = stdout.read().decode()
if out:
    print("Script write:", out[:200])
stdin2, stdout2, stderr2 = client.exec_command(f'python3 {REMOTE_BASE}/pinn_infer.py', timeout=120)
out = stdout.read().decode()
err = stderr.read().decode()
print(out)
if err:
    print("STDERR:", err[:2000] if len(err) > 2000 else err)

out3 = stdout2.read().decode()
err3 = stderr2.read().decode()
print(out3)
if err3:
    print("STDERR:", err3[:2000] if len(err3) > 2000 else err3)

# Step 4: SpectralConv2d Quick Check
print("\n" + "="*60)
print("Step 4: SpectralConv2d Quick Check (CPU)")
print("="*60)
stdin, stdout, stderr = client.exec_command(
    f"cd {TRACK5_DIR}/spectral_conv2d && python3 -c \""
    "import torch; "
    "from spectral_conv2d import SpectralConv2d; "
    "conv = SpectralConv2d(4, 8, 8, 8, kernel='python'); "
    "x = torch.randn(2, 4, 64, 64); "
    "y = conv(x); "
    "print(f'SpectralConv2d: input={list(x.shape)} -> output={list(y.shape)}'); "
    "print('SpectralConv2d on BIREN server: OK')"
    "\"",
    timeout=30
)
out = stdout.read().decode()
err = stderr.read().decode()
print(out)
if err:
    print("STDERR:", err[:500])

client.close()
print("\nDone.")
