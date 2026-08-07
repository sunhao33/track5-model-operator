"""
BIREN remote test runner — SSH to fx02.supa.net.cn and run verification suite.
Usage:
    export BIREN_HOST=fx02.supa.net.cn
    export BIREN_PORT=30222
    export BIREN_USER=your-user-uuid
    export BIREN_PASS=your-password
    python3 scripts/biren_runner.py
"""
import paramiko
import sys
import time
import os

HOST = os.environ.get('BIREN_HOST', 'fx02.supa.net.cn')
PORT = int(os.environ.get('BIREN_PORT', '30222'))
USER = os.environ['BIREN_USER']      # required — raise KeyError if missing
PASSWORD = os.environ['BIREN_PASS']  # required — raise KeyError if missing

REMOTE_BASE = f'/home/{USER}'
TRACK5_DIR = f'{REMOTE_BASE}/track5-model-operator/track5'

COMMANDS = [
    ('SpectralConv2d Correctness (6 tests)',
     f'cd {TRACK5_DIR}/spectral_conv2d && python3 test_spectral.py'),

    ('BIREN Compatibility + brsmi Memory',
     f'cd {TRACK5_DIR}/biren && python3 compat.py'),

    ('Auto-Tune Grid Search',
     f'cd {TRACK5_DIR}/spectral_conv2d && python3 tune.py'),
]


def run():
    print("=" * 64)
    print("BIREN Remote Test Runner")
    print(f"Connecting to {USER}@{HOST}:{PORT} ...")

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    try:
        client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)
    except Exception as e:
        print(f"Connection failed: {e}")
        return 1

    print("Connected.\n")

    # Check environment
    print("--- Environment Check ---")
    stdin, stdout, stderr = client.exec_command(
        'python3 -c "import torch; print(f\'PyTorch={torch.__version__}\'); '
        'import torch_br; print(f\'torch_br={torch_br.__version__}\'); '
        'import torch_br.supa as supa; print(f\'SUPA={supa.is_available()}\')" 2>&1')
    env_out = stdout.read().decode()
    print(env_out)

    # Check if code is on server
    stdin, stdout, stderr = client.exec_command(f'ls {TRACK5_DIR}/spectral_conv2d/test_spectral.py 2>&1')
    code_check = stdout.read().decode().strip()
    if 'No such file' in code_check:
        print(f"Code not found on server. Upload needed.")
        print(f"Run: scp -P {PORT} -r track5-model-operator {USER}@{HOST}:~/")
        client.close()
        return 1

    print(f"Code found: {code_check}\n")

    # Run tests
    results = {}
    for label, cmd in COMMANDS:
        print(f"\n{'='*64}")
        print(f" {label}")
        print(f"{'='*64}")
        print(f"Command: {cmd}\n")

        stdin, stdout, stderr = client.exec_command(cmd, timeout=600)
        out = stdout.read().decode()
        err = stderr.read().decode()

        print(out)
        if err:
            print(f"STDERR: {err[:500]}")

        results[label] = out

        # Write to local file
        safe_name = label.lower().replace(' ', '_').replace('(', '').replace(')', '')
        local_path = os.path.join(os.path.dirname(__file__), f'biren_output_{safe_name}.txt')
        with open(local_path, 'w', encoding='utf-8') as f:
            f.write(f"=== {label} ===\n")
            f.write(f"Command: {cmd}\n")
            f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(out)
            if err:
                f.write(f"\n\nSTDERR:\n{err}")
        print(f"\n[Saved to {local_path}]")

    client.close()

    print(f"\n{'='*64}")
    print("All tests complete. Output saved to scripts/biren_output_*.txt")
    print("Next: update biren_test_results.md with these numbers.")

    return 0


if __name__ == '__main__':
    sys.exit(run())
