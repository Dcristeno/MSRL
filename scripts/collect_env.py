import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def run_command(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    except Exception as exc:
        return {'command': ' '.join(command), 'ok': False, 'error': str(exc)}

    return {
        'command': ' '.join(command),
        'ok': result.returncode == 0,
        'stdout': result.stdout.strip(),
        'stderr': result.stderr.strip(),
        'returncode': result.returncode,
    }


def collect_torch_info():
    info = {}
    try:
        import torch
    except Exception as exc:
        info['import_error'] = str(exc)
        return info

    info['torch_version'] = torch.__version__
    info['cuda_available'] = torch.cuda.is_available()
    info['cuda_version'] = torch.version.cuda
    info['device_count'] = torch.cuda.device_count()
    if torch.cuda.is_available():
        info['devices'] = [
            {
                'index': idx,
                'name': torch.cuda.get_device_name(idx),
                'capability': torch.cuda.get_device_capability(idx),
            }
            for idx in range(torch.cuda.device_count())
        ]
    return info


def main():
    repo_root = Path(__file__).resolve().parents[1]
    disk_usage = shutil.disk_usage(repo_root)

    report = {
        'repo_root': str(repo_root),
        'platform': {
            'system': platform.system(),
            'release': platform.release(),
            'version': platform.version(),
            'machine': platform.machine(),
        },
        'python': {
            'executable': sys.executable,
            'version': sys.version,
        },
        'torch': collect_torch_info(),
        'disk_gb': {
            'total': round(disk_usage.total / (1024 ** 3), 2),
            'used': round(disk_usage.used / (1024 ** 3), 2),
            'free': round(disk_usage.free / (1024 ** 3), 2),
        },
        'commands': {
            'nvidia_smi': run_command(['nvidia-smi']),
            'pip_show_torch': run_command([sys.executable, '-m', 'pip', 'show', 'torch']),
        },
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
