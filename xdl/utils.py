import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name='auto'):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def worker_init(wid):
    s = (torch.initial_seed() + wid) % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def env_info(device):
    info = {'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
            'device': str(device), 'hostname': platform.node(), 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'argv': sys.argv}
    if device.type == 'cuda':
        info['gpu'] = torch.cuda.get_device_name(device)
    try:
        info['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL,
                                                     text=True).strip()
    except Exception:
        info['git_commit'] = None
    return info


def dump_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=str)
        f.write('\n')


def collate(batch):
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        out[k] = torch.stack(v) if torch.is_tensor(v[0]) else v
    return out
