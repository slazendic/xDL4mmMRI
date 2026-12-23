#!/usr/bin/env python3
"""Jacobians of the trained networks with respect to the guidance (article: guidance-routing theorem).

For every run, on the first N test subjects, the spectral norm of the Jacobian (automatic differentiation,
power iteration on J^T J; each value ||J v|| with ||v|| = 1 is a lower bound that converges to ||J||) of
  net_dx                 the output with respect to the target input
  net_dy                 the output with respect to the guidance
  unique_dy, common_dy   the decoded target-unique and common components with respect to the guidance.
Guidance-routing theorem: unique_dy = 0 exactly for CU-Net and the own-contrast ML-CU-Net, for any parameter
values; for the standard ML-CU-Net, whose unique module of the target receives all contrasts, unique_dy > 0.

  python scripts/guidance_jacobians.py --all [--cases 3] [--iters 25] [--device cuda:0]
  python scripts/guidance_jacobians.py runs/dn_ml3_cnn runs/dn_ml3_cnn_own
Outputs: results/trained_networks/guidance_jacobians_<which>.csv (per case) and ..._summary.csv.
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xdl.models import build_model  # noqa: E402

ARCHS = ('mlcunet3d', 'cunet3d', 'unet3d')


# ---------------- model loading ----------------
def load(run, which, dev, dtype):
    cfg = yaml.safe_load((Path(run) / 'config.yaml').read_text())
    model = build_model(cfg['model'], len(cfg['data'].get('guidance', [])))
    state = torch.load(Path(run) / f'{which}.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    for m in model.modules():                      # in-place ReLUs and forward-mode AD do not mix well
        if isinstance(m, nn.ReLU):
            m.inplace = False
    for p in model.parameters():
        p.requires_grad_(False)
    return cfg, model.to(dev, dtype).eval()


def cases(cfg, split, n, synthetic, dev, dtype):
    G = len(cfg['data'].get('guidance', []))
    if synthetic:                                  # for testing the script without data
        g = torch.Generator().manual_seed(0)
        for i in range(n):
            yield f'synthetic{i}', torch.randn((1, 1) + synthetic, generator=g).to(dev, dtype), \
                torch.randn((1, G, 1) + synthetic, generator=g).to(dev, dtype)
        return
    from xdl.data.dataset import from_cfg
    ds = from_cfg(cfg['data'], split, limit=n)
    for i in range(min(n, len(ds))):
        b = ds[i]
        yield b['case_id'], b['input'][None].to(dev, dtype), b['guidance'][None].to(dev, dtype)


# ---------------- operator norm of a Jacobian ----------------
def jac_norm(f, x0, iters, seed=0):
    """max_t ||J v_t|| over power-iteration vectors v_t (||v_t|| = 1) for J = Df(x0): a lower bound on ||J||
    that converges to ||J||. Returns 0 if f does not depend on its argument."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    v = torch.randn(x0.shape, generator=g, dtype=torch.float64).to(x0.device, x0.dtype)
    v = v / v.norm()
    _, vjp_fn = torch.func.vjp(f, x0)
    best = 0.0
    for _ in range(iters):
        _, w = torch.func.jvp(f, (x0,), (v,))
        best = max(best, float(w.norm()))
        u = vjp_fn(w)[0]
        n = float(u.norm())
        if n == 0.0 or not math.isfinite(n):
            break
        v = u / n
    return best


def network_rows(run, case, model, x, y, iters):
    rows = []

    def add(q, local):
        rows.append(dict(run=run, case_id=case, quantity=q, local=local))

    add('net_dx', jac_norm(lambda u: model(u, y), x, iters))
    if y.shape[1] > 0 and getattr(model, 'use_guidance', True):
        add('net_dy', jac_norm(lambda v: model(x, v), y, iters))
        if not hasattr(model, 'net'):            # CU-Net / ML-CU-Net: components
            add('unique_dy', jac_norm(lambda v: model(x, v, return_components=True)[1]['unique'], y, iters))
            add('common_dy', jac_norm(lambda v: model(x, v, return_components=True)[1]['common'], y, iters))
    return rows


def summarise(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['run'], r['quantity']), []).append(float(r['local']))
    return [dict(run=run, quantity=q, n_cases=len(v), mean=sum(v) / len(v), max=max(v))
            for (run, q), v in groups.items()]


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='*')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--runs-dir', default='runs')
    ap.add_argument('--which', default='best')
    ap.add_argument('--out', default='results/trained_networks')
    ap.add_argument('--split', default='test')
    ap.add_argument('--cases', type=int, default=3, help='number of subjects (first N of the split)')
    ap.add_argument('--iters', type=int, default=25, help='power iterations per Jacobian norm')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--double', action='store_true', help='float64 (default float32)')
    ap.add_argument('--skip-existing', action='store_true')
    ap.add_argument('--synthetic', default=None, help='D,H,W: random inputs instead of data (testing)')
    a = ap.parse_args()
    dev, dtype = torch.device(a.device), (torch.float64 if a.double else torch.float32)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    synthetic = tuple(int(s) for s in a.synthetic.split(',')) if a.synthetic else None

    runs = [Path(r) for r in a.runs]
    if a.all:
        for d in sorted(Path(a.runs_dir).iterdir()):
            c = d / 'config.yaml'
            if (d / 'DONE').exists() and (d / f'{a.which}.pth').exists() and c.exists() and \
                    yaml.safe_load(c.read_text())['model']['arch'] in ARCHS:
                runs.append(d)
    out = Path(a.out)
    per_case = out / f'guidance_jacobians_{a.which}.csv'
    rows = list(csv.DictReader(open(per_case))) if (a.skip_existing and per_case.exists()) else []
    done = {r['run'] for r in rows}
    runs = [r for r in runs if r.name not in done]
    print(f'{len(done)} runs already done, {len(runs)} to compute on {dev}', flush=True)
    for r in runs:
        t0 = time.time()
        cfg, model = load(r, a.which, dev, dtype)
        new = []
        for case, x, y in cases(cfg, a.split, a.cases, synthetic, dev, dtype):
            new += network_rows(r.name, case, model, x, y, a.iters)
        rows += new
        for s in summarise(new):
            print(f"{s['run']:24s} {s['quantity']:10s} max {s['max']:.4g}", flush=True)
        print(f'{r.name}: {time.time() - t0:.0f} s', flush=True)
        write(per_case, rows)                      # save after every run
        write(out / f'guidance_jacobians_{a.which}_summary.csv', summarise(rows))
        del model
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    print(f'written to {out}/', flush=True)


if __name__ == '__main__':
    main()
