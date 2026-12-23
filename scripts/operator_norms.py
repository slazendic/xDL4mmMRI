#!/usr/bin/env python3
"""Operator norms and threshold signs of the trained networks (article: step-size conditions of the unfolded
pursuit and the learned-parameter table).

For every multilayer pursuit module of a trained ML-CU-Net run this computes
  * upper bounds on ||sum_m Q_m^T Q_m|| and ||T_j|| from the Fourier symbols of the learned kernels
    (appendix of the article: the symbol on the grid n_d + p bounds the norm of the zero-padded convolution),
  * power-iteration lower bounds on the same norms for the implemented zero-padded operators,
  * the minimum shallow threshold lambda_0 and the number of negative deep thresholds.
For CU-Net runs (LCSC modules) it records the minimum and the number of negative LCSC thresholds.

CPU only.

  python scripts/operator_norms.py runs/dn_ml3_cnn runs/sr_ml3_lin ... [--which best] [--out results/trained_networks]
  python scripts/operator_norms.py --all            # every finished run with arch mlcunet3d or cunet3d
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xdl.models import build_model  # noqa: E402
from xdl.models.cunet import CUNet3D  # noqa: E402
from xdl.models.mlcunet import MLCUNet3D  # noqa: E402

GRID = (11, 95, 75)     # D, H, W of the prepared volumes


def load(run, which):
    cfg = yaml.safe_load((Path(run) / 'config.yaml').read_text())
    G = len(cfg['data'].get('guidance', []))
    model = build_model(cfg['model'], G)
    state = torch.load(Path(run) / f'{which}.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    return cfg, model.double().eval()


# ---------- upper bounds: Fourier symbols (appendix of the article) ----------
def sym_norm(W, pad, grid=GRID, chunk=1024):
    """max over the DFT frequencies of the grid n_d + pad of sigma_max(W_hat(xi)): an upper bound on the
    norm of the zero-padded same-size cross-correlation with kernel W (C_out, C_in, k, k, k).
    The symbol is evaluated tap by tap in chunks of frequencies (memory-light); for a real kernel the
    half spectrum in the last axis suffices (conjugate symmetry)."""
    W = W.detach().double()
    Co, Ci, k1, k2, k3 = W.shape
    s = tuple(n + pad for n in grid)
    taps = torch.stack(torch.meshgrid(torch.arange(k1), torch.arange(k2), torch.arange(k3), indexing='ij'), -1).reshape(-1, 3).double()
    Wt = W.reshape(Co, Ci, -1).permute(2, 0, 1).reshape(taps.shape[0], -1).to(torch.complex128)   # (taps, Co*Ci)
    f = torch.stack(torch.meshgrid(torch.arange(s[0]), torch.arange(s[1]), torch.arange(s[2] // 2 + 1), indexing='ij'), -1).reshape(-1, 3).double()
    f = f / torch.tensor(s, dtype=torch.float64)
    m = 0.0
    for i in range(0, f.shape[0], chunk):
        ph = torch.exp(-2j * math.pi * (f[i:i + chunk] @ taps.T))          # (chunk, taps)
        S = (ph @ Wt).reshape(-1, Co, Ci)
        m = max(m, float(torch.linalg.matrix_norm(S, ord=2).max()))
    return m


# ---------- lower bounds: power iteration on the actual zero-padded operators ----------
@torch.no_grad()
def power(op, shape, iters=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn((1,) + shape, generator=g, dtype=torch.float64)
    v /= v.norm()
    lam = 0.0
    for _ in range(iters):
        w = op(v)
        lam = float((v * w).sum())       # Rayleigh quotient (op symmetric PSD) -> lower bound
        v = w / (w.norm() + 1e-30)
    return lam


def lower_M(phis, pad, C):
    op = lambda g: sum(F.conv3d(F.conv_transpose3d(g, P, padding=pad), P, padding=pad) for P in phis)
    return power(op, (C,) + GRID)


def lower_T(D, pad):
    op = lambda g: F.conv_transpose3d(F.conv3d(g, D, padding=pad), D, padding=pad)   # T^* T
    return math.sqrt(max(power(op, (D.shape[1],) + GRID), 0.0))


# ---------- one multilayer pursuit module ----------
def module_rows(run, name, net, phis, lam0, pad):
    C = phis[0].shape[0]
    n_in = len(phis)
    eta = float(net.eta()) if getattr(net, 'step', 'unit') == 'learned' else 1.0
    Wstack = torch.cat([P.detach().double() for P in phis], dim=1)        # analysis Q^*: n_in -> C channels
    m_up = sym_norm(Wstack, pad) ** 2
    m_lo = lower_M([P.detach().double() for P in phis], pad, C)
    tau_up, tau_lo, neg = [], [], 0
    for j in range(1, net.depth + 1):
        D = net.D(j).detach().double()
        tau_up.append(sym_norm(D, pad))
        tau_lo.append(lower_T(D, pad))
        neg += int((net.lam(j).detach() < 0).sum())
    nlam = sum(int(net.lam(j).numel()) for j in range(1, net.depth + 1))
    K = net.n_iterations
    lam0v = lam0.detach().double().flatten()
    return dict(run=run, module=name, n_inputs=n_in, channels=C, depth=net.depth, K=K, eta=eta,
                M_norm_upper=m_up, M_norm_lower=m_lo,
                T_norms_upper=';'.join(f'{t:.4g}' for t in tau_up), T_norms_lower=';'.join(f'{t:.4g}' for t in tau_lo),
                lambda0_min=float(lam0v.min()), lambda0_nonneg=bool((lam0v >= 0).all()),
                deep_thresholds_negative=f'{neg}/{nlam}')


def ml_rows(run, model):
    pad = model.pad
    rows = []
    for a in model.ufem_mods:
        ins = model.mods if model.unique_inputs == 'all' else [a]
        phis = [getattr(model, f'Phi_{a}_{b}') for b in ins]
        net = getattr(model, model._net_name[a])
        rows.append(module_rows(run, f'unique_{a}', net, phis, model.shallow_lam(a), pad))
    if model.branches != 'unique_only' and model.cfpm == 'mmml':
        phis = [getattr(model, f'Phi_c_{b}') for b in model.mods]
        rows.append(module_rows(run, 'common', model.net_z, phis, model.shallow_lam('c'), pad))
    return rows


def lcsc_rows(run, model):
    rows = []
    for name, mod in model.named_modules():
        if hasattr(mod, 'thresholds') and callable(mod.thresholds) and mod is not model:
            th = torch.cat([p.detach().flatten() for p in mod.thresholds()])
            rows.append(dict(run=run, module=name, thresholds_min=float(th.min()),
                             thresholds_negative=f'{int((th < 0).sum())}/{th.numel()}',
                             assumption_mu_nonneg=bool((th >= 0).all())))
    return rows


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
    ap.add_argument('--skip-existing', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    runs = [Path(r) for r in a.runs]
    if a.all:
        for d in sorted(Path(a.runs_dir).iterdir()):
            c = d / 'config.yaml'
            if (d / 'DONE').exists() and c.exists() and \
                    yaml.safe_load(c.read_text())['model']['arch'] in ('mlcunet3d', 'cunet3d'):
                runs.append(d)
    out = Path(a.out)
    ml, lc = [], []
    if a.skip_existing:
        for name, lst in ((f'operator_norms_{a.which}.csv', ml), (f'lcsc_thresholds_{a.which}.csv', lc)):
            if (out / name).exists():
                lst += list(csv.DictReader(open(out / name)))
        done = {r['run'] for r in ml + lc}
        runs = [r for r in runs if r.name not in done]
        print(f'{len(done)} runs already in {out}/, {len(runs)} to compute')
    for r in runs:
        cfg, model = load(r, a.which)
        if isinstance(model, MLCUNet3D):
            rows = ml_rows(r.name, model)
            ml += rows
            for x in rows:
                print(f"{r.name:24s} {x['module']:10s} ||M|| in [{x['M_norm_lower']:.3g}, {x['M_norm_upper']:.3g}]  "
                      f"||T_j||<= {x['T_norms_upper']}  "
                      f"lambda0>=0: {x['lambda0_nonneg']}  neg. deep thr.: {x['deep_thresholds_negative']}", flush=True)
        elif isinstance(model, CUNet3D):
            rows = lcsc_rows(r.name, model)
            lc += rows
            for x in rows:
                print(f"{r.name:24s} {x['module']:16s} LCSC thresholds min {x['thresholds_min']:.3g}  "
                      f"negative {x['thresholds_negative']}", flush=True)
        write(out / f'operator_norms_{a.which}.csv', ml)   # save after every run
        write(out / f'lcsc_thresholds_{a.which}.csv', lc)
    write(out / f'operator_norms_{a.which}.csv', ml)
    write(out / f'lcsc_thresholds_{a.which}.csv', lc)
    print(f'written to {out}/')


if __name__ == '__main__':
    main()
