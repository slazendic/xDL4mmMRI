"""Post-training analyses of the trained networks. All read a finished run.

  python -m xdl.analyze sensitivity --run runs/dn_ml3_cnn     # article: each contrast + Gaussian noise RMS 0.25;
                                                              #   dPSNR, dSSIM, RMS du, RMS dc, cos(du, dc), Friedman
  python -m xdl.analyze guidance   --run runs/dn_ml3_cnn      # drop / shuffle / shift / noisy guidance
  python -m xdl.analyze thresholds --run runs/dn_ml3_cnn      # threshold values + clamp-to->=0 intervention
  python -m xdl.analyze spectral   --run runs/dn_ml3_cnn      # Fourier symbols (24^3 grid): ||sum_m Phi_m Phi_m^T||,
                                                              #   sigma_max / sigma_min of every D_j (unit-step, boundedness)
  python -m xdl.analyze iterations --run runs/dn_ml3_cnn      # K = 1..16 unrolled steps at inference + objective trace
  python -m xdl.analyze components --run runs/dn_ml3_cnn      # energy and correlations of unique/common parts
  python -m xdl.analyze profile    --run runs/dn_ml3_cnn      # parameters, GFLOPs, time and memory per volume

Outputs go to runs/<name>/analysis/<subcommand>/ (per-case CSVs + summary.json).
Add --split val to use the validation set, --limit N for a quick check.
"""
import argparse
import copy
import json
import csv
import time
from pathlib import Path

import numpy as np
import torch

from .data.dataset import from_cfg
from .evaluate import load_run, run_eval
from .models import count_parameters, run
from .models.mlcunet import MLCUNet3D
from .utils import dump_json, pick_device


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def delta_table(base, rows_by_cond):
    """Per condition: mean metric and paired change versus the unperturbed run, for the primary
    (brain-mask) and the secondary (whole-volume) PSNR / SSIM."""
    b = {r['case_id']: r for r in base}
    out = {}
    for cond, rows in rows_by_cond.items():
        o = {}
        for key in ('psnr_brain', 'ssim_brain', 'psnr', 'ssim'):
            d = np.array([r[key] - b[r['case_id']][key] for r in rows])
            o[f'{key}_mean'] = float(np.mean([r[key] for r in rows]))
            o[f'd{key}_mean'] = float(d.mean())
            o[f'd{key}_sd'] = float(d.std(ddof=1)) if len(d) > 1 else 0.0
            o[f'd{key}_min'], o[f'd{key}_max'] = float(d.min()), float(d.max())
        out[cond] = o
    return out


def _fmt(rows):
    return (f'PSNR_brain {np.mean([r["psnr_brain"] for r in rows]):.3f}  '
            f'PSNR {np.mean([r["psnr"] for r in rows]):.3f}')


def cmd_guidance(cfg, model, dev, a, out):
    G = len(cfg['data'].get('guidance', []))
    if G == 0:
        raise SystemExit('run has no guidance')
    names = cfg['data']['guidance']
    conds = {'none': None, 'zero_all': {'mode': 'zero'}, 'shuffle_all': {'mode': 'shuffle'},
             'noise0.25_all': {'mode': 'noise', 'sigma': 0.25}, 'noise0.5_all': {'mode': 'noise', 'sigma': 0.5}}
    for v in (1, 2, 4):
        conds[f'shift{v}_all'] = {'mode': 'shift', 'voxels': v, 'axis': 2}
    for k, n in enumerate(names):
        conds[f'zero_{n}'] = {'mode': 'zero', 'which': [k]}
        conds[f'shuffle_{n}'] = {'mode': 'shuffle', 'which': [k]}
    res = {}
    for c, p in conds.items():
        ds = from_cfg(cfg['data'], a.split, perturb=p, limit=a.limit)
        rows, _ = run_eval(model, ds, dev)
        write_rows(out / f'{c}.csv', rows)
        res[c] = rows
        print(f'{c:18s} {_fmt(rows)}')
    base = res.pop('none')
    dump_json(delta_table(base, res), out / 'summary.json')


def cmd_sensitivity(cfg, model, dev, a, out):
    """Article protocol: noisy FLAIR and weights fixed; one guidance contrast at a time receives additive
    Gaussian noise of RMS a.rms (standardised units, fixed seed per subject and contrast)."""
    from scipy.stats import friedmanchisquare
    from .metrics import volume_metrics
    names = cfg['data']['guidance']
    if not names:
        raise SystemExit('run has no guidance')
    ds = from_cfg(cfg['data'], a.split, limit=a.limit)
    rows = []
    with torch.no_grad():
        for i in range(len(ds)):
            b = ds[i]
            x, y, sg = b['input'][None].to(dev), b['guidance'][None].to(dev), b['sigma'][None].to(dev)
            p0, c0 = run(model, x, y, sg, return_components=True)
            t, br, sc = b['target'][0].numpy(), b['brain'].numpy(), b['scale'].numpy()
            m0 = volume_metrics(p0[0, 0].cpu().numpy(), t, br, scale=sc)
            for k, n in enumerate(names):
                g = torch.Generator().manual_seed(1000 * i + k)
                yk = y.clone()
                yk[:, k] += a.rms * torch.randn(yk[:, k].shape, generator=g).to(dev)
                p1, c1 = run(model, x, yk, sg, return_components=True)
                m1 = volume_metrics(p1[0, 0].cpu().numpy(), t, br, scale=sc)
                r = {'case_id': b['case_id'], 'perturbed': n,
                     'dpsnr': m1['psnr'] - m0['psnr'], 'dssim': m1['ssim'] - m0['ssim'],
                     'dpsnr_brain': m1['psnr_brain'] - m0['psnr_brain'], 'dssim_brain': m1['ssim_brain'] - m0['ssim_brain'],
                     'rms_dy': float((p1 - p0).pow(2).mean().sqrt())}
                if 'unique' in c0:
                    du, dc = (c1['unique'] - c0['unique']).flatten(), (c1['common'] - c0['common']).flatten()
                    r.update(rms_du=float(du.pow(2).mean().sqrt()), rms_dc=float(dc.pow(2).mean().sqrt()),
                             cos_du_dc=float(torch.dot(du, dc) / (du.norm() * dc.norm() + 1e-12)))
                rows.append(r)
    write_rows(out / 'per_case.csv', rows)
    summ = {}
    for n in names:
        rr = [r for r in rows if r['perturbed'] == n]
        summ[n] = {}
        for key in [k for k in rr[0] if k not in ('case_id', 'perturbed')]:
            v = np.array([r[key] for r in rr])
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float('nan')
            summ[n][key] = {'mean': float(v.mean()), 'ci95': [float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)]}
        if 'rms_du' in rr[0]:
            summ[n]['common_larger_than_unique'] = int(sum(r['rms_dc'] > r['rms_du'] for r in rr))
            summ[n]['mean_ratio_dc_over_du'] = float(np.mean([r['rms_dc'] / max(r['rms_du'], 1e-12) for r in rr]))
    if len(names) >= 3:
        for key, label in (('dpsnr_brain', 'friedman_dpsnr_brain'), ('dpsnr', 'friedman_dpsnr_whole')):
            mats = [np.array([r[key] for r in rows if r['perturbed'] == n]) for n in names]
            st = friedmanchisquare(*mats)
            summ[label] = {'chi2': float(st.statistic), 'p': float(st.pvalue), 'n': int(len(mats[0]))}
        mats = [np.array([r['dpsnr_brain'] for r in rows if r['perturbed'] == n]) for n in names]
        order = np.argsort(np.stack(mats), axis=0)
        summ['same_ordering_all_subjects_brain'] = bool((order == order[:, :1]).all())
    summ['rms_perturbation'] = a.rms
    dump_json(summ, out / 'summary.json')
    print('dPSNR_brain', json.dumps({n: round(summ[n]['dpsnr_brain']['mean'], 3) for n in names}),
          summ.get('friedman_dpsnr_brain'))


def _threshold_tensors(model):
    """(name, tensor, kind) for every learned threshold (raw parameters)."""
    out = []
    for n, p in model.named_parameters():
        leaf = n.split('.')[-1]
        if leaf.startswith('lam'):
            kind = 'deep' if leaf[3:].isdigit() else 'shallow'
            out.append((n, p, kind))
    return out


def _deep_nonneg(model):
    nets = [m for m in model.modules() if hasattr(m, 'deep_threshold')]
    return bool(nets) and all(m.deep_threshold == 'nonneg' for m in nets)


def cmd_thresholds(cfg, model, dev, a, out):
    rows = []
    for n, p, kind in _threshold_tensors(model):
        v = p.detach().float().cpu().numpy().ravel()
        eff = v
        if isinstance(model, MLCUNet3D) and kind == 'shallow' and model.shallow == 'softplus':
            eff = np.logaddexp(0.0, v) + 1e-6
        if isinstance(model, MLCUNet3D) and kind == 'deep' and _deep_nonneg(model):
            eff = np.logaddexp(0.0, v)   # softplus(raw): the threshold actually applied
        rows.append({'name': n, 'kind': kind, 'n': v.size, 'raw_min': v.min(), 'raw_max': v.max(),
                     'raw_mean': v.mean(), 'effective_min': eff.min(), 'frac_negative_effective': float((eff < 0).mean())})
    write_rows(out / 'threshold_values.csv', rows)
    ds = from_cfg(cfg['data'], a.split, limit=a.limit)
    base, _ = run_eval(model, ds, dev)
    res = {}
    for which in ('deep', 'shallow', 'all'):
        m2 = copy.deepcopy(model)
        changed = 0
        with torch.no_grad():
            for n, p, kind in _threshold_tensors(m2):
                if which != 'all' and kind != which:
                    continue
                if isinstance(m2, MLCUNet3D) and kind == 'shallow' and m2.shallow == 'softplus':
                    continue  # already positive
                if kind == 'deep' and _deep_nonneg(m2):
                    continue  # softplus-parametrised: applied threshold already > 0
                changed += int((p < 0).sum())
                p.clamp_(min=0)
        rows2, _ = run_eval(m2, ds, dev)
        write_rows(out / f'clamp_{which}.csv', rows2)
        res[f'clamp_{which}'] = rows2
        print(f'clamp {which:8s}: {changed} negative thresholds set to 0, {_fmt(rows2)}  (base {_fmt(base)})')
    write_rows(out / 'base.csv', base)
    dump_json(delta_table(base, res), out / 'summary.json')


def _symbol(W, n):
    """Fourier symbol of a 3D convolution kernel W (C_out, C_in, k, k, k) on an n^3 circular grid:
    tensor (n^3, C_out, C_in)."""
    S = torch.fft.fftn(W.detach().double().cpu(), s=(n, n, n), dim=(2, 3, 4))
    return S.permute(2, 3, 4, 0, 1).reshape(n ** 3, W.shape[0], W.shape[1])


def cmd_spectral(cfg, model, dev, a, out):
    """Article analysis on the Fourier symbols (circular boundary approximation, n = a.grid):
    gradient Lipschitz constant L = max_w ||sum_m phi_m(w) phi_m(w)^H|| of each MM-ML-ISTA module
    (unit step needs L <= 1 for monotone descent, L < 2 for the standard ISTA bound), and
    sigma_max / sigma_min of each deep dictionary D_j (boundedness / injectivity of the synthesis)."""
    if not isinstance(model, MLCUNet3D):
        raise SystemExit('spectral analysis is defined for the MM-ML models')
    n, rows = a.grid, []
    groups = {m: (model.mods if model.unique_inputs == 'all' else [m]) for m in model.ufem_mods}
    if model.branches != 'unique_only' and model.cfpm == 'mmml':
        groups['c'] = model.mods
    for mod, ins in groups.items():
        V = torch.cat([_symbol(getattr(model, f'Phi_{mod}_{b}'), n) for b in ins], dim=2)  # (n^3, C, M)
        L = float(torch.linalg.svdvals(V).max() ** 2)
        rows.append({'module': mod, 'operator': 'sum_m Phi_m Phi_m^T', 'sigma_max': L, 'sigma_min': '',
                     'unit_step_L_le_1': L <= 1, 'unit_step_L_lt_2': L < 2})
        net = getattr(model, 'net_z' if mod == 'c' else model._net_name[mod])
        for j in range(1, net.depth + 1):
            sv = torch.linalg.svdvals(_symbol(net.D(j), n))
            rows.append({'module': mod, 'operator': f'D{j}', 'sigma_max': float(sv.max()), 'sigma_min': float(sv.min()),
                         'unit_step_L_le_1': '', 'unit_step_L_lt_2': ''})
        if getattr(net, 'step', 'unit') == 'learned':
            rows.append({'module': mod, 'operator': 'learned step eta', 'sigma_max': float(net.eta()), 'sigma_min': '',
                         'unit_step_L_le_1': '', 'unit_step_L_lt_2': float(net.eta()) * L < 2})
    for r in rows:
        print(r)
    write_rows(out / 'spectral.csv', rows)


def cmd_iterations(cfg, model, dev, a, out):
    if not isinstance(model, MLCUNet3D):
        raise SystemExit('iteration analysis is defined for the MM-ML models')
    ds = from_cfg(cfg['data'], a.split, limit=a.limit)
    nets = [m for m in model.modules() if hasattr(m, 'n_iterations') and hasattr(m, 'synthesize')]
    K0 = nets[0].n_iterations
    summary = {}
    for K in a.ks:
        for n in nets:
            n.n_iterations = K
        rows, _ = run_eval(model, ds, dev)
        write_rows(out / f'K{K}.csv', rows)
        summary[f'K{K}'] = {f'{k}_mean': float(np.mean([r[k] for r in rows]))
                            for k in ('psnr_brain', 'ssim_brain', 'psnr', 'ssim')}
        print(f'K={K:2d}  {_fmt(rows)}')
    for n in nets:
        n.n_iterations = max(a.ks)
    traces = []
    with torch.no_grad():
        for i in range(min(len(ds), a.trace_cases)):
            b = ds[i]
            _, c = model(b['input'][None].to(dev), b['guidance'][None].to(dev), trace=True)
            for mod, hist in c['trace'].items():
                for k, h in enumerate(hist, 1):
                    traces.append({'case_id': b['case_id'], 'module': mod, 'iteration': k, **h})
    for n in nets:
        n.n_iterations = K0
    write_rows(out / 'objective_trace.csv', traces)
    summary['trained_K'] = K0
    dump_json(summary, out / 'summary.json')


def component_stats(p, u, cm, x, t, br, guidance, residual_input=False):
    """Statistics of the decomposition output = H_u u + H_c c (+ input if residual_input).
    p, u, cm, x, t: (D,H,W) arrays (prediction, unique and common component, input, target);
    br: brain mask; guidance: {name: (D,H,W) array}. Region: brain mask; whole-volume values
    are reported with suffix _whole. 'identity_max_abs' checks that the components sum to the output."""
    def stats(m):
        uu, cc, uc = float((u[m] ** 2).sum()), float((cm[m] ** 2).sum()), float((u[m] * cm[m]).sum())
        return uu, cc, uc
    corr = lambda s, q: float(np.corrcoef(s[br], q[br])[0, 1]) if np.std(s[br]) > 0 and np.std(q[br]) > 0 else float('nan')
    recon = u + cm + (x if residual_input else 0.0)
    r = {'identity_max_abs': float(np.abs(p - recon).max())}
    for suffix, m in (('', br), ('_whole', np.ones_like(br, dtype=bool))):
        uu, cc, uc = stats(m)
        r[f'energy_unique{suffix}'] = uu
        r[f'energy_common{suffix}'] = cc
        r[f'frac_unique_energy{suffix}'] = uu / (uu + cc) if uu + cc > 0 else float('nan')
        r[f'frac_common{suffix}'] = cc / (uu + cc) if uu + cc > 0 else float('nan')
        r[f'cos_unique_common{suffix}'] = uc / np.sqrt(uu * cc) if uu * cc > 0 else float('nan')
        r[f'normalised_interaction{suffix}'] = 2 * uc / (uu + cc) if uu + cc > 0 else float('nan')
    r.update(corr_unique_target=corr(u, t), corr_common_target=corr(cm, t), corr_unique_common=corr(u, cm))
    for g, gk in guidance.items():
        r[f'corr_common_{g}'] = corr(cm, gk)
        r[f'corr_unique_{g}'] = corr(u, gk)
    return r


def cmd_components(cfg, model, dev, a, out):
    ds = from_cfg(cfg['data'], a.split, limit=a.limit)
    res_in = bool(getattr(model, 'residual_input', False))
    rows = []
    with torch.no_grad():
        for i in range(len(ds)):
            b = ds[i]
            x, y = b['input'][None].to(dev), b['guidance'][None].to(dev)
            p, c = run(model, x, y, b['sigma'][None].to(dev), return_components=True)
            if 'unique' not in c:
                raise SystemExit('model has no unique/common decomposition')
            g = {name: b['guidance'][k, 0].numpy() for k, name in enumerate(cfg['data']['guidance'])}
            r = {'case_id': b['case_id'],
                 **component_stats(p[0, 0].float().cpu().numpy(), c['unique'][0, 0].float().cpu().numpy(),
                                   c['common'][0, 0].float().cpu().numpy(), b['input'][0].numpy(),
                                   b['target'][0].numpy(), b['brain'].numpy().astype(bool), g, res_in)}
            rows.append(r)
    write_rows(out / 'components.csv', rows)
    summ = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0] if k != 'case_id'}
    summ['identity_max_abs'] = float(max(r['identity_max_abs'] for r in rows))
    dump_json(summ, out / 'summary.json')
    print(summ)
    if summ['identity_max_abs'] > 1e-3:
        raise SystemExit(f"components do not sum to the output (max |diff| {summ['identity_max_abs']:.3g})")


def cmd_profile(cfg, model, dev, a, out):
    G = len(cfg['data'].get('guidance', []))
    x = torch.randn(1, 1, 11, 95, 75, device=dev)
    y = torch.randn(1, G, 1, 11, 95, 75, device=dev)
    sg = torch.full((1,), 0.25, device=dev)
    res = {'parameters': count_parameters(model)}
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            run(model, x, y, sg)
        res['gflops_per_volume'] = fc.get_total_flops() / 1e9
    except Exception as e:  # pragma: no cover
        res['gflops_per_volume'] = f'n/a ({e})'
    with torch.no_grad():
        for _ in range(3):
            run(model, x, y, sg)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(a.repeats):
            run(model, x, y, sg)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
            res['peak_mem_MB_inference'] = torch.cuda.max_memory_allocated() / 2 ** 20
        res['seconds_per_volume'] = (time.perf_counter() - t0) / a.repeats
    res['device'] = str(dev)
    log = Path(a.run) / 'log.csv'
    if log.exists():
        t = [float(r['time_s']) for r in csv.DictReader(open(log))]
        res['train_seconds_per_epoch_median'] = float(np.median(t))
        res['train_hours_total'] = float(np.sum(t) / 3600)
    print(res)
    dump_json(res, out / 'summary.json')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['sensitivity', 'guidance', 'thresholds', 'spectral', 'iterations', 'components',
                                    'profile'])
    ap.add_argument('--run', required=True)
    ap.add_argument('--which', default='best', choices=['best', 'final'])
    ap.add_argument('--split', default='test')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--ks', type=int, nargs='+', default=[1, 2, 3, 4, 6, 8, 12, 16])
    ap.add_argument('--trace-cases', type=int, default=8)
    ap.add_argument('--power-iters', type=int, default=100)
    ap.add_argument('--grid', type=int, default=24, help='Fourier grid for the spectral analysis')
    ap.add_argument('--rms', type=float, default=0.25, help='RMS of the guidance perturbation (sensitivity)')
    ap.add_argument('--repeats', type=int, default=10)
    a = ap.parse_args()
    dev = pick_device(a.device)
    cfg, model, _, _ = load_run(a.run, a.which, dev)
    out = Path(a.run) / 'analysis' / a.cmd
    out.mkdir(parents=True, exist_ok=True)
    globals()[f'cmd_{a.cmd}'](cfg, model, dev, a, out)


if __name__ == '__main__':
    main()
