#!/usr/bin/env python3
"""Collect the non-pairwise results into flat CSV tables (results/stats/):

  noise_sweep.csv     every denoising run evaluated at sigma 0.10-0.75 (robustness, trained at one sigma)
  noise_matched.csv   CU-Net trained AND tested at each sigma, Gaussian and Rician
  seeds.csv           models trained with several seeds: mean and SD across seeds
  best_vs_final.csv   best-val vs final-epoch checkpoint, per run
  guidance.csv        Delta PSNR / SSIM under guidance perturbations
  sensitivity.csv     changes of the output and the decoded components under perturbations of each guidance contrast
  thresholds.csv      threshold clamp intervention
  spectral.csv        gradient Lipschitz constant ||sum_m Q_m^T Q_m|| and ||D_j|| per module (step-size conditions)
  iterations.csv      PSNR versus number of unrolled iterations at inference
  components.csv      unique/common energy and correlations
  profile.csv         parameters, GFLOPs, inference time, training time
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def mean_col(path, col):
    with open(path) as f:
        v = [float(r[col]) for r in csv.DictReader(f)]
    v = np.array(v)
    return float(v[np.isfinite(v)].mean())


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print('wrote', path, f'({len(rows)} rows)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-dir', default='runs')
    ap.add_argument('--out', default='results/stats')
    a = ap.parse_args()
    runs, out = Path(a.runs_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rundirs = sorted(p for p in runs.iterdir() if (p / 'config.yaml').exists())

    def tag_of(name):
        nt = 'gaussian' if '_gauss' in name or re.search(r'_g\d{3}$', name) else 'rician'
        m = re.search(r'_[rg](\d{3})$', name)
        lv = int(m.group(1)) / 100 if m else 0.25
        return nt, lv

    rows = []
    for d in rundirs:
        for e in sorted((d / 'eval').glob('test_*_sigma*')) if (d / 'eval').exists() else []:
            if '_final_' in e.name:
                continue
            m = re.search(r'_(rician|gaussian)_sigma([\d.]+)$', e.name)
            rows.append({'run': d.name, 'trained_on': '%s %.2f' % tag_of(d.name) if d.name.startswith('dn_') else '',
                         'test_noise': m.group(1), 'sigma': float(m.group(2)),
                         'psnr': mean_col(e / 'per_case.csv', 'psnr'), 'ssim': mean_col(e / 'per_case.csv', 'ssim'),
                         'psnr_brain': mean_col(e / 'per_case.csv', 'psnr_brain')})
    write(out / 'noise_sweep.csv', rows)

    rows = []
    for nt, t in (('gaussian', 'g'), ('rician', 'r')):
        for lv in (0.10, 0.25, 0.50, 0.75):
            name = ('dn_cunet3d_cnn' + ('_gauss' if nt == 'gaussian' else '')) if lv == 0.25 else f'dn_cunet3d_cnn_{t}{int(lv * 100):03d}'
            f = runs / name / 'eval' / f'test_best_{nt}_sigma{lv:g}' / 'per_case.csv'
            if f.exists():
                with open(f) as fh:
                    r = list(csv.DictReader(fh))
                p_, s_ = np.array([float(x['psnr']) for x in r]), np.array([float(x['ssim']) for x in r])
                rows.append({'noise': nt, 'sigma': lv, 'run': name, 'n': len(r), 'psnr_mean': p_.mean(),
                             'psnr_sd': p_.std(ddof=1), 'ssim_mean': s_.mean(), 'ssim_sd': s_.std(ddof=1)})
    write(out / 'noise_matched.csv', rows)

    groups = defaultdict(list)
    for d in rundirs:
        base = re.sub(r'_s\d+$', '', d.name)
        tag = ('test_best_%s_sigma%g' % tag_of(d.name)) if d.name.startswith('dn_') else 'test_best'
        f = d / 'eval' / tag / 'per_case.csv'
        if f.exists():
            groups[base].append((d.name, mean_col(f, 'psnr'), mean_col(f, 'ssim'),
                                 mean_col(f, 'psnr_brain'), mean_col(f, 'ssim_brain')))
    rows = []
    for base, lst in groups.items():
        if len(lst) > 1:
            p, s = np.array([x[1] for x in lst]), np.array([x[2] for x in lst])
            pb, sb = np.array([x[3] for x in lst]), np.array([x[4] for x in lst])
            rows.append({'model': base, 'n_seeds': len(lst), 'runs': ' '.join(x[0] for x in lst),
                         'psnr_brain_mean': pb.mean(), 'psnr_brain_sd_across_seeds': pb.std(ddof=1),
                         'ssim_brain_mean': sb.mean(), 'ssim_brain_sd_across_seeds': sb.std(ddof=1),
                         'psnr_mean': p.mean(), 'psnr_sd_across_seeds': p.std(ddof=1),
                         'ssim_mean': s.mean(), 'ssim_sd_across_seeds': s.std(ddof=1)})
    write(out / 'seeds.csv', rows)

    rows = []
    for d in rundirs:
        sfx = ('_%s_sigma%g' % tag_of(d.name)) if d.name.startswith('dn_') else ''
        b, f = d / 'eval' / f'test_best{sfx}' / 'summary.json', d / 'eval' / f'test_final{sfx}' / 'summary.json'
        if b.exists() and f.exists():
            jb, jf = json.loads(b.read_text()), json.loads(f.read_text())
            rows.append({'run': d.name, 'psnr_best_ckpt': jb['psnr']['mean'], 'psnr_final_ckpt': jf['psnr']['mean'],
                         'ssim_best_ckpt': jb['ssim']['mean'], 'ssim_final_ckpt': jf['ssim']['mean']})
    write(out / 'best_vs_final.csv', rows)

    for kind in ('sensitivity', 'guidance', 'thresholds', 'iterations', 'components', 'profile'):
        rows = []
        for d in rundirs:
            s = d / 'analysis' / kind / 'summary.json'
            if not s.exists():
                continue
            j = json.loads(s.read_text())
            if kind in ('sensitivity', 'guidance', 'thresholds', 'iterations'):
                for cond, v in j.items():
                    if isinstance(v, dict):
                        rows.append({'run': d.name, 'condition': cond, **v})
                    else:
                        rows.append({'run': d.name, 'condition': cond, 'value': v})
            else:
                rows.append({'run': d.name, **j})
        write(out / f'{kind}.csv', rows)
    rows = []
    for d in rundirs:
        s = d / 'analysis' / 'spectral' / 'spectral.csv'
        if s.exists():
            rows += [{'run': d.name, **r} for r in csv.DictReader(open(s))]
    write(out / 'spectral.csv', rows)


if __name__ == '__main__':
    main()
