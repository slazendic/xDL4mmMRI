"""Paired statistics across runs (per-case CSVs from xdl.evaluate).

  python -m xdl.stats --name sr_main \
      --run "Trilinear=runs/sr_trilinear/eval/test_none/per_case.csv" \
      --run "3D CU-Net=runs/sr_cunet3d_lin/eval/test_best/per_case.csv" \
      --run "ML3=runs/sr_ml3_lin/eval/test_best/per_case.csv" \
      --pairs "ML3:3D CU-Net" "ML3:Trilinear" --metrics psnr ssim psnr_brain --out results/stats

  --pairs A:B tests A - B. Without --pairs, every run is compared with --ref.
  Holm families (one invocation = one results table): the tests on the PRIMARY endpoints (psnr_brain,
  ssim_brain) over all pairs form one family; the tests on all other (secondary) metrics form a second one.
  Non-finite values (e.g. tumour PSNR of a subject without tumour in the slab) are dropped pairwise:
  every comparison uses the subjects with finite values for both models; its n is reported.
Outputs <out>/<name>_summary.csv, <name>_tests.csv, <name>.tex
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats


def read(path):
    with open(path) as f:
        return {r['case_id']: r for r in csv.DictReader(f)}


PRIMARY = ('psnr_brain', 'ssim_brain')


def holm(p):
    """Holm-adjusted p-values; non-finite entries stay NaN and do not count towards m."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = _holm(p[ok])
    return out


def _holm(p):
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p):
    if not np.isfinite(p):
        return '--'
    return '<0.001' if p < 1e-3 else f'{p:.3f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True, help='Label=path/to/per_case.csv')
    ap.add_argument('--pairs', nargs='*', default=None)
    ap.add_argument('--ref', default=None)
    ap.add_argument('--metrics', nargs='+', default=['psnr', 'ssim'])
    ap.add_argument('--name', default='comparison')
    ap.add_argument('--out', default='results/stats')
    ap.add_argument('--exclude', default=None, help='file with case IDs to leave out (sensitivity analysis)')
    a = ap.parse_args()
    runs = {}
    for spec in a.run:
        lab, path = spec.rsplit('=', 1)  # labels may contain '=' (e.g. 'L=2'); paths do not
        runs[lab] = read(path)
    common = sorted(set.intersection(*[set(r) for r in runs.values()]))
    if a.exclude:
        drop = set(Path(a.exclude).read_text().split())
        common = [c for c in common if c not in drop]
        print(f'sensitivity analysis: {len(drop & set(runs[next(iter(runs))]))} case(s) excluded, n = {len(common)}')
    for lab, r in runs.items():
        if len(r) != len(common):
            print(f'WARNING: {lab} has {len(r)} cases, {len(common)} shared cases used')
    labels = list(runs)
    if a.pairs:
        pairs = [tuple(p.split(':', 1)) for p in a.pairs]
    else:
        ref = a.ref or labels[0]
        pairs = [(lab, ref) for lab in labels if lab != ref]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    val = lambda lab, m: np.array([float(runs[lab][c][m]) for c in common])

    fin = lambda v: v[np.isfinite(v)]
    with open(out / f'{a.name}_summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'n'] + [f'{m}_{s}' for m in a.metrics for s in ('mean', 'sd', 'n')])
        for lab in labels:
            row = [lab, len(common)]
            for m in a.metrics:
                v = fin(val(lab, m))
                row += [f'{v.mean():.4f}' if len(v) else 'nan', f'{v.std(ddof=1):.4f}' if len(v) > 1 else 'nan',
                        len(v)]
            w.writerow(row)
    tests = []
    for m in a.metrics:
        for A, B in pairs:
            va, vb = val(A, m), val(B, m)
            ok = np.isfinite(va) & np.isfinite(vb)          # pairwise: both models finite for that subject
            va, vb = va[ok], vb[ok]
            d = va - vb
            n = len(d)
            fam = 'primary' if m in PRIMARY else 'secondary'
            if n < 2:
                tests.append(dict(metric=m, family=fam, A=A, B=B, n=n, mean_diff=float(d.mean()) if n else np.nan,
                                  ci_low=np.nan, ci_high=np.nan, wins_A=int((d > 0).sum()), p_t=np.nan,
                                  p_wilcoxon=np.nan))
                continue
            se = d.std(ddof=1) / np.sqrt(n)
            tcrit = stats.t.ppf(0.975, n - 1)
            p_t = stats.ttest_rel(va, vb).pvalue if np.any(d != d[0]) else (1.0 if d[0] == 0 else 0.0)
            p_w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            tests.append(dict(metric=m, family=fam, A=A, B=B, n=n, mean_diff=d.mean(), ci_low=d.mean() - tcrit * se,
                              ci_high=d.mean() + tcrit * se, wins_A=int((d > 0).sum()), p_t=p_t, p_wilcoxon=p_w))
    for fam in ('primary', 'secondary'):
        idx = [i for i, t in enumerate(tests) if t['family'] == fam]
        adj = holm([tests[i]['p_wilcoxon'] for i in idx])
        adj_t = holm([tests[i]['p_t'] for i in idx])
        for i, h, ht in zip(idx, adj, adj_t):
            tests[i]['p_wilcoxon_holm'], tests[i]['p_t_holm'] = h, ht
    with open(out / f'{a.name}_tests.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0]))
        w.writeheader()
        w.writerows(tests)

    lines = [r'\begin{tabular}{l' + 'c' * len(a.metrics) + '}', r'\toprule',
             'Model & ' + ' & '.join(m.replace('_', r'\_') for m in a.metrics) + r' \\', r'\midrule']
    pm = ' $\\pm$ '
    for lab in labels:
        cells = []
        for m in a.metrics:
            dg = 4 if 'ssim' in m else 2
            v = fin(val(lab, m))
            cells.append(f'{v.mean():.{dg}f}{pm}{v.std(ddof=1):.{dg}f}' if len(v) > 1 else '--')
        lines.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', '', r'\begin{tabular}{llccc}', r'\toprule',
              r'Metric & Comparison & $\Delta$ [95\% CI] & wins & $p_{\mathrm{Holm}}$ (Wilcoxon) \\', r'\midrule']
    for t in tests:
        dg = 4 if 'ssim' in t['metric'] else 2
        mname = t['metric'].replace('_', '\\_')
        lines.append(f"{mname} & {t['A']} vs {t['B']} & "
                     f"{t['mean_diff']:+.{dg}f} [{t['ci_low']:+.{dg}f}, {t['ci_high']:+.{dg}f}] & "
                     f"{t['wins_A']}/{t['n']} & {fmt_p(t['p_wilcoxon_holm'])} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    (out / f'{a.name}.tex').write_text('\n'.join(lines) + '\n')
    for t in tests:
        print(f"{t['metric']:12s} {t['A']} - {t['B']}: {t['mean_diff']:+.4f} "
              f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] wins {t['wins_A']}/{t['n']} "
              f"p_holm(W)={fmt_p(t['p_wilcoxon_holm'])}")


if __name__ == '__main__':
    main()
