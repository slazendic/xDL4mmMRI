"""Known-answer checks for xdl.stats (python -m tests.test_stats).

1. Holm adjustment against a hand-computed example; NaN p-values are ignored and stay NaN.
2. Non-finite values (tumour PSNR of subjects without tumour) are dropped pairwise, n is reported,
   and the mean difference equals the one on the finite subjects.
3. Holm families: primary endpoints (psnr_brain, ssim_brain) and secondary metrics are adjusted separately.
"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from xdl.stats import holm


def check(name, ok):
    print(f'{name:66s} {"OK" if ok else "FAIL"}')
    if not ok:
        raise SystemExit(1)


def write(path, ids, cols):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case_id'] + list(cols))
        for i, c in enumerate(ids):
            w.writerow([c] + [cols[k][i] for k in cols])


def main():
    check('holm: [0.01, 0.04, 0.03] -> [0.03, 0.06, 0.06]', np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]))
    h = holm([0.01, np.nan, 0.04])
    check('holm: NaN ignored (m = 2) and kept as NaN', np.isnan(h[1]) and np.allclose(h[[0, 2]], [0.02, 0.04]))

    rng = np.random.default_rng(0)
    n = 40
    ids = [f'S{i:03d}' for i in range(n)]
    base = rng.normal(30, 1, n)
    A = {'psnr_brain': base + 0.5 + rng.normal(0, 0.1, n), 'ssim_brain': rng.uniform(0.9, 0.95, n),
         'psnr': base + rng.normal(0, 0.1, n), 'psnr_tumour': base + 1.0}
    B = {'psnr_brain': base, 'ssim_brain': rng.uniform(0.9, 0.95, n), 'psnr': base, 'psnr_tumour': base.copy()}
    A['psnr_tumour'][:3] = np.nan          # three subjects without tumour (NaN in both models)
    B['psnr_tumour'][:3] = np.nan
    B['psnr_tumour'][3] = np.inf           # and one non-finite value in one model only
    tmp = Path(tempfile.mkdtemp())
    write(tmp / 'a.csv', ids, A)
    write(tmp / 'b.csv', ids, B)
    metrics = ['psnr_brain', 'ssim_brain', 'psnr', 'psnr_tumour']
    r = subprocess.run([sys.executable, '-m', 'xdl.stats', '--name', 't', '--out', str(tmp), '--run',
                        f'A={tmp / "a.csv"}', '--run', f'B={tmp / "b.csv"}', '--pairs', 'A:B',
                        '--metrics', *metrics], capture_output=True, text=True)
    check('stats runs with NaN/inf values', r.returncode == 0)
    rows = {t['metric']: t for t in csv.DictReader(open(tmp / 't_tests.csv'))}
    check('tumour: pairwise n = 40 - 3 (NaN) - 1 (inf) = 36', int(rows['psnr_tumour']['n']) == 36)
    check('tumour: mean difference on finite subjects = 1.0', np.isclose(float(rows['psnr_tumour']['mean_diff']), 1.0))
    check('psnr_brain: n = 40', int(rows['psnr_brain']['n']) == 40)
    check('families: primary = psnr_brain, ssim_brain; secondary = the rest',
          [rows[m]['family'] for m in metrics] == ['primary', 'primary', 'secondary', 'secondary'])
    pw = {m: float(rows[m]['p_wilcoxon']) for m in metrics}
    exp_primary = holm([pw['psnr_brain'], pw['ssim_brain']])
    exp_secondary = holm([pw['psnr'], pw['psnr_tumour']])
    got = [float(rows[m]['p_wilcoxon_holm']) for m in metrics]
    check('Holm adjusted within each family separately', np.allclose(got, list(exp_primary) + list(exp_secondary)))
    summ = list(csv.DictReader(open(tmp / 't_summary.csv')))
    check('summary: per-metric n of finite values reported (A tumour: 37)',
          int(summ[0]['psnr_tumour_n']) == 37 and np.isclose(float(summ[0]['psnr_tumour_mean']),
                                                              np.nanmean(A['psnr_tumour'])))
    check('LaTeX table written without NaN text', 'nan' not in (tmp / 't.tex').read_text())
    print('ALL STATS CHECKS PASSED')


if __name__ == '__main__':
    main()
