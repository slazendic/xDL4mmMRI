#!/usr/bin/env python3
"""After training: all evaluations, analyses and statistics tables. Idempotent (skips work
that exists; --force redoes it). Runs that are not finished are skipped with a note.

  python scripts/postprocess.py [--runs-dir runs] [--device auto] [--steps eval analyze tables]

Takes ~1-2 h on one GPU for all runs (most time in the guidance analysis of the ML3 models).
"""
import argparse
import subprocess
import sys
from pathlib import Path

PY = [sys.executable, '-m']
LEVELS = ['0.1', '0.25', '0.5', '0.75']

# which analyses for which runs
GUIDANCE = ['dn_ml3_cnn', 'dn_ml3_cnn_own', 'dn_ml3_cnn_res', 'dn_cunet3d_cnn', 'dn_cunet3d_cnn_res', 'dn_unet4', 'sr_ml3_lin', 'sr_ml3_lin_own',
            'sr_ml3_lin_res', 'sr_ml1_lin', 'sr_cunet3d_lin', 'sr_cunet3d_lin_res', 'sr_unet4']
ML_RUNS_PREFIX = ('dn_ml', 'sr_ml')
ITERATIONS = ['dn_ml3_cnn', 'dn_ml3_cnn_res', 'dn_ml3_lin', 'sr_ml3_lin', 'sr_ml3_lin_res', 'sr_ml1_lin']
COMPONENTS = ['dn_ml3_cnn', 'dn_ml3_cnn_res', 'dn_cunet3d_cnn', 'dn_cunet3d_cnn_res', 'sr_ml3_lin', 'sr_ml3_lin_res',
              'sr_ml1_lin', 'sr_cunet3d_lin', 'sr_cunet3d_lin_res']

# statistics families. A run spec is 'run' (its own training noise type, sigma 0.25),
# 'run@gaussian' / 'run@rician' (other noise type) or 'run@type@level'.
M = ['psnr_brain', 'ssim_brain', 'psnr', 'ssim', 'psnr_tumour']  # primary endpoint first
DN_BASE = {'Noisy': 'dn_noisy', 'Wavelet3D': 'dn_wavelet3d', 'BM3D': 'dn_bm3d', 'DnCNN-3D': 'dn_dncnn3d',
           'DRUNet-3D': 'dn_drunet3d', 'UNet-3D': 'dn_unet1'}
DN_BASE_G = {'Noisy': 'dn_noisy@gaussian', 'Wavelet3D': 'dn_wavelet3d_gauss', 'BM3D': 'dn_bm3d_gauss',
             'DnCNN-3D': 'dn_dncnn3d_gauss', 'DRUNet-3D': 'dn_drunet3d_gauss', 'UNet-3D': 'dn_unet1_gauss'}
LEARNED = ['DnCNN-3D', 'DRUNet-3D', 'UNet-3D']
TABLES = {
    # ablation: residual output + zero-initialised decoder (-R) on both architectures,
    # against the degraded input and the conventional / learned baselines
    'dn_residual': ({'Noisy': 'dn_noisy', 'Wavelet3D': 'dn_wavelet3d', 'BM3D': 'dn_bm3d', 'UNet-3D (4 ch)': 'dn_unet4',
                     '3D CU-Net': 'dn_cunet3d_cnn', '3D CU-Net + res': 'dn_cunet3d_cnn_res',
                     'ML3-CU-Net 3D': 'dn_ml3_cnn', 'ML3-CU-Net 3D + res': 'dn_ml3_cnn_res'},
                    ['3D CU-Net + res:3D CU-Net', 'ML3-CU-Net 3D + res:ML3-CU-Net 3D',
                     '3D CU-Net:Noisy', '3D CU-Net + res:Noisy', 'ML3-CU-Net 3D:Noisy', 'ML3-CU-Net 3D + res:Noisy',
                     '3D CU-Net + res:BM3D', 'ML3-CU-Net 3D + res:BM3D',
                     '3D CU-Net + res:UNet-3D (4 ch)', 'ML3-CU-Net 3D + res:UNet-3D (4 ch)',
                     'ML3-CU-Net 3D + res:3D CU-Net + res'], M),
    'sr_residual': ({'Nearest': 'sr_nearest', 'Trilinear (input)': 'sr_trilinear', 'Cubic': 'sr_cubic',
                     'SRResNet': 'sr_srresnet', 'UNet-3D (4 ch)': 'sr_unet4',
                     '3D CU-Net': 'sr_cunet3d_lin', '3D CU-Net + res': 'sr_cunet3d_lin_res',
                     'ML3-CU-Net 3D': 'sr_ml3_lin', 'ML3-CU-Net 3D + res': 'sr_ml3_lin_res'},
                    ['3D CU-Net + res:3D CU-Net', 'ML3-CU-Net 3D + res:ML3-CU-Net 3D',
                     '3D CU-Net:Trilinear (input)', '3D CU-Net + res:Trilinear (input)',
                     'ML3-CU-Net 3D:Trilinear (input)', 'ML3-CU-Net 3D + res:Trilinear (input)',
                     '3D CU-Net + res:Cubic', 'ML3-CU-Net 3D + res:Cubic',
                     '3D CU-Net + res:SRResNet', 'ML3-CU-Net 3D + res:SRResNet',
                     '3D CU-Net + res:UNet-3D (4 ch)', 'ML3-CU-Net 3D + res:UNet-3D (4 ch)',
                     'ML3-CU-Net 3D + res:3D CU-Net + res'], M),
    # main denoising table (Rician noise)
    'dn_main': ({**DN_BASE, 'UNet-3D (4 ch)': 'dn_unet4', '3D CU-Net': 'dn_cunet3d_cnn', 'ML3-CU-Net 3D': 'dn_ml3_cnn'},
                ['ML3-CU-Net 3D:3D CU-Net'] + [f'3D CU-Net:{b}' for b in LEARNED + ['UNet-3D (4 ch)']] +
                [f'ML3-CU-Net 3D:{b}' for b in LEARNED + ['UNet-3D (4 ch)']] + ['UNet-3D (4 ch):UNet-3D'], M),
    # same table under Gaussian noise (Supplementary)
    'dn_main_gauss': ({**DN_BASE_G, 'UNet-3D (4 ch)': 'dn_unet4_gauss', '3D CU-Net': 'dn_cunet3d_cnn_gauss',
                       'ML3-CU-Net 3D': 'dn_ml3_cnn_gauss', '3D CU-Net + res': 'dn_cunet3d_cnn_res_gauss',
                       'ML3-CU-Net 3D + res': 'dn_ml3_cnn_res_gauss'},
                      ['ML3-CU-Net 3D:3D CU-Net'] + [f'3D CU-Net:{b}' for b in LEARNED + ['UNet-3D (4 ch)']] +
                      [f'ML3-CU-Net 3D:{b}' for b in LEARNED + ['UNet-3D (4 ch)']] + ['UNet-3D (4 ch):UNet-3D'] +
                      ['3D CU-Net + res:3D CU-Net', 'ML3-CU-Net 3D + res:ML3-CU-Net 3D',
                       '3D CU-Net + res:UNet-3D (4 ch)', 'ML3-CU-Net 3D + res:UNet-3D (4 ch)'], M),
    # depth and initialization
    'dn_depth': ({'L=1 linear': 'dn_ml1_lin', 'L=2 linear': 'dn_ml2_lin', 'L=3 linear': 'dn_ml3_lin', 'L=3 CNN': 'dn_ml3_cnn'},
                 ['L=2 linear:L=1 linear', 'L=3 linear:L=2 linear', 'L=3 linear:L=1 linear', 'L=3 CNN:L=3 linear'], M),
    'dn_noisy_guidance': ({'3D CU-Net clean': 'dn_cunet3d_cnn', '3D CU-Net noisy': 'dn_cunet3d_cnn_noisyguid',
                           'ML3 clean': 'dn_ml3_cnn', 'ML3 noisy': 'dn_ml3_cnn_noisyguid',
                           'UNet-3D (4 ch) clean': 'dn_unet4', 'UNet-3D (4 ch) noisy': 'dn_unet4_noisyguid'},
                          ['3D CU-Net noisy:3D CU-Net clean', 'ML3 noisy:ML3 clean', 'ML3 noisy:3D CU-Net noisy',
                           'UNet-3D (4 ch) noisy:UNet-3D (4 ch) clean', 'ML3 noisy:UNet-3D (4 ch) noisy',
                           '3D CU-Net noisy:UNet-3D (4 ch) noisy'], M),
    'dn_guidance_subsets': ({'T1+T1ce+T2': 'dn_cunet3d_cnn', 'none': 'dn_cunet3d_target', 'T1': 'dn_cunet3d_g_t1',
                             'T1ce': 'dn_cunet3d_g_t1ce', 'T2': 'dn_cunet3d_g_t2', 'T1+T1ce': 'dn_cunet3d_g_t1_t1ce',
                             'T1+T2': 'dn_cunet3d_g_t1_t2', 'T1ce+T2': 'dn_cunet3d_g_t1ce_t2'},
                            [f'T1+T1ce+T2:{k}' for k in ('none', 'T1', 'T1ce', 'T2', 'T1+T1ce', 'T1+T2', 'T1ce+T2')], M),
    'dn_branches': ({'both': 'dn_cunet3d_cnn', 'common only': 'dn_cunet3d_common', 'unique only': 'dn_cunet3d_unique'},
                    ['both:common only', 'both:unique only'], M),
    'dn_thresholds': ({'ML3, free thresholds': 'dn_ml3_cnn', 'ML3, non-negative thresholds': 'dn_ml3_cnn_nonneg'},
                      ['ML3, non-negative thresholds:ML3, free thresholds'], M),
    'dn_unique_inputs': ({'all contrasts': 'dn_ml3_cnn', 'own contrast': 'dn_ml3_cnn_own'},
                         ['all contrasts:own contrast'], M),
    # main super-resolution table (interpolation baselines under the same degradation)
    'sr_main': ({'Nearest': 'sr_nearest', 'Trilinear': 'sr_trilinear', 'Cubic': 'sr_cubic', 'SRResNet': 'sr_srresnet',
                 'UNet-3D': 'sr_unet1', 'UNet-3D (4 ch)': 'sr_unet4', '3D CU-Net': 'sr_cunet3d_lin',
                 'ML-CU-Net 3D': 'sr_ml1_lin', 'ML3-CU-Net 3D': 'sr_ml3_lin'},
                ['ML-CU-Net 3D:3D CU-Net', 'ML3-CU-Net 3D:3D CU-Net', 'ML3-CU-Net 3D:ML-CU-Net 3D',
                 '3D CU-Net:SRResNet', '3D CU-Net:Cubic', 'ML3-CU-Net 3D:UNet-3D (4 ch)',
                 'ML-CU-Net 3D:UNet-3D (4 ch)', 'UNet-3D (4 ch):UNet-3D'], M),
    'sr_branches': ({'both': 'sr_cunet3d_lin', 'no guidance': 'sr_cunet3d_target', 'common only': 'sr_cunet3d_common',
                     'unique only': 'sr_cunet3d_unique'}, ['both:no guidance', 'both:common only', 'both:unique only'], M),
    'sr_depth': ({'3D CU-Net': 'sr_cunet3d_lin', 'L=1': 'sr_ml1_lin', 'L=2': 'sr_ml2_lin', 'L=3': 'sr_ml3_lin'},
                 ['L=1:3D CU-Net', 'L=2:L=1', 'L=3:L=2', 'L=3:L=1'], M),
}


# Two further table groups:
# (1) "<table>_conv": the same tables with every model at its extended budget (the 180-epoch run <name>_ext
#     where the convergence rule extended it, otherwise the 60-epoch run): sensitivity to the training budget.
# (2) "dn_robust_sigma<s>": the dn_main comparisons at the other test noise levels (models trained at 0.25;
#     the non-blind DRUNet-3D and BM3D receive the true sigma): robustness, with paired statistics.
# Note: _conv looks for the extended runs in ./runs (the default --runs-dir).
def _conv(r):
    name = r.split('@')[0]
    return r.replace(name, name + '_ext', 1) if (Path('runs') / (name + '_ext') / 'DONE').exists() else r


for _t in ('dn_main', 'sr_main', 'dn_residual', 'sr_residual', 'dn_depth', 'sr_depth'):
    _lab, _pairs, _m = TABLES[_t]
    TABLES[_t + '_conv'] = ({k: _conv(v) for k, v in _lab.items()}, _pairs, _m)
for _base, _pre in (('dn_main', 'dn_robust'), ('dn_residual', 'dn_residual_robust')):
    for _lv in ('0.1', '0.5', '0.75'):
        for _sfx, _f in (('', lambda r: r), ('_conv', _conv)):
            _lab, _pairs, _m = TABLES[_base]
            TABLES[f'{_pre}_sigma{_lv}{_sfx}'] = ({k: _f(v) + f'@rician@{_lv}' for k, v in _lab.items()}, _pairs, _m)
TABLES['sr_unique_inputs'] = ({'all contrasts': 'sr_ml3_lin', 'own contrast': 'sr_ml3_lin_own'},
                              ['all contrasts:own contrast'], M)

SENSITIVITY = ('dn_main', 'dn_main_gauss', 'dn_residual', 'sr_main', 'sr_residual', 'dn_depth', 'sr_depth')


def sh(cmd):
    print('+', ' '.join(cmd), flush=True)
    return subprocess.run(cmd).returncode == 0


def done(run):
    return (run / 'DONE').exists()


def load_cfg(name):
    sys.path.insert(0, '.')
    from xdl.config import load_config
    return load_config(f'configs/runs/{name}.yaml')


def current(path):
    """per_case.csv exists AND was computed with the current metric definition (raw magnitude scale)."""
    sj = path.parent / 'summary.json'
    if not path.exists() or not sj.exists():
        return False
    import json
    return json.loads(sj.read_text()).get('metric_scale') == 'raw'


def per_case(runs, spec, which='best'):
    parts = spec.split('@')
    name = parts[0]
    cfg = load_cfg(name)
    trained = cfg['model']['arch'] not in NO_TRAINING
    tag = f'test_{which if trained else "none"}'
    if cfg['data']['task'] == 'denoise':
        nt = parts[1] if len(parts) > 1 else cfg['data'].get('noise_type', 'rician')
        lv = parts[2] if len(parts) > 2 else f"{cfg['data'].get('noise_level', 0.25):g}"
        tag += f'_{nt}_sigma{float(lv):g}'
    return runs / name / 'eval' / tag / 'per_case.csv'


NO_TRAINING = ('identity', 'wavelet3d', 'bm3d')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-dir', default='runs')
    ap.add_argument('--out', default='results/stats')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--steps', nargs='+', default=['eval', 'analyze', 'tables'])
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--overrides', nargs='*', default=[],
                    help='data overrides for the no-training baselines, e.g. data.root=data/prepared')
    a = ap.parse_args()
    runs = Path(a.runs_dir)
    dev = ['--device', a.device]
    names = sorted(p.stem for p in Path('configs/runs').glob('*.yaml'))
    skipped = []

    if 'eval' in a.steps:
        for n in names:
            cfg = load_cfg(n)
            dn = cfg['data']['task'] == 'denoise'
            if cfg['model']['arch'] in NO_TRAINING:
                if a.force or not current(per_case(runs, n)) or (n == 'dn_noisy' and not current(per_case(runs, 'dn_noisy@gaussian'))):
                    types = ['rician', 'gaussian'] if n == 'dn_noisy' else [cfg['data'].get('noise_type', 'rician')]
                    extra = ['--noise-types', *types, '--noise-levels', *LEVELS] if dn else []
                    sh(PY + ['xdl.evaluate', '--config', f'configs/runs/{n}.yaml', *a.overrides,
                             '--runs-dir', str(runs), '--save-recon', *extra, *dev])
                continue
            if not done(runs / n):
                skipped.append(n)
                continue
            if not a.force and current(per_case(runs, n)):
                continue
            extra = ['--noise-levels', *LEVELS] if dn else []
            sh(PY + ['xdl.evaluate', '--run', str(runs / n), '--save-recon', '--components', *extra, *dev])
            sh(PY + ['xdl.evaluate', '--run', str(runs / n), '--which', 'final', *dev])

    if 'analyze' in a.steps:
        jobs = []
        for n in names:
            if not done(runs / n):
                continue
            jobs.append(('profile', n))
            if '_gauss' in n or '_noisyguid' in n or (n[-3:].isdigit() and n[-4] in 'rg'):
                continue  # secondary variants: profile only
            if n.startswith(ML_RUNS_PREFIX):
                jobs += [('thresholds', n), ('spectral', n)]
            if n.startswith(('dn_cunet3d', 'sr_cunet3d')):
                jobs.append(('thresholds', n))
            if n in GUIDANCE:
                jobs += [('guidance', n), ('sensitivity', n)]
            if n in ITERATIONS:
                jobs.append(('iterations', n))
            if n in COMPONENTS:
                jobs.append(('components', n))
        for cmd, n in jobs:
            outdir = runs / n / 'analysis' / cmd
            marker = outdir / ('spectral.csv' if cmd == 'spectral' else 'summary.json')
            if not a.force and marker.exists():
                continue
            sh(PY + ['xdl.analyze', cmd, '--run', str(runs / n), *dev])

    if 'tables' in a.steps:
        for tname, (labels, pairs, metrics) in TABLES.items():
            paths = {lab: per_case(runs, r) for lab, r in labels.items()}
            missing = [str(p) for p in paths.values() if not current(p)]  # absent or old metric scale
            if missing:
                print(f'[tables] skip {tname}: missing {len(missing)} result(s), e.g. {missing[0]}')
                continue
            cmd = PY + ['xdl.stats', '--name', tname, '--out', a.out, '--metrics', *metrics, '--pairs', *pairs]
            for lab, p in paths.items():
                cmd += ['--run', f'{lab}={p}']
            sh(cmd)
            # pre-specified sensitivity analysis: without test subjects whose contrasts cover the head unequally
            excl = Path(load_cfg(next(iter(labels.values())).split('@')[0])['data']['root']) / 'partial_coverage.txt'
            if tname in SENSITIVITY and excl.exists() and excl.read_text().strip():
                sens = cmd + ['--exclude', str(excl)]
                sens[sens.index('--name') + 1] = tname + '_fullcoverage'
                sh(sens)
        # noise sweep and seeds: summary only
        sh([sys.executable, 'scripts/summarise_extra.py', '--runs-dir', str(runs), '--out', a.out])
    if skipped:
        print('\nnot finished (skipped):', ' '.join(skipped))


if __name__ == '__main__':
    main()
