#!/usr/bin/env python3
"""Convergence rule and extended-budget runs.

Rule: a finished run whose best validation PSNR (brain mask) in the last 10 epochs exceeds the best of
all earlier epochs by more than 0.1 dB has not converged within the common budget of 60 epochs. It gets an
extended run of 180 epochs in total, reported as a sensitivity analysis; the 60-epoch run stays the primary
result. The rule applies alike to every trained model of the main comparisons (baselines and proposed
models; see is_main).

The learning-rate schedule (StepLR every 9 epochs) does not depend on the total number of epochs, so a
180-epoch run equals the 60-epoch run continued from its epoch-60 state (weights, optimizer, scheduler,
loss scaler and all random-number states are restored by xdl.train). The extension therefore copies that
state to runs/<name>_ext and continues there; runs/<name> is not modified.

  python scripts/extend_runs.py            # report only (all finished runs)
  python scripts/extend_runs.py --main-only --apply   # as used by run_queue.py --extend
  python scripts/extend_runs.py --apply    # + write configs/runs/<name>_ext.yaml, prepare runs/<name>_ext,
                                           #   append to configs/runlists/E.txt
"""
import argparse
import csv
import shutil
from pathlib import Path

WINDOW, THRESH, BUDGET, EXT_EPOCHS = 10, 0.1, 60, 180


def is_main(name, configs='configs'):
    """Scope: models of the main comparison tables = list P and the Gaussian versions of the
    main models (names ending in _gauss). Ablations (guidance subsets, branches, noise sweep, noisy guidance,
    thresholds, unique inputs) and seed repeats are compared with their own 60-epoch reference model."""
    plist = Path(configs) / 'runlists' / 'P.txt'
    return name in plist.read_text().split() or name.endswith('_gauss')


def gain(logf, window):
    v = [float(r['val_psnr']) for r in csv.DictReader(open(logf))]
    if len(v) <= window:
        return len(v), (max(v) if v else float('nan')), float('nan')
    return len(v), max(v), max(v[-window:]) - max(v[:-window])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-dir', default='runs')
    ap.add_argument('--configs', default='configs')
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--budget', type=int, default=BUDGET)
    ap.add_argument('--window', type=int, default=WINDOW)
    ap.add_argument('--ext-epochs', type=int, default=EXT_EPOCHS)
    ap.add_argument('--thresh', type=float, default=THRESH, help='for tests only')
    ap.add_argument('--main-only', action='store_true', help='only runs of the main comparison tables')
    a = ap.parse_args()
    apply_rule(a)


def apply_rule(a):
    """Returns the names of newly prepared extension runs."""
    new = []
    runs, cfgs = Path(a.runs_dir), Path(a.configs)
    listf = cfgs / 'runlists' / 'E.txt'
    listed = listf.read_text().split() if listf.exists() else []
    for d in sorted(p for p in runs.iterdir() if p.is_dir() and not p.name.endswith('_ext')):
        logf = d / 'log.csv'
        if not (d / 'DONE').exists() or not logf.exists():
            continue
        if getattr(a, 'main_only', False) and not is_main(d.name, a.configs):
            continue
        n, best, g = gain(logf, a.window)
        if n != a.budget:
            print(f'{d.name:24s} {n} epochs (not {a.budget}), skipped')
            continue
        ext = g > a.thresh
        print(f'{d.name:24s} best {best:6.2f}  gain last {a.window} ep {g:+.3f}  {"EXTEND" if ext else ""}')
        if not (ext and a.apply):
            continue
        name = d.name + '_ext'
        src_cfg = cfgs / 'runs' / f'{d.name}.yaml'
        if not src_cfg.exists():
            print(f'  no config {src_cfg}, skipped')
            continue
        (cfgs / 'runs' / f'{name}.yaml').write_text(
            f'# {d.name} continued to {a.ext_epochs} epochs (convergence rule, sensitivity analysis)\n'
            f'_base_: {d.name}.yaml\nname: {name}\nlist: E\n'
            f'note: {d.name} continued from epoch {a.budget} to {a.ext_epochs} (convergence rule of 17 Dec 2026)\n'
            f'train:\n  epochs: {a.ext_epochs}\n')
        out = runs / name
        if out.exists():
            print(f'  {out} exists, left as is')
        else:
            out.mkdir()
            for f in ('last.pth', 'best.pth', 'log.csv', 'env.json'):
                shutil.copy2(d / f, out / f)
            print(f'  prepared {out} (continues at epoch {a.budget + 1})')
        if name not in listed:
            listed.append(name)
            new.append(name)
    if a.apply:
        listf.write_text(''.join(n + '\n' for n in listed))
        print(f'{listf}: {len(listed)} runs')
    return new


if __name__ == '__main__':
    main()
