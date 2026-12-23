#!/usr/bin/env python3
"""Objective along the unfolded iterations (Supplementary Materials), from the traces written by xdl/analyze.py.

Reads runs/<run>/analysis/iterations/objective_trace.csv (data-fit and l1 terms of the hierarchical objective after
every iteration, traced test subjects, K = 1..16; the networks were trained with K = 4) and writes the mean over the
traced subjects per run, module and iteration.

  python scripts/objective_summary.py [--runs-dir runs] [--out results/stats/objective_summary.csv]
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

RUNS = ['dn_ml3_cnn', 'dn_ml3_cnn_res', 'dn_ml3_lin', 'sr_ml1_lin', 'sr_ml3_lin', 'sr_ml3_lin_res']
QUANTITIES = ('fit_gamma_hat', 'fit_gamma', 'l1_gamma', 'consistency')


def summarise(run, rows):
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r['module'], int(r['iteration']))
        for q in QUANTITIES:
            agg[key][q].append(float(r[q]))
    out = []
    for (module, k), d in sorted(agg.items()):
        out.append({'run': run, 'module': module, 'iteration': k, 'n_cases': len(d['fit_gamma']),
                    **{f'{q}_mean': sum(v) / len(v) for q, v in d.items()}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-dir', default='runs')
    ap.add_argument('--out', default='results/stats/objective_summary.csv')
    a = ap.parse_args()
    rows_out = []
    for run in RUNS:
        p = Path(a.runs_dir) / run / 'analysis' / 'iterations' / 'objective_trace.csv'
        if not p.exists():
            print(f'{run}: no {p}')
            continue
        with open(p) as f:
            rows_out += summarise(run, list(csv.DictReader(f)))
    if not rows_out:
        raise SystemExit('no objective traces found')
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(f'written {out} ({len(rows_out)} rows)')


if __name__ == '__main__':
    main()
