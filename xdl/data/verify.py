"""Verify a prepared dataset before any training. Exits with code 1 if a check fails.

  python -m xdl.data.verify data/prepared [--expect TRAIN VAL TEST]

Checks
  1. split files vs manifest; no subject ID in two splits; expected sizes
  2. every file present, checksum matches checksums.sha256
  3. per subject: keys, shapes (11,95,75), dtypes, finite, non-negative intensities,
     brain mask coverage, tumour inside brain, every contrast non-zero inside brain
  4. image-level leakage: exact duplicates (hash of every array) and near duplicates
     (Pearson correlation of brain-standardised volumes, all subject pairs, per contrast)
Writes <root>/verify_report.json and <root>/verify_pairs_top.csv (most similar pairs).
"""
import argparse
import csv
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

MODS = ('flair', 't1', 't1ce', 't2')
SHAPE = (11, 95, 75)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--expect', type=int, nargs=3, default=None, metavar=('TRAIN', 'VAL', 'TEST'),
                    help='expected split sizes (default: only check against the manifest)')
    ap.add_argument('--near-dup', type=float, default=0.99, help='flag pairs with correlation above this')
    a = ap.parse_args()
    root, fails, warns = a.root, [], []
    man = json.loads((root / 'manifest.json').read_text())
    splits = {s: (root / f'{s}.txt').read_text().split() for s in ('train', 'val', 'test')}

    # 1. split integrity
    for s, ids in splits.items():
        if sorted(ids) != sorted(man['split_subject_ids'][s]):
            fails.append(f'{s}.txt differs from manifest')
        if len(ids) != len(set(ids)):
            fails.append(f'duplicate ID inside {s}')
    for s1, s2 in combinations(splits, 2):
        ov = set(splits[s1]) & set(splits[s2])
        if ov:
            fails.append(f'{len(ov)} subject IDs in both {s1} and {s2}: {sorted(ov)[:5]}')
    sizes = [len(splits[s]) for s in ('train', 'val', 'test')]
    if a.expect and man.get('limit') is None and sizes != a.expect:
        fails.append(f'split sizes {sizes}, expected {a.expect}')

    # 2. checksums
    sums = dict(line.split('  ')[::-1] for line in (root / 'checksums.sha256').read_text().split('\n') if line)
    # 3. per-subject content
    ids, split_of, vols, hashes, cover, partial, partial_ids = [], {}, {m: [] for m in MODS}, {}, [], [], []
    for s, lst in splits.items():
        for cid in lst:
            f = root / s / f'{cid}.npz'
            rel = f'{s}/{cid}.npz'
            if not f.exists():
                fails.append(f'missing {rel}')
                continue
            if rel not in sums or hashlib.sha256(f.read_bytes()).hexdigest() != sums[rel]:
                fails.append(f'checksum mismatch {rel}')
            z = np.load(f)
            need = set(MODS) | {'seg', 'wt', 'brain', 'brain_any'}
            if set(z.files) != need:
                fails.append(f'{rel}: keys {sorted(z.files)}')
                continue
            brain = z['brain']
            if brain.dtype != bool or z['wt'].dtype != bool:
                fails.append(f'{rel}: mask dtype')
            if (brain & ~z['brain_any']).any():
                fails.append(f'{rel}: brain not inside brain_any')
            part = 1 - brain.sum() / max(z['brain_any'].sum(), 1)
            if part > 0.10:
                partial.append(f'{rel} ({100 * part:.0f}% of union mask outside common coverage)')
                partial_ids.append(cid)
            cov = float(brain.mean())
            cover.append(cov)
            if cov < 0.2:
                warns.append(f'{rel}: brain mask covers only {cov:.2f} of the volume')
            n_out = int((z['wt'] & ~brain).sum())
            if n_out:
                warns.append(f'{rel}: {n_out} of {int(z["wt"].sum())} tumour voxels outside brain mask')
            for m in MODS:
                v = z[m]
                if v.shape != SHAPE or v.dtype != np.float32:
                    fails.append(f'{rel}: {m} shape/dtype {v.shape} {v.dtype}')
                    continue
                if not np.isfinite(v).all() or v.min() < 0:
                    fails.append(f'{rel}: {m} non-finite or negative')
                if brain.any() and (v[brain] <= 0).any():
                    fails.append(f'{rel}: {m} has zeros inside the common-coverage mask')
                hashes.setdefault(hashlib.sha1(v.tobytes()).hexdigest(), []).append(f'{rel}:{m}')
                x = v[brain]
                std = (v - x.mean()) / (x.std() + 1e-8) * brain
                vols[m].append(std.ravel().astype(np.float32))
            ids.append(cid)
            split_of[cid] = s

    # 4a. exact duplicates
    dups = [g for g in hashes.values() if len(g) > 1]
    if dups:
        fails.append(f'{len(dups)} exact duplicate arrays, e.g. {dups[0]}')
    # 4b. near duplicates (correlation over all pairs)
    top, maxcorr = [], {}
    for m in MODS:
        X = np.stack(vols[m])
        X -= X.mean(1, keepdims=True)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        C = X @ X.T
        np.fill_diagonal(C, -1)
        iu = np.triu_indices(len(ids), 1)
        c = C[iu]
        maxcorr[m] = float(c.max())
        for k in np.argsort(c)[::-1][:10]:
            i, j = iu[0][k], iu[1][k]
            top.append({'contrast': m, 'a': ids[i], 'split_a': split_of[ids[i]], 'b': ids[j],
                        'split_b': split_of[ids[j]], 'corr': float(c[k])})
        bad = [(ids[i], ids[j]) for i, j, v in zip(*iu, c) if v > a.near_dup]
        if bad:
            fails.append(f'{m}: {len(bad)} subject pairs with correlation > {a.near_dup}, e.g. {bad[0]}')
    with open(root / 'verify_pairs_top.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(top[0]))
        w.writeheader()
        w.writerows(sorted(top, key=lambda r: -r['corr']))

    rep = {'root': str(root), 'dataset': man.get('dataset', 'BraTS 2020'), 'split_sizes': dict(zip(('train', 'val', 'test'), sizes)),
           'subjects_checked': len(ids), 'id_overlap': 0 if not any('both' in x for x in fails) else 'FAIL',
           'exact_duplicate_arrays': len(dups), 'max_cross_subject_corr': maxcorr,
           'partial_coverage_subjects': partial,
           'brain_coverage_min_mean_max': [min(cover), float(np.mean(cover)), max(cover)] if cover else None,
           'failures': fails, 'warnings': warns, 'passed': not fails}
    (root / 'verify_report.json').write_text(json.dumps(rep, indent=2) + '\n')
    (root / 'partial_coverage.txt').write_text('\n'.join(partial_ids) + ('\n' if partial_ids else ''))
    print(json.dumps({k: v for k, v in rep.items() if k not in ('warnings',)}, indent=2))
    if warns:
        print(f'{len(warns)} warnings (see verify_report.json), first: {warns[0]}')
    print('VERIFY PASSED' if not fails else 'VERIFY FAILED')
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
