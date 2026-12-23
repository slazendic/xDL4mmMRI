"""Check that a prepared dataset matches the current preprocessing code, then write a freeze record.

  python -m xdl.data.check_frozen data/prepared --raw /path/to/BraTS2021_Training_Data [--n 3]

1. prints the preprocessing settings stored in manifest.json (dataset, slices, shape, spatial steps,
   intensity representation, masks, exclusions, split sizes) next to the values of the current code;
2. re-prepares n random subjects per split from the raw NIfTI files with the current code and compares
   every array (flair, t1, t1ce, t2, seg, wt, brain, brain_any) value by value with the stored files;
3. if everything matches, writes <root>/DATA_FREEZE.txt with the sha256 of manifest.json,
   checksums.sha256 and verify_report.json (keep it with the results).
Exit code 1 on any mismatch.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import prepare


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--raw', type=Path, required=True)
    ap.add_argument('--n', type=int, default=3, help='subjects re-prepared per split')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    man = json.loads((a.root / 'manifest.json').read_text())
    ok = True
    expected = {'slices': [prepare.SLICES.start, prepare.SLICES.stop], 'shape': list(prepare.SHAPE),
                'modalities': list(prepare.MODALITIES)}
    print('== settings in manifest.json (current code in brackets where it defines them)')
    for k in ('dataset', 'protocol', 'slices', 'shape', 'modalities', 'spatial', 'intensity', 'seg', 'brain',
              'brain_any', 'split', 'n_subjects', 'n_excluded', 'exclusion_file_sha256'):
        v = man.get(k)
        cur = expected.get(k)
        flag = '' if cur is None else ('  [OK]' if list(v) == cur else f'  [MISMATCH: code has {cur}]')
        ok &= 'MISMATCH' not in flag
        print(f'  {k:22s} {v}{flag}')
    print('  split sizes           ', {s: len(v) for s, v in man['split_subject_ids'].items()})
    if not (a.root / 'verify_report.json').exists() or not json.loads((a.root / 'verify_report.json').read_text())['passed']:
        print('verify_report.json missing or not passed: run python -m xdl.data.verify first')
        ok = False
    _, subjects = prepare.discover(a.raw)
    rng = np.random.default_rng(a.seed)
    print(f'== re-preparing {a.n} random subjects per split with the current code')
    for split, ids in man['split_subject_ids'].items():
        for cid in rng.choice(ids, size=min(a.n, len(ids)), replace=False):
            new, _ = prepare.process_subject(subjects[cid])
            with np.load(a.root / split / f'{cid}.npz') as z:
                old = {k: z[k] for k in z.files}
            bad = [k for k in new if k not in old or old[k].shape != new[k].shape or old[k].dtype != new[k].dtype
                   or not np.array_equal(old[k], new[k])]
            bad += [k for k in old if k not in new]
            print(f'  {split:5s} {cid}: ' + ('identical (all 8 arrays)' if not bad else f'DIFFERENT: {bad}'))
            ok &= not bad
    if not ok:
        print('CHECK FAILED: do not freeze; re-prepare the dataset with the current code')
        sys.exit(1)
    rec = [f'Data freeze record, {time.strftime("%Y-%m-%d %H:%M")}',
           f'dataset: {man.get("dataset")}, subjects: {man.get("n_subjects")}, excluded: {man.get("n_excluded")}',
           'split: ' + ', '.join(f'{s} {len(v)}' for s, v in man['split_subject_ids'].items()),
           f'sha256 manifest.json        {sha(a.root / "manifest.json")}',
           f'sha256 checksums.sha256     {sha(a.root / "checksums.sha256")}',
           f'sha256 verify_report.json   {sha(a.root / "verify_report.json")}',
           f're-prepared and identical: {a.n} random subjects per split']
    (a.root / 'DATA_FREEZE.txt').write_text('\n'.join(rec) + '\n')
    print('\n'.join(rec))
    print('CHECK PASSED: dataset frozen (DATA_FREEZE.txt)')


if __name__ == '__main__':
    main()
