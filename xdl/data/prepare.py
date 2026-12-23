"""Prepare the BraTS 2021 training set (BraTS 2020 is also read) for training and evaluation.

  * Slices, 2x2 block mean, rotation and crop as in the original article; subject-level split
    (two-stage GroupShuffleSplit, fixed seed, exact sizes), or read from an existing manifest.
  * Stores RAW magnitude intensities (no per-slice z-score), so that Rician noise
    and SR degradation are applied to magnitude data; standardisation happens in
    the dataset AFTER degradation.
  * Also stores the tumour segmentation and a brain mask.

Output (one folder per split):
  <out>/<split>/<case_id>.npz  with  flair, t1, t1ce, t2 (float32, 11x95x75),
                                     seg (uint8, nearest), wt (bool, whole tumour, >=50% of block),
                                     brain (bool, ALL four contrasts > 0 = common coverage),
                                     brain_any (bool, any contrast > 0)
  <out>/manifest.json, <out>/<split>.txt, <out>/checksums.sha256,
  <out>/prepare_report.csv (per subject and contrast: negative-voxel count and min, max)

Usage:
  python -m xdl.data.prepare --raw /path/BraTS2021_Training_Data --out data/prepared \
         --exclude exclusions_brats2021.txt --split-sizes 847 181 181
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MODALITIES = ('flair', 't1', 't1ce', 't2')
SLICES = slice(69, 80)
SHAPE = (11, 95, 75)


PATTERNS = {'BraTS 2020': 'BraTS20_Training_*', 'BraTS 2021': 'BraTS2021_*'}


def discover(root):
    import nibabel as nib
    found = {name: sorted(p for p in Path(root).rglob(pat) if p.is_dir()) for name, pat in PATTERNS.items()}
    found = {k: v for k, v in found.items() if v}
    if not found:
        raise SystemExit(f'No BraTS20_Training_* or BraTS2021_* subject folders under {root}')
    if len(found) > 1:
        raise SystemExit(f'Both BraTS 2020 and BraTS 2021 folders under {root}; point --raw at one dataset')
    dataset, subjects = next(iter(found.items()))
    print(f'{dataset}: {len(subjects)} subject folders')
    names = [s.name for s in subjects]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise SystemExit(f'{len(dup)} subject folders occur more than once under {root} '
                         f'(e.g. {dup[0]}: ' + ', '.join(str(s) for s in subjects if s.name == dup[0]) +
                         '). Point --raw at a single copy of the training data.')
    out = {}
    for s in subjects:
        files = {}
        for m in MODALITIES + ('seg',):
            hits = list(s.glob(f'{s.name}_{m}.nii')) + list(s.glob(f'{s.name}_{m}.nii.gz'))
            if m == 'seg' and not hits:  # BraTS20_Training_355 has a misnamed seg file
                hits = [h for h in s.glob('*.nii*') if 'seg' in h.name.lower()]
            if len(hits) != 1:
                raise SystemExit(f'{s.name}: expected one {m} file, found {len(hits)}')
            files[m] = hits[0]
        ref = nib.load(str(files['flair']))
        if ref.shape != (240, 240, 155):
            raise SystemExit(f'{s.name}: unexpected shape {ref.shape}')
        out[s.name] = files
    return dataset, out


def split_ids(ids, sizes=None):
    """Two-stage GroupShuffleSplit by subject ID, seed 0.
    sizes=None: proportions 85/15 then (70/85)/(15/85) (identical to reproduction_2026 split_ids).
    sizes=(n_train, n_val, n_test): exact counts, same algorithm and seed."""
    from sklearn.model_selection import GroupShuffleSplit
    ids = np.asarray(sorted(ids))
    if sizes:
        n_tr, n_va, n_te = sizes
        if n_tr + n_va + n_te != len(ids):
            raise SystemExit(f'--split-sizes {sizes} do not add up to {len(ids)} subjects')
        first = GroupShuffleSplit(n_splits=1, test_size=n_te, random_state=0)
    else:
        first = GroupShuffleSplit(n_splits=1, train_size=.85, random_state=0)
    tv, te = next(first.split(ids, groups=ids))
    trainval = ids[tv]
    second = (GroupShuffleSplit(n_splits=1, test_size=n_va, random_state=0) if sizes else
              GroupShuffleSplit(n_splits=1, train_size=.70 / .85, random_state=0))
    tr, va = next(second.split(trainval, groups=trainval))
    return {'train': sorted(trainval[tr].tolist()), 'val': sorted(trainval[va].tolist()),
            'test': sorted(ids[te].tolist())}


def geometry(stack):
    """(120,120,11) -> (11,95,75): axis to front, rot90 in-plane, crop of the original article."""
    s = np.moveaxis(stack, -1, 0)
    s = np.rot90(s, k=1, axes=(1, 2))[:, 10:105, 22:97]
    assert s.shape == SHAPE, s.shape
    return np.ascontiguousarray(s)


def reduce_mean(vol):
    st = np.asarray(vol[:, :, SLICES], dtype=np.float64)
    return st.reshape(120, 2, 120, 2, 11).mean(axis=(1, 3))


def process_subject(files):
    """Returns (arrays, stats). Negative raw intensities (interpolation artefacts present in
    some BraTS volumes) are set to 0 BEFORE the 2x2 averaging and counted in stats."""
    import nibabel as nib
    out, stats = {}, {}
    for m in MODALITIES:
        v = np.asarray(nib.load(str(files[m])).dataobj, dtype=np.float64)
        if not np.isfinite(v).all():
            raise ValueError(f'{m}: non-finite intensities')
        slab = v[:, :, SLICES]
        neg = slab < 0
        stats[m] = {'n_negative_in_slab': int(neg.sum()), 'min_in_slab': float(slab.min()),
                    'n_negative_whole_volume': int((v < 0).sum()), 'min_whole_volume': float(v.min()),
                    'max_in_slab': float(slab.max())}
        v = np.maximum(v, 0.0)
        out[m] = geometry(reduce_mean(v)).astype(np.float32)
    seg = np.asanyarray(nib.load(str(files['seg'])).dataobj)[:, :, SLICES].astype(np.uint8)
    out['seg'] = geometry(seg[::2, ::2, :]).astype(np.uint8)
    wt = (seg > 0).astype(np.float64).reshape(120, 2, 120, 2, 11).mean(axis=(1, 3)) >= 0.5
    out['wt'] = geometry(wt).astype(bool)
    pos = np.stack([out[m] > 0 for m in MODALITIES])
    out['brain'] = pos.all(axis=0)      # common coverage: every contrast has signal
    out['brain_any'] = pos.any(axis=0)  # union, kept for transparency
    n_any = max(int(out['brain_any'].sum()), 1)
    for m in MODALITIES:
        stats[m]['pct_of_union_mask_zero'] = round(100.0 * float(((out[m] == 0) & out['brain_any']).sum()) / n_any, 2)
    for m in MODALITIES:
        if not np.isfinite(out[m]).all() or out[m].min() < 0:
            raise ValueError(f'{m}: non-finite or negative after clipping (bug)')
    return out, stats


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--split-manifest', type=Path,
                    help='verified preprocessing_manifest.json (uses its split_subject_ids)')
    ap.add_argument('--limit', type=int, default=None, help='debug: only first N subjects per split')
    ap.add_argument('--split-sizes', type=int, nargs=3, default=None, metavar=('TRAIN', 'VAL', 'TEST'),
                    help='exact split sizes (default: 70/15/15 proportions)')
    ap.add_argument('--exclude', type=Path, default=None,
                    help='file with subject IDs to drop BEFORE splitting (one per line, optional "# reason")')
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f'{a.out} is not empty; use a fresh folder')
    dataset, subjects = discover(a.raw)
    excluded = {}
    if a.exclude:
        for line in a.exclude.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            cid, _, reason = line.partition('#')
            excluded[cid.strip()] = reason.strip()
        unknown = sorted(set(excluded) - set(subjects))
        if unknown:
            raise SystemExit(f'{len(unknown)} excluded IDs not found under --raw, e.g. {unknown[:3]}')
        subjects = {k: v for k, v in subjects.items() if k not in excluded}
        print(f'excluded before splitting: {len(excluded)} subjects (from {a.exclude}); {len(subjects)} remain')
    computed = split_ids(list(subjects), a.split_sizes)
    if a.split_manifest:
        splits = json.loads(a.split_manifest.read_text())['split_subject_ids']
        same = all(sorted(splits[k]) == computed[k] for k in computed)
        print('Split from manifest; identical to recomputed split:', same)
        if not same:
            raise SystemExit('The manifest split differs from the recomputed split. Stopping: check that '
                             '--raw and --split-manifest refer to the same training data.')
    else:
        splits = computed
    allids = [i for v in splits.values() for i in v]
    assert len(allids) == len(set(allids)), 'subject in two splits'
    missing = set(allids) - set(subjects)
    if missing:
        raise SystemExit(f'{len(missing)} split IDs not found under --raw, e.g. {sorted(missing)[:3]}')
    print({k: len(v) for k, v in splits.items()})
    a.out.mkdir(parents=True, exist_ok=True)
    sums, report = [], []
    for split, ids in splits.items():
        d = a.out / split
        d.mkdir()
        ids = ids[:a.limit] if a.limit else ids
        for n, cid in enumerate(ids, 1):
            try:
                arrs, st = process_subject(subjects[cid])
            except Exception as e:
                raise SystemExit(f'{cid}: {e}')
            for m, r in st.items():
                report.append({'case_id': cid, 'split': split, 'modality': m, **r})
                if r['n_negative_in_slab']:
                    print(f'  note: {cid} {m}: {r["n_negative_in_slab"]} negative voxels in slices 69-79 '
                          f'(min {r["min_in_slab"]:.3g}) set to 0')
            np.savez_compressed(d / f'{cid}.npz', **arrs)
            sums.append(f'{sha256(d / f"{cid}.npz")}  {split}/{cid}.npz')
            if n % 25 == 0 or n == len(ids):
                print(f'{split}: {n}/{len(ids)}')
        (a.out / f'{split}.txt').write_text('\n'.join(ids) + '\n')
    (a.out / 'checksums.sha256').write_text('\n'.join(sums) + '\n')
    import csv
    with open(a.out / 'prepare_report.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    negs = [r for r in report if r['n_negative_in_slab']]
    neg_summary = {'subject_modality_pairs_with_negatives_in_slab': len(negs),
                   'subjects': sorted({r['case_id'] for r in negs}),
                   'total_negative_voxels_in_slab': int(sum(r['n_negative_in_slab'] for r in negs)),
                   'most_negative_value': min([r['min_in_slab'] for r in negs], default=None)}
    print('negative raw intensities (set to 0):', neg_summary)
    fl = [r for r in report if r['modality'] == 'flair']
    cov_summary = {f'flair_missing_gt_{t}pct': {sp: sorted(r['case_id'] for r in fl if r['split'] == sp
                                                           and r['pct_of_union_mask_zero'] > t)
                                                for sp in ('train', 'val', 'test')} for t in (5, 10)}
    print('subjects whose FLAIR is zero on >10% of the union brain mask:', cov_summary['flair_missing_gt_10pct'])
    manifest = {
        'protocol': 'xdl2026_raw_magnitude',
        'source': f'{dataset} training NIfTI', 'dataset': dataset, 'n_subjects': len(subjects),
        'n_excluded': len(excluded), 'excluded': excluded,
        'exclusion_file': str(a.exclude) if a.exclude else None,
        'exclusion_file_sha256': sha256(a.exclude) if a.exclude else None,
        'slices': [69, 80], 'shape': SHAPE, 'modalities': MODALITIES,
        'spatial': '2x2 block mean (240->120), rot90(k=1) in-plane, crop [10:105, 22:97]',
        'intensity': 'raw magnitude, no normalisation (dataset standardises after degradation); '
                     'negative raw values (interpolation artefacts) set to 0 before averaging, '
                     'counted per subject in prepare_report.csv',
        'negative_values': neg_summary,
        'seg': 'nearest (every 2nd voxel); wt = whole tumour if >=50% of 2x2 block',
        'brain': 'all four contrasts > 0 (common coverage; some FLAIR volumes cover less of the head)',
        'brain_any': 'any contrast > 0',
        'partial_flair_coverage': cov_summary,
        'split': 'from manifest' if a.split_manifest else
                 f'recomputed (two-stage GroupShuffleSplit, seed 0, sizes {a.split_sizes or "70/15/15"})',
        'split_subject_ids': splits, 'limit': a.limit,
    }
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('done:', a.out)


if __name__ == '__main__':
    main()
