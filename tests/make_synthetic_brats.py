"""Create a tiny fake BraTS-style folder (BraTS 2020 file naming, also read by xdl.data.prepare) for the smoke test
and the analysis tests. NOT real data: ellipsoidal "brains" with a sinusoidal texture and one elliptic "tumour".

  python -m tests.make_synthetic_brats /tmp/fake_brats --n 10
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    import nibabel as nib
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--n', type=int, default=10)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    X, Y = np.meshgrid(np.arange(240), np.arange(240), indexing='ij')
    for s in range(1, a.n + 1):
        name = f'BraTS20_Training_{s:03d}'
        d = a.out / name
        d.mkdir(parents=True, exist_ok=True)
        brain = ((X - 120) / 80.0) ** 2 + ((Y - 115) / 95.0) ** 2 < 1
        cx, cy = rng.integers(90, 150, 2)
        tumour = ((X - cx) / 15.0) ** 2 + ((Y - cy) / 12.0) ** 2 < 1
        base = 300 + 80 * np.sin(X / 9.0 + s) * np.cos(Y / 13.0)
        seg = np.zeros((240, 240, 155), np.uint8)
        for m, (gain, tum) in {'flair': (1.0, 1.8), 't1': (0.8, 0.7), 't1ce': (0.9, 1.5), 't2': (1.2, 1.6)}.items():
            vol = np.zeros((240, 240, 155), np.int16)
            for z in range(64, 85):
                img = gain * base * (1 + 0.01 * (z - 74)) + 40 * np.sin(Y / (5.0 + z % 3))
                img = np.where(tumour, img * tum, img)
                vol[:, :, z] = np.where(brain, img, 0).astype(np.int16)
            nib.save(nib.Nifti1Image(vol, np.eye(4)), str(d / f'{name}_{m}.nii.gz'))
        for z in range(64, 85):
            seg[:, :, z] = np.where(tumour, 2, 0)
        nib.save(nib.Nifti1Image(seg, np.eye(4)), str(d / f'{name}_seg.nii.gz'))
    print('wrote', a.n, 'fake subjects to', a.out)


if __name__ == '__main__':
    main()
