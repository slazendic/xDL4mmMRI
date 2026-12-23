"""Dataset for both tasks on the prepared raw-magnitude arrays.

Order of operations (per volume):
  1. degrade the RAW target magnitude
       denoise: noise_type 'rician'   y = |x + n_r + i n_i|      (magnitude MRI noise)
                noise_type 'gaussian' y = x + n_r                (additive white Gaussian)
                n_r, n_i ~ N(0, s^2) i.i.d., s = level * ref(x); the SAME n_r is used for both types,
                so Gaussian and Rician test inputs differ only by the magnitude operation.
                ref = std of the clean target inside the brain mask ('fg_std', default:
                level 0.25 then matches sigma = 0.25 in the standardised units of the original article)
                or its 99th percentile ('fg_p99')
       sr     : trilinear down x2 in all three axes, then trilinear up (align_corners=False)
  2. standardise target and degraded input with mean/std of the DEGRADED INPUT
     inside the brain mask (what is available at test time); each guidance
     contrast with its own brain-mask mean/std
  3. optional guidance perturbation (analysis only)
Options
  guidance_noise {contrast: level}: noise of the same type added to the raw guidance contrasts
       (level relative to each contrast's own brain std), in training AND evaluation
       (noisy-guidance experiment: t1 0.10, t1ce 0.12, t2 0.15)
  sr_upsampler 'trilinear' (default, input of all learned SR models) | 'nearest' | 'cubic'
       (interpolation baselines evaluated under the same degradation)
Each sample also carries 'sigma': the noise std in standardised units (0 for SR), used only by
the non-blind baselines (DRUNet-3D, BM3D, wavelet).
Train: fresh noise every time a volume is drawn. Val/test: noise seeded by
noise_seed + 1000 * level_index + case_index, identical for every model.
"""
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

MODALITIES = ('flair', 't1', 't1ce', 't2')


NOISE_TYPES = ('rician', 'gaussian')


def add_noise(clean, sigma, rng, noise_type='rician'):
    nr = rng.normal(0.0, sigma, clean.shape)
    ni = rng.normal(0.0, sigma, clean.shape)
    if noise_type == 'rician':
        return np.sqrt((clean + nr) ** 2 + ni ** 2).astype(np.float32)
    if noise_type == 'gaussian':
        return (clean + nr).astype(np.float32)
    raise ValueError(f'noise_type must be one of {NOISE_TYPES}')


def rician(clean, sigma, rng):
    return add_noise(clean, sigma, rng, 'rician')


def sr_degrade(vol, factor=2, upsampler='trilinear'):
    t = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[None, None]
    D, H, W = vol.shape
    low = F.interpolate(t, size=(D // factor, H // factor, W // factor), mode='trilinear', align_corners=False)
    if upsampler == 'trilinear':
        up = F.interpolate(low, size=(D, H, W), mode='trilinear', align_corners=False)
    elif upsampler == 'nearest':
        up = F.interpolate(low, size=(D, H, W), mode='nearest')
    elif upsampler == 'cubic':
        from scipy.ndimage import zoom
        lo = low[0, 0].double().numpy()
        z = zoom(lo, (D / lo.shape[0], H / lo.shape[1], W / lo.shape[2]), order=3, mode='nearest', grid_mode=True)
        return z[:D, :H, :W].astype(np.float32)
    else:
        raise ValueError(upsampler)
    return up[0, 0].numpy()


def standardise(v, mask, eps=1e-8):
    m, s = float(v[mask].mean()), float(v[mask].std())
    return (v - m) / (s + eps), m, s


class BratsTask(Dataset):
    def __init__(self, root, split, task, target='flair', guidance=('t1', 't1ce', 't2'),
                 noise_level=0.25, noise_type='rician', noise_ref='fg_std', noise_seed=12345, sr_factor=2,
                 train=None, limit=None, perturb=None, cache=True, guidance_noise=None, sr_upsampler='trilinear'):
        self.root, self.split, self.task = Path(root), split, task
        assert task in ('denoise', 'sr')
        self.target, self.guidance = target, list(guidance)
        self.noise_level, self.noise_ref, self.noise_seed = noise_level, noise_ref, noise_seed
        assert noise_type in NOISE_TYPES, noise_type
        self.noise_type = noise_type
        self.sr_factor = sr_factor
        self.train = (split == 'train') if train is None else train
        ids = (self.root / f'{split}.txt').read_text().split()
        self.ids = ids[:limit] if limit else ids
        self.perturb = perturb or {}
        self.guidance_noise = dict(guidance_noise or {})
        self.sr_upsampler = sr_upsampler
        self._cache = {} if cache else None

    def __len__(self):
        return len(self.ids)

    def load(self, i):
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        with np.load(self.root / self.split / f'{self.ids[i]}.npz') as z:
            d = {k: z[k] for k in z.files}
        if self._cache is not None:
            self._cache[i] = d
        return d

    def _rng(self, i):
        if self.train:  # global numpy state is seeded per run and per DataLoader worker
            return np.random.default_rng(np.random.randint(0, 2 ** 62))
        lvl = int(round(self.noise_level * 1000))
        return np.random.default_rng([self.noise_seed, lvl, zlib.crc32(self.ids[i].encode())])

    def _sigma_abs(self, clean, brain, level):
        fg = clean[brain]
        ref = float(fg.std()) if self.noise_ref == 'fg_std' else float(np.percentile(fg, 99))
        return level * ref

    def _degrade(self, clean, brain, rng):
        """Returns (degraded raw volume, absolute noise std)."""
        if self.task == 'sr':
            return sr_degrade(clean, self.sr_factor, self.sr_upsampler), 0.0
        if self.noise_level <= 0:
            return clean.copy(), 0.0
        s_abs = self._sigma_abs(clean, brain, self.noise_level)
        return add_noise(clean.astype(np.float64), s_abs, rng, self.noise_type), s_abs

    def _guidance(self, d, brain, i):
        gs = []
        for k, g in enumerate(self.guidance):
            raw = d[g].astype(np.float32)
            lvl = self.guidance_noise.get(g, 0.0)
            if lvl > 0:
                rng = (np.random.default_rng(np.random.randint(0, 2 ** 62)) if self.train else
                       np.random.default_rng([self.noise_seed, 555, k, zlib.crc32(self.ids[i].encode())]))
                raw = add_noise(raw.astype(np.float64), self._sigma_abs(raw, brain, lvl), rng, self.noise_type)
            v, _, _ = standardise(raw, brain)
            gs.append(v)
        gs = np.stack(gs) if gs else np.zeros((0,) + d[self.target].shape, np.float32)
        p = self.perturb
        if p.get('mode') and len(gs):
            idx = p.get('which', list(range(len(gs))))
            rng = np.random.default_rng([self.noise_seed, 777, i])
            for k in idx:
                if p['mode'] == 'zero':
                    gs[k] = 0.0
                elif p['mode'] == 'noise':
                    gs[k] = gs[k] + rng.normal(0, p.get('sigma', 0.5), gs[k].shape).astype(np.float32)
                elif p['mode'] == 'shift':
                    gs[k] = np.roll(gs[k], shift=p.get('voxels', 2), axis=p.get('axis', 2))
                elif p['mode'] == 'shuffle':  # guidance from another subject (fixed derangement)
                    j = (i + p.get('offset', 1)) % len(self.ids)
                    dj = self.load(j)
                    gs[k], _, _ = standardise(dj[self.guidance[k]].astype(np.float32), dj['brain'])
                else:
                    raise ValueError(p['mode'])
        return gs

    def __getitem__(self, i):
        d = self.load(i)
        brain = d['brain'].astype(bool)
        clean = d[self.target].astype(np.float32)
        degraded, s_abs = self._degrade(clean, brain, self._rng(i))
        x, m, s = standardise(degraded, brain)
        tgt = (clean - m) / (s + 1e-8)
        gs = self._guidance(d, brain, i)
        return {
            'input': torch.from_numpy(x.astype(np.float32))[None],
            'target': torch.from_numpy(tgt.astype(np.float32))[None],
            'guidance': torch.from_numpy(gs.astype(np.float32))[:, None],
            'brain': torch.from_numpy(brain),
            'wt': torch.from_numpy(d['wt'].astype(bool)),
            'case_id': self.ids[i],
            'scale': torch.tensor([m, s], dtype=torch.float64),
            'sigma': torch.tensor(s_abs / (s + 1e-8), dtype=torch.float32),
        }


def from_cfg(dcfg, split, **over):
    kw = dict(root=dcfg['root'], split=split, task=dcfg['task'], target=dcfg.get('target', 'flair'),
              guidance=dcfg.get('guidance', ['t1', 't1ce', 't2']),
              noise_level=dcfg.get('noise_level', 0.25), noise_type=dcfg.get('noise_type', 'rician'),
              noise_ref=dcfg.get('noise_ref', 'fg_std'),
              noise_seed=dcfg.get('noise_seed', 12345), sr_factor=dcfg.get('sr_factor', 2),
              guidance_noise=dcfg.get('guidance_noise'), sr_upsampler=dcfg.get('sr_upsampler', 'trilinear'),
              limit=dcfg.get('limit'))
    kw.update(over)
    return BratsTask(**kw)
