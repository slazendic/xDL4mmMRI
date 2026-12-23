"""One metric definition for both tasks (computed per volume on the RAW magnitude scale).

The networks work in standardised units (input and target standardised with the mean m and standard
deviation s of the degraded input inside the brain mask). Before any metric is computed, prediction and
target are mapped back to raw intensities with the stored per-subject (m, s): v_raw = v * (s + 1e-8) + m.
No clipping is applied to the prediction.

* PSNR (all variants) is unchanged by this mapping, because the data range R is taken from the clean target
  and scales with it.
* SSIM is NOT invariant to the offset m (its luminance term compares local means; e.g. 0.991 vs 0.995 for
  the same reconstruction), so it is computed on the raw magnitudes, the conventional choice for MRI. The
  clean target has minimum 0 (background), so R = max(target) and SSIM equals that of images scaled to [0, 1].

  psnr        : whole volume, data range R = max - min of clean target
  psnr_brain  : MSE inside brain mask, same data range
  psnr_tumour : MSE inside (whole-tumour mask AND brain mask), same data range (NaN if empty);
                tumour voxels where FLAIR has no signal (partial FLAIR coverage) are excluded
  ssim        : 3D SSIM, 7x7x7 uniform window, whole volume
  ssim_brain  : mean of the 3D SSIM map inside the brain mask
  ssim2d      : mean over axial slices of 2D SSIM (7x7), same R
  nrmse_brain : ||pred - gt||_brain / ||gt - mean(gt)||_brain
  gt_min      : minimum of the clean target (raw scale; recorded to document R)
"""
import numpy as np
from skimage.metrics import structural_similarity

KEYS = ('psnr_brain', 'ssim_brain', 'psnr', 'ssim', 'psnr_tumour', 'ssim2d', 'nrmse_brain')
EPS = 1e-8  # as in xdl.data.dataset (target = (clean - m) / (s + EPS))


def _psnr(mse, rng):
    return float('inf') if mse == 0 else float(10 * np.log10(rng ** 2 / mse))


def volume_metrics(pred, gt, brain, wt=None, win=7, scale=None):
    """scale = (m, s) of the subject: pred and gt are standardised and are mapped back to raw intensities.
    scale=None: pred and gt are already on the scale to be evaluated (used by the unit tests)."""
    pred, gt = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    if scale is not None:
        m, s = (float(v) for v in np.asarray(scale, np.float64).ravel()[:2])
        pred, gt = pred * (s + EPS) + m, gt * (s + EPS) + m
    brain = np.asarray(brain, bool)
    rng = float(gt.max() - gt.min())
    err = (pred - gt) ** 2
    out = {'psnr': _psnr(err.mean(), rng), 'psnr_brain': _psnr(err[brain].mean(), rng)}
    tum = None if wt is None else (np.asarray(wt, bool) & brain)
    if tum is not None and tum.any():
        out['psnr_tumour'] = _psnr(err[tum].mean(), rng)
    else:
        out['psnr_tumour'] = float('nan')
    s, smap = structural_similarity(gt, pred, win_size=win, data_range=rng, full=True)
    out['ssim'] = float(s)
    out['ssim_brain'] = float(smap[brain].mean())
    out['ssim2d'] = float(np.mean([structural_similarity(gt[k], pred[k], win_size=win, data_range=rng)
                                   for k in range(gt.shape[0])]))
    g = gt[brain]
    out['nrmse_brain'] = float(np.sqrt(err[brain].sum() / ((g - g.mean()) ** 2).sum()))
    out['gt_min'] = float(gt.min())
    return out
