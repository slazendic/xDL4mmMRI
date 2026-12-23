"""Known-answer checks for the analysis code (python -m tests.test_analyses).

1. component_stats on hand-built arrays with known energies, cosine and correlations.
2. The unique/common components of real CU-Net and ML-CU-Net models (random weights, small sizes)
   sum exactly to the model output, with and without residual input.
3. Guidance perturbations in the dataset do what their names say (zero, shift, shuffle, noise).
4. Thresholds: the applied (effective) thresholds of the non-negative ML3 are reported as > 0, the
   clamp intervention counts and removes exactly the negative thresholds of the free ML3.
5. Iteration sweep: changing K changes the output, and the model is restored to its trained K.
6. Metrics on the raw scale: PSNR equal with and without the raw mapping, SSIM equal to skimage on the raw
   volumes and to SSIM of the [0, 1]-scaled volumes, and different from SSIM on standardised volumes.

Checks 3-5 need a prepared dataset (synthetic is fine):
  python -m tests.make_synthetic_brats /tmp/fake_brats --n 10
  python -m xdl.data.prepare --raw /tmp/fake_brats --out /tmp/xdl_fake --split-sizes 6 2 2
  python -m tests.test_analyses /tmp/xdl_fake
"""
import sys
import types
from pathlib import Path
import numpy as np
import torch

from xdl.analyze import component_stats


def check(name, ok):
    print(f'{name:60s} {"OK" if ok else "FAIL"}')
    if not ok:
        raise SystemExit(1)


def test_component_stats():
    rng = np.random.default_rng(0)
    shape = (3, 8, 8)
    br = np.zeros(shape, bool); br[:, 2:6, 2:6] = True
    a = rng.normal(size=shape); b = rng.normal(size=shape)
    # orthogonalise b against a inside the brain -> cos 0 there
    b_br = b[br] - (b[br] @ a[br]) / (a[br] @ a[br]) * a[br]
    u = np.zeros(shape); cm = np.zeros(shape)
    u[br] = 2 * a[br]; cm[br] = b_br
    u[~br] = 5.0; cm[~br] = 5.0                       # identical outside the brain
    t = u + cm
    r = component_stats(t, u, cm, np.zeros(shape), t, br, {'g': cm.copy()})
    uu, cc = (u[br] ** 2).sum(), (cm[br] ** 2).sum()
    check('energies inside brain', np.isclose(r['energy_unique'], uu) and np.isclose(r['energy_common'], cc))
    check('fractions sum to 1 (brain and whole)',
          np.isclose(r['frac_unique_energy'] + r['frac_common'], 1) and
          np.isclose(r['frac_unique_energy_whole'] + r['frac_common_whole'], 1))
    check('orthogonal inside brain: cos = interaction = 0',
          abs(r['cos_unique_common']) < 1e-9 and abs(r['normalised_interaction']) < 1e-9)
    check('whole volume sees the identical background (cos > 0)', r['cos_unique_common_whole'] > 0.1)
    check('corr(common, guidance identical to common) = 1', np.isclose(r['corr_common_g'], 1))
    check('identity: components sum to output', r['identity_max_abs'] < 1e-12)
    r2 = component_stats(t + 1.0, u, cm, np.ones(shape), t, br, {}, residual_input=True)
    check('identity with residual input', r2['identity_max_abs'] < 1e-12)
    r3 = component_stats(t + 0.5, u, cm, np.zeros(shape), t, br, {})
    check('identity check detects a wrong decomposition', np.isclose(r3['identity_max_abs'], 0.5))
    v = rng.normal(size=shape); w = 3 * v
    r4 = component_stats(v + w, v, w, np.zeros(shape), v, br, {})
    check('parallel components: cos = 1, interaction = 2*3/(1+9) = 0.6',
          np.isclose(r4['cos_unique_common'], 1) and np.isclose(r4['normalised_interaction'], 0.6))


def test_model_identity():
    from xdl.models import CUNet3D, MLCUNet3D
    torch.manual_seed(0)
    x = torch.randn(1, 1, 5, 12, 10); y = torch.randn(1, 3, 1, 5, 12, 10)
    nets = {
        'CU-Net 3D (CNN init)': CUNet3D(num_guiding=3, num_filters=8, num_layers=2, init='cnn'),
        'CU-Net 3D residual': CUNet3D(num_guiding=3, num_filters=8, num_layers=2, init='cnn',
                                      residual_input=True),
        'ML3-CU-Net 3D': MLCUNet3D(num_guiding=3, depth=3, c_gamma=4, filters=[4, 4, 4], n_iterations=2),
        'ML3-CU-Net 3D residual': MLCUNet3D(num_guiding=3, depth=3, c_gamma=4, filters=[4, 4, 4],
                                            n_iterations=2, residual_input=True),
    }
    for name, net in nets.items():
        net.eval()
        with torch.no_grad():
            p, c = net(x, y, return_components=True)
        res = getattr(net, 'residual_input', False)
        recon = c['unique'] + c['common'] + (x if res else 0)
        check(f'{name}: unique + common (+ input) == output', float((p - recon).abs().max()) < 1e-5)


def test_guidance_perturbations(root):
    from xdl.data.dataset import BratsTask, standardise
    kw = dict(root=root, split='test', task='denoise')
    base = BratsTask(**kw)
    i = 0
    g0 = base[i]['guidance'][:, 0].numpy()
    z = BratsTask(**kw, perturb={'mode': 'zero', 'which': [1]})[i]['guidance'][:, 0].numpy()
    check('zero_t1ce: only T1ce set to 0', np.all(z[1] == 0) and np.allclose(z[[0, 2]], g0[[0, 2]]))
    sh = BratsTask(**kw, perturb={'mode': 'shift', 'voxels': 2, 'axis': 2})[i]['guidance'][:, 0].numpy()
    check('shift2_all: every contrast rolled by 2 voxels', np.allclose(sh, np.roll(g0, 2, axis=3)))
    sf = BratsTask(**kw, perturb={'mode': 'shuffle', 'which': [0]})[i]['guidance'][:, 0].numpy()
    d1 = base.load(1)
    other, _, _ = standardise(d1['t1'].astype(np.float32), d1['brain'])
    check('shuffle_t1: T1 taken from the next subject', np.allclose(sf[0], other) and np.allclose(sf[1:], g0[1:]))
    ns = BratsTask(**kw, perturb={'mode': 'noise', 'sigma': 0.5})[i]['guidance'][:, 0].numpy()
    check('noise0.5_all: added noise has std 0.5', abs(float((ns - g0).std()) - 0.5) < 0.02)
    check('target and input unchanged by guidance perturbations',
          np.allclose(BratsTask(**kw, perturb={'mode': 'zero'})[i]['input'].numpy(), base[i]['input'].numpy()))


def _cfg(root):
    return {'data': {'root': str(root), 'task': 'denoise', 'guidance': ['t1', 't1ce', 't2']}}


def test_thresholds(root, tmp):
    import io, contextlib, csv
    from xdl.analyze import cmd_thresholds, _threshold_tensors
    from xdl.models import MLCUNet3D
    a = types.SimpleNamespace(split='test', limit=2)
    dev = torch.device('cpu')
    torch.manual_seed(0)
    nn_ = MLCUNet3D(num_guiding=3, depth=3, c_gamma=4, filters=[4, 4, 4], n_iterations=2, deep_threshold='nonneg')
    with contextlib.redirect_stdout(io.StringIO()) as f:
        cmd_thresholds(_cfg(root), nn_, dev, a, tmp / 'nonneg')
    rows = list(csv.DictReader(open(tmp / 'nonneg' / 'threshold_values.csv')))
    deep = [r for r in rows if r['kind'] == 'deep']
    check('non-negative ML3: applied deep thresholds reported > 0',
          all(float(r['effective_min']) > 0 and float(r['frac_negative_effective']) == 0 for r in deep))
    check('non-negative ML3: clamp changes nothing', '0 negative thresholds' in f.getvalue().splitlines()[0])
    fr = MLCUNet3D(num_guiding=3, depth=3, c_gamma=4, filters=[4, 4, 4], n_iterations=2)
    n_neg = 0
    with torch.no_grad():
        for n, p, kind in _threshold_tensors(fr):
            if kind == 'deep':
                p.copy_(torch.linspace(-0.05, 0.05, p.numel()).view_as(p))
                n_neg += int((p < 0).sum())
    with contextlib.redirect_stdout(io.StringIO()) as f:
        cmd_thresholds(_cfg(root), fr, dev, a, tmp / 'free')
    check(f'free ML3: clamp deep reports exactly the {n_neg} negative deep thresholds',
          f'{n_neg} negative thresholds' in f.getvalue().splitlines()[0])
    check('free ML3: original model not modified by the clamp',
          sum(int((p < 0).sum()) for _, p, k in _threshold_tensors(fr) if k == 'deep') == n_neg)


def test_iterations(root, tmp):
    import io, contextlib, json
    from xdl.analyze import cmd_iterations
    from xdl.models import MLCUNet3D
    torch.manual_seed(0)
    m = MLCUNet3D(num_guiding=3, depth=3, c_gamma=4, filters=[4, 4, 4], n_iterations=3)
    a = types.SimpleNamespace(split='test', limit=2, ks=[1, 3, 6], trace_cases=1)
    with contextlib.redirect_stdout(io.StringIO()):
        cmd_iterations(_cfg(root), m, torch.device('cpu'), a, tmp / 'iters')
    s = json.load(open(tmp / 'iters' / 'summary.json'))
    ks = [m_.n_iterations for m_ in m.modules() if hasattr(m_, 'n_iterations') and hasattr(m_, 'synthesize')]
    check('iterations: model restored to its trained K', set(ks) == {3} and s['trained_K'] == 3)
    check('iterations: K changes the output', len({round(s[f"K{k}"]["psnr_brain_mean"], 6) for k in (1, 3, 6)}) == 3)


def test_metrics_raw_scale():
    from skimage.metrics import structural_similarity
    from xdl.metrics import EPS, volume_metrics
    rng = np.random.default_rng(1)
    shape = (11, 32, 28)
    br = np.zeros(shape, bool); br[:, 6:26, 5:23] = True
    clean = np.where(br, rng.uniform(200, 900, shape), 0.0)          # raw magnitudes, background 0
    pred_raw = clean + np.where(br, rng.normal(0, 40, shape), rng.normal(0, 5, shape))
    m, s = 520.0, 150.0                                               # standardisation of the subject
    t_std, p_std = (clean - m) / (s + EPS), (pred_raw - m) / (s + EPS)
    raw = volume_metrics(p_std, t_std, br, scale=(m, s))
    direct = volume_metrics(pred_raw, clean, br)
    std = volume_metrics(p_std, t_std, br)
    check('metrics: PSNR identical on raw and standardised scale',
          all(np.isclose(raw[k], std[k]) for k in ('psnr', 'psnr_brain')))
    R = clean.max() - clean.min()
    ref = structural_similarity(clean, pred_raw, win_size=7, data_range=R)
    check('metrics: SSIM with scale = skimage SSIM on raw volumes', np.isclose(raw['ssim'], ref)
          and np.isclose(raw['ssim'], direct['ssim']) and np.isclose(raw['ssim_brain'], direct['ssim_brain']))
    unit = volume_metrics(pred_raw / clean.max(), clean / clean.max(), br)
    check('metrics: SSIM raw = SSIM of [0,1]-scaled images (target min 0)',
          np.isclose(raw['ssim'], unit['ssim']) and np.isclose(raw['ssim_brain'], unit['ssim_brain'])
          and raw['gt_min'] == 0.0)
    check('metrics: SSIM on standardised volumes differs (offset dependence)',
          abs(std['ssim'] - raw['ssim']) > 1e-4)


if __name__ == '__main__':
    test_metrics_raw_scale()
    test_component_stats()
    test_model_identity()
    if len(sys.argv) > 1:
        import tempfile
        root = Path(sys.argv[1])
        tmp = Path(tempfile.mkdtemp())
        test_guidance_perturbations(root)
        test_thresholds(root, tmp)
        test_iterations(root, tmp)
    else:
        print('(dataset checks skipped: pass a prepared data folder)')
    print('ALL ANALYSIS CHECKS PASSED')
