"""Evaluate a trained run (or a no-training baseline) on val/test.

  python -m xdl.evaluate --run runs/dn_ml3_cnn [--which best|final] [--split test]
                         [--noise-levels 0.1 0.25 0.5 0.75] [--noise-types rician gaussian]
                         [--save-recon] [--components]
  python -m xdl.evaluate --config configs/runs/sr_trilinear.yaml        # identity baseline

Writes runs/<name>/eval/<tag>/  (tag = <split>_<which>  or, for denoising,
                                  <split>_<which>_<noise type>_sigma<level>)
  per_case.csv   one row per subject, all metrics (+ inference time)
  summary.json   mean/sd/median per metric, n, checkpoint sha256
  recon.npz      (with --save-recon) float16 predictions [N,D,H,W] + case_ids
                 (+ unique/common components with --components)
  reference.npz  (with --save-recon) float16 input, target, brain, wt for the same cases
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .config import load_config, parse_value
from .data.dataset import from_cfg
from .metrics import KEYS, volume_metrics
from .models import build_model, run
from .utils import collate, dump_json, pick_device, sha256


def load_run(run, which, dev):
    cfg = yaml.safe_load((Path(run) / 'config.yaml').read_text())
    G = len(cfg['data'].get('guidance', []))
    model = build_model(cfg['model'], G)
    ck = Path(run) / f'{which}.pth'
    state = torch.load(ck, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    return cfg, model.to(dev).eval(), str(ck), sha256(ck)


@torch.no_grad()
def run_eval(model, ds, dev, save_recon=False, components=False, batch_size=2, forward=None):
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    rows, preds, comps, ref = [], [], {'unique': [], 'common': [], 'residual_x': []}, {k: [] for k in ('input', 'target', 'brain', 'wt', 'scale')}
    for b in dl:
        x, y, sg = b['input'].to(dev), b['guidance'].to(dev), b['sigma'].to(dev)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if forward is not None:
            p, c = forward(model, x, y)
        elif components:
            p, c = run(model, x, y, sg, return_components=True)
        else:
            p, c = run(model, x, y, sg), {}
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / len(x)
        p = p.float().cpu().numpy()[:, 0]
        for i in range(len(x)):
            m = volume_metrics(p[i], b['target'][i, 0].numpy(), b['brain'][i].numpy(), b['wt'][i].numpy(),
                               scale=b['scale'][i].numpy())
            rows.append({'case_id': b['case_id'][i], **m, 'time_s': dt})
        if save_recon:
            preds.append(p.astype(np.float16))
            for k in ref:
                v = b[k][:, 0] if k in ('input', 'target') else b[k]
                ref[k].append(v.numpy().astype(np.float16 if k in ('input', 'target') else
                                               np.float64 if k == 'scale' else bool))
            for k in comps:
                if k in c:
                    comps[k].append(c[k].float().cpu().numpy()[:, 0].astype(np.float16))
    extra = {}
    if save_recon:
        extra['pred'] = np.concatenate(preds)
        extra['ref'] = {k: np.concatenate(v) for k, v in ref.items()}
        extra['comps'] = {k: np.concatenate(v) for k, v in comps.items() if v}
    return rows, extra


def summarise(rows):
    s = {'n': len(rows)}
    for k in KEYS + ('time_s',):
        v = np.array([r[k] for r in rows], float)
        v = v[np.isfinite(v)]
        s[k] = {'mean': float(v.mean()) if len(v) else None, 'sd': float(v.std(ddof=1)) if len(v) > 1 else None,
                'median': float(np.median(v)) if len(v) else None, 'n': int(len(v))}
    return s


def write(outdir, rows, extra, meta):
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / 'per_case.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = summarise(rows)
    s.update(meta)
    dump_json(s, outdir / 'summary.json')
    if extra:
        ids = np.array([r['case_id'] for r in rows])
        np.savez_compressed(outdir / 'recon.npz', pred=extra['pred'], case_ids=ids,
                            **{f'comp_{k}': v for k, v in extra['comps'].items()})
        np.savez_compressed(outdir / 'reference.npz', case_ids=ids, **extra['ref'])
    print(f'{outdir}: n={s["n"]} PSNR {s["psnr"]["mean"]:.3f}±{s["psnr"]["sd"]:.3f} '
          f'PSNR_brain {s["psnr_brain"]["mean"]:.3f} SSIM {s["ssim"]["mean"]:.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', help='runs/<name> with config.yaml and checkpoints')
    ap.add_argument('--config', help='config for a no-training baseline (arch: identity)')
    ap.add_argument('overrides', nargs='*', help='data.* overrides, e.g. data.limit=4')
    ap.add_argument('--runs-dir', default='runs')
    ap.add_argument('--which', default='best', choices=['best', 'final'])
    ap.add_argument('--split', default='test')
    ap.add_argument('--noise-levels', type=float, nargs='*', default=None)
    ap.add_argument('--noise-types', nargs='*', default=None, choices=['rician', 'gaussian'],
                    help='default: the noise type the model was trained with')
    ap.add_argument('--save-recon', action='store_true')
    ap.add_argument('--components', action='store_true')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--batch-size', type=int, default=2)
    a = ap.parse_args()
    dev = pick_device(a.device)
    if a.run:
        cfg, model, ck, h = load_run(a.run, a.which, dev)
        run_dir = Path(a.run)
        for ov in a.overrides:
            k, v = ov.split('=', 1)
            *p, last = k.split('.')
            node = cfg
            for q in p:
                node = node.setdefault(q, {})
            node[last] = parse_value(v)
        meta = {'checkpoint': ck, 'checkpoint_sha256': h, 'which': a.which}
        which = a.which
    else:
        cfg = load_config(a.config, a.overrides)
        run_dir = Path(a.runs_dir) / cfg['name']
        model = build_model(cfg['model'], len(cfg['data'].get('guidance', []))).to(dev).eval()
        meta, which = {'checkpoint': None}, 'none'
        if hasattr(model, 'tune_grid'):  # classical denoiser: pick its threshold on the VALIDATION set
            vds = from_cfg(cfg['data'], 'val')
            scores, scores_whole = {}, {}
            for f in model.tune_grid:   # selected on the primary endpoint (PSNR inside the brain mask)
                model.ths_factor = f
                r, _ = run_eval(model, vds, dev)
                scores[f] = float(np.mean([q['psnr_brain'] for q in r]))
                scores_whole[f] = float(np.mean([q['psnr'] for q in r]))
                print(f'  tuning on val: factor {f}: PSNR_brain {scores[f]:.3f}  (whole {scores_whole[f]:.3f})')
            model.ths_factor = max(scores, key=scores.get)
            if model.ths_factor in (min(model.tune_grid), max(model.tune_grid)):
                print(f'  WARNING: chosen factor {model.ths_factor} lies on the edge of the grid {model.tune_grid}')
            meta.update(tuned_on='val', tuned_metric='psnr_brain', tune_scores=scores,
                        tune_scores_whole=scores_whole, chosen=model.ths_factor)
            cfg['model']['ths_factor'] = model.ths_factor
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    dc = cfg['data']
    if dc['task'] == 'denoise':
        settings = [(t, lv) for t in (a.noise_types or [dc.get('noise_type', 'rician')])
                    for lv in (a.noise_levels or [dc.get('noise_level', 0.25)])]
    else:
        settings = [(None, None)]
    for nt, lv in settings:
        over = {} if lv is None else {'noise_level': lv, 'noise_type': nt}
        ds = from_cfg(dc, a.split, **over)
        rows, extra = run_eval(model, ds, dev, a.save_recon, a.components, a.batch_size)
        tag = f'{a.split}_{which}' + ('' if lv is None else f'_{nt}_sigma{lv:g}')
        m = dict(meta, split=a.split, task=dc['task'],
                 noise_type=nt, noise_level=lv,
                 trained_noise_type=dc.get('noise_type', 'rician') if dc['task'] == 'denoise' else None,
                 noise_ref=dc.get('noise_ref', 'fg_std'), noise_seed=ds.noise_seed, device=str(dev),
                 metric_scale='raw')  # metrics on raw magnitudes; marks evaluations with the current metric definition
        write(run_dir / 'eval' / tag, rows, extra, m)


if __name__ == '__main__':
    main()
