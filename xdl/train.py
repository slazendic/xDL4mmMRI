"""Train one run from a YAML config.

  python -m xdl.train configs/runs/dn_ml3_cnn.yaml [key=value ...] [--runs-dir runs] [--device auto]

Writes runs/<name>/:
  config.yaml   resolved config          env.json     software/hardware/job info
  log.csv       one row per epoch        last.pth     full state (resume)
  best.pth      weights, best validation PSNR inside the brain mask   final.pth  weights after the last epoch
  DONE          written when training finished
Re-running the same command resumes from last.pth (e.g. after a time-out).
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .config import load_config
from .data.dataset import from_cfg
from .models import NO_TRAINING, build_model, count_parameters, run
from .utils import collate, dump_json, env_info, pick_device, seed_everything, worker_init


def batch_psnr(pred, gt, mask=None):
    """Per-volume PSNR, range = max - min of the clean target; MSE inside mask if given
    (validation uses the brain mask = primary endpoint)."""
    out = []
    for i, (p, g) in enumerate(zip(pred, gt)):
        rng = (g.max() - g.min()).item()
        if mask is not None:
            m = mask[i].to(p.device).view_as(p)
            mse = ((p - g)[m] ** 2).mean().item()
        else:
            mse = F.mse_loss(p, g).item()
        out.append(10 * math.log10(rng ** 2 / mse) if mse > 0 else float('inf'))
    return out


def to_dev(b, dev):
    return b['input'].to(dev, non_blocking=True), b['guidance'].to(dev, non_blocking=True), \
        b['target'].to(dev, non_blocking=True), b['sigma'].to(dev, non_blocking=True)


@torch.no_grad()
def validate(model, loader, dev, amp):
    model.eval()
    losses, psnrs = [], []
    for b in loader:
        x, y, t, sg = to_dev(b, dev)
        with torch.autocast('cuda', enabled=amp):
            p = run(model, x, y, sg)
        p = p.float()
        losses.append(F.mse_loss(p, t).item() * len(x))
        psnrs += batch_psnr(p, t, b['brain'])
    return sum(losses) / len(loader.dataset), float(np.mean(psnrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('overrides', nargs='*')
    ap.add_argument('--runs-dir', default='runs')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--max-hours', type=float, default=None,
                    help='stop cleanly (saving last.pth) after this wall time; rerun to resume')
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    if cfg['model']['arch'] in NO_TRAINING:
        raise SystemExit(f"{cfg['name']}: arch {cfg['model']['arch']} needs no training; use xdl.evaluate --config")
    run_dir = Path(a.runs_dir) / cfg['name']
    if (run_dir / 'DONE').exists():
        print(f'{run_dir} already finished (delete DONE to retrain)')
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    tc, dc = cfg['train'], cfg['data']
    dev = pick_device(a.device)
    amp = bool(tc.get('amp', True)) and dev.type == 'cuda'
    seed_everything(tc['seed'])
    if tc.get('deterministic', False):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True

    G = len(dc.get('guidance', []))
    model = build_model(cfg['model'], G).to(dev)
    nparam = count_parameters(model)
    (run_dir / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    info = env_info(dev)
    info.update(parameters=nparam, amp=amp)
    dump_json(info, run_dir / 'env.json')
    print(f'[{cfg["name"]}] device={dev} amp={amp} params={nparam:,}')

    tr = from_cfg(dc, 'train')
    va = from_cfg(dc, 'val', limit=dc.get('val_limit', dc.get('limit')))
    nw = tc.get('num_workers', 4)
    g = torch.Generator().manual_seed(tc['seed'])
    tl = DataLoader(tr, batch_size=tc['batch_size'], shuffle=True, num_workers=nw, collate_fn=collate,
                    worker_init_fn=worker_init, generator=g, pin_memory=dev.type == 'cuda',
                    persistent_workers=nw > 0, drop_last=False)
    vl = DataLoader(va, batch_size=tc['batch_size'], shuffle=False, num_workers=nw, collate_fn=collate,
                    persistent_workers=nw > 0)
    opt = torch.optim.Adam(model.parameters(), lr=tc['lr'])
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=tc.get('step_size', 30), gamma=tc.get('gamma', 0.9))
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=amp)
    except (AttributeError, TypeError):  # torch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    start, best = 1, -float('inf')
    if (run_dir / 'last.pth').exists():
        ck = torch.load(run_dir / 'last.pth', map_location=dev, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sch.load_state_dict(ck['sched'])
        scaler.load_state_dict(ck['scaler'])
        torch.set_rng_state(ck['rng_cpu'].cpu())
        if dev.type == 'cuda' and ck.get('rng_cuda') is not None:
            torch.cuda.set_rng_state_all([r.cpu() for r in ck['rng_cuda']])
        g.set_state(ck['rng_loader'].cpu())
        start, best = ck['epoch'] + 1, ck['best']
        print(f'resumed at epoch {start}, best val PSNR {best:.3f}')

    logf = run_dir / 'log.csv'
    new_log = not logf.exists()
    fields = ['epoch', 'time_s', 'lr', 'train_loss', 'val_loss', 'val_psnr', 'best_val_psnr', 'peak_mem_gb',
              'opt_steps', 'amp_skipped_steps']
    accum = int(tc.get('accum_steps', 1))  # micro-batches per optimizer step (batch_size is per micro-batch)
    t_start = time.time()
    clip = tc.get('clip_grad')
    for ep in range(start, tc['epochs'] + 1):
        model.train()
        t0, tot = time.time(), 0.0
        if dev.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        nb = len(tl)
        n_steps, n_skipped = 0, 0
        for it, b in enumerate(tl, 1):
            x, y, t, sg = to_dev(b, dev)
            with torch.autocast('cuda', enabled=amp):
                loss = F.mse_loss(run(model, x, y, sg).float(), t)
            if not torch.isfinite(loss):
                raise SystemExit(f'non-finite loss at epoch {ep}; lower lr or set train.amp=false')
            scaler.scale(loss / accum).backward()
            if it % accum == 0 or it == nb:
                if clip:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scale_before = scaler.get_scale() if amp else None
                scaler.step(opt)
                scaler.update()
                n_steps += 1
                if amp and scaler.get_scale() < scale_before:  # overflow: GradScaler skipped this step
                    n_skipped += 1
                opt.zero_grad(set_to_none=True)
            tot += loss.item() * len(x)
        sch.step()
        vloss, vpsnr = validate(model, vl, dev, amp)
        if vpsnr > best:
            best = vpsnr
            torch.save({'model': model.state_dict(), 'epoch': ep, 'val_psnr': vpsnr}, run_dir / 'best.pth')
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else float('nan')
        row = dict(epoch=ep, time_s=round(time.time() - t0, 1), lr=opt.param_groups[0]['lr'],
                   train_loss=tot / len(tr), val_loss=vloss, val_psnr=vpsnr, best_val_psnr=best,
                   peak_mem_gb=round(peak, 2), opt_steps=n_steps, amp_skipped_steps=n_skipped)
        with open(logf, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new_log:
                w.writeheader()
                new_log = False
            w.writerow(row)
        print(f'[{cfg["name"]}] ep {ep:03d} {row["time_s"]:.0f}s train {row["train_loss"]:.5f} '
              f'val {vloss:.5f} PSNR {vpsnr:.2f} (best {best:.2f}) mem {row["peak_mem_gb"]} GB '
              f'steps {n_steps} skipped {n_skipped}', flush=True)
        if ep > 1 and n_steps and n_skipped > 0.01 * n_steps:
            print(f'[{cfg["name"]}] WARNING: {n_skipped}/{n_steps} optimizer steps skipped (fp16 overflow) '
                  f'in epoch {ep}; consider train.amp=false for this run', flush=True)
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sch.state_dict(),
                    'scaler': scaler.state_dict(), 'epoch': ep, 'best': best,
                    'rng_cpu': torch.get_rng_state(),
                    'rng_cuda': torch.cuda.get_rng_state_all() if dev.type == 'cuda' else None,
                    'rng_loader': g.get_state()}, run_dir / 'last.pth.tmp')
        (run_dir / 'last.pth.tmp').replace(run_dir / 'last.pth')
        if a.max_hours and (time.time() - t_start) / 3600 > a.max_hours and ep < tc['epochs']:
            print(f'max-hours reached after epoch {ep}; rerun the same command to resume')
            return
    torch.save({'model': model.state_dict(), 'epoch': tc['epochs']}, run_dir / 'final.pth')
    (run_dir / 'DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    print(f'[{cfg["name"]}] finished; best val PSNR {best:.3f}')


if __name__ == '__main__':
    main()
