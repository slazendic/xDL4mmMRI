#!/usr/bin/env python3
"""Run training jobs from one or more run lists on a single machine, several at a time
(GPU server or workstation without a job scheduler). Each job: train -> evaluate (best, final).
Finished runs are skipped; interrupted runs resume. Safe to stop (Ctrl-C) and restart.

  python scripts/run_queue.py configs/runlists/P.txt --parallel 2
  python scripts/run_queue.py configs/runlists/P.txt configs/runlists/G.txt --gpus 0,1 --extend
  python scripts/run_queue.py configs/runlists/B.txt --gpus 0,1 --wait 0:6008,1:6009

--gpus: one job per listed GPU (CUDA_VISIBLE_DEVICES set per job), the next job starts on whichever GPU
        becomes free. --wait g:pid: GPU g is used only after process pid has ended (a queue still running).
--extend: after every finished job, apply the convergence rule (scripts/extend_runs.py, main tables only)
        to the finished runs; new extension runs are put at the front of the queue. Stops when nothing is left.
Logs: logs/<run>.log.
--parallel: 2 is safe on an 80 GB GPU with ML3 runs; 3-4 if the list is mostly CU-Net/UNet runs.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

LEVELS = ['0.1', '0.25', '0.5', '0.75']


def job(name, runs_dir, extra):
    dn = name.startswith('dn_')
    cmds = [[sys.executable, '-m', 'xdl.train', f'configs/runs/{name}.yaml', *extra, '--runs-dir', runs_dir],
            [sys.executable, '-m', 'xdl.evaluate', '--run', f'{runs_dir}/{name}', '--save-recon', '--components']
            + (['--noise-levels', *LEVELS] if dn else []),
            [sys.executable, '-m', 'xdl.evaluate', '--run', f'{runs_dir}/{name}', '--which', 'final']]
    return ' && '.join(' '.join(f"'{c}'" if ' ' in c else c for c in cmd) for cmd in cmds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('lists', nargs='+')
    ap.add_argument('--parallel', type=int, default=2)
    ap.add_argument('--runs-dir', default='runs')
    ap.add_argument('--workers', type=int, default=4, help='DataLoader workers per job')
    ap.add_argument('--gpus', default=None, help='e.g. 0,1: one job per GPU')
    ap.add_argument('--wait', default='', help='e.g. 0:6008,1:6009: GPU 0 free only after pid 6008 ended')
    ap.add_argument('--extend', action='store_true', help='apply the convergence rule and run the extensions')
    a = ap.parse_args()
    gpus = a.gpus.split(',') if a.gpus else None
    waits = dict(w.split(':') for w in a.wait.split(',') if w)
    if gpus:
        a.parallel = len(gpus)
    names = []
    for lst in a.lists:
        for n in Path(lst).read_text().split():
            if n not in names:
                names.append(n)
    todo = [n for n in names if not (Path(a.runs_dir) / n / 'DONE').exists()
            or not any((Path(a.runs_dir) / n / 'eval').glob('test_best*'))]
    print(f'{len(names)} runs listed, {len(todo)} to do, {a.parallel} in parallel')
    Path('logs').mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    running = {}
    extra = [f'train.num_workers={a.workers}']
    def alive(pid):
        try:
            os.kill(int(pid), 0)
            return True
        except (ProcessLookupError, PermissionError, ValueError):
            return False

    def free_gpu():
        used = {g for (_, _, _, g) in running.values()}
        for g in gpus:
            if g not in used and not (g in waits and alive(waits[g])):
                return g
        return None

    def extend():
        sys.path.insert(0, str(Path(__file__).parent))
        import types
        from extend_runs import apply_rule
        new = apply_rule(types.SimpleNamespace(runs_dir=a.runs_dir, configs='configs', apply=True, budget=60,
                                               window=10, ext_epochs=180, thresh=0.1, main_only=True))
        return [n for n in new if n not in todo and n not in running]

    check = a.extend          # re-apply the convergence rule only after a job has finished
    try:
        while todo or running or check:
            if check:   # extensions of main-table runs go to the FRONT of the queue (they matter most)
                check = False
                more = extend()
                if more:
                    print(f'[{time.strftime("%H:%M")}] convergence rule: extending {" ".join(more)}', flush=True)
                    todo[:0] = more
            while todo and len(running) < a.parallel:
                g = free_gpu() if gpus else None
                if gpus and g is None:
                    break
                n = todo.pop(0)
                log = open(f'logs/{n}.log', 'a')
                jenv = dict(env, CUDA_VISIBLE_DEVICES=g) if gpus else env
                p = subprocess.Popen(job(n, a.runs_dir, extra), shell=True, stdout=log, stderr=subprocess.STDOUT, env=jenv)
                running[n] = (p, log, time.time(), g)
                print(f'[{time.strftime("%H:%M")}] start {n}' + (f' on GPU {g}' if gpus else ''), flush=True)
            for n, (p, log, t0, _g) in list(running.items()):
                if p.poll() is not None:
                    log.close()
                    st = 'ok' if p.returncode == 0 else f'FAILED (exit {p.returncode}, see logs/{n}.log)'
                    print(f'[{time.strftime("%H:%M")}] {st}: {n} after {(time.time() - t0) / 3600:.2f} h', flush=True)
                    del running[n]
                    check = a.extend
            time.sleep(20)
    except KeyboardInterrupt:
        print('stopping; running jobs are terminated and resume from last.pth next time')
        for p, log, _, _g in running.values():
            p.terminate()
    print('queue finished')


if __name__ == '__main__':
    main()
