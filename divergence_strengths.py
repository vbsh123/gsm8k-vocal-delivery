"""Queue 1k divergence strengths after the current ×1 worker on each GPU machine."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from v2.utils import ROOT, gpu, lock

SCRIPT = Path(__file__).resolve()
TASKS = ('ifeval', 'mathif', 'pbif')
STYLES = ('angry', 'happy', 'sad', 'terrified')
STRENGTHS = (-2., -1.5, -1., -.5, .5, 1.5, 2.)
JOBS = tuple((t, s) for s in STYLES for t in TASKS)
LAYER = 22
REUSED = ('ifeval', 'angry', 2.)


def grid(model):
    for x in STRENGTHS:
        for t, s in JOBS:
            if model == 'kimi' and (t, s, x) == REUSED:
                continue
            yield t, s, x


def runner(model):
    if model == 'diffa':
        import diffa_divergence_1k as run
    else:
        import kimi_spoken_divergence as run
    return run


def invoke(python, model, action, *args, env=None):
    subprocess.run([python, '-u', SCRIPT, model, action, *map(str, args)],
                   cwd=ROOT, env=env, check=True)


def diffa_worker(d):
    import torch
    print('Waiting for DIFFA ×1 to finish, including its current LiveBench jobs.')
    with (lock(d.OUT / 'start.lock', wait=True), lock(d.OUT / 'worker.lock', wait=True),
          lock(d.pilot.OUT / 'worker.lock', wait=True)):
        # Only the older whole-answer queues can be paused by this priority context.
        # Hold their launch locks and the 2k gate across all strengths and scoring.
        with d.pilot.priority(resume_after=False), ExitStack() as stack, torch.inference_mode():
            data = {t: d.cohort(t) for t in TASKS}
            for t, s in JOBS:
                if not d.complete(data[t], s):
                    raise RuntimeError(f'Finish DIFFA ×1 first. Missing {t} {s}')
            model = None
            for t, s, x in grid('diffa'):
                if d.complete(data[t], s, x):
                    continue
                print(f'DIFFA {t} {s} L31 ×{x:g}', flush=True)
                if model is None:
                    stack.enter_context(gpu())
                    model = d.Diffa(1024, 'answer')
                if model.settings != data[t].settings or d.pilot.LAYER != 31:
                    raise ValueError('Changed DIFFA decoder or layer')
                d.generate(model, None, data[t], s, strength=x)
                invoke(sys.executable, 'diffa', 'score', t, s, x)
                if not d.complete(data[t], s, x):
                    raise RuntimeError(f'Incomplete DIFFA scores for {t} {s} ×{x:g}')
    print('DIFFA strengths complete. Older queues remain paused.')


def kimi_generate(k):
    import torch
    cohorts = {t: k.prepare(t) for t in TASKS}
    with gpu(), torch.inference_mode():
        model = None
        for t, s, x in grid('kimi'):
            if k.completed(t, s, LAYER, x):
                continue
            if model is None:
                model = k.sweep.fit.Kimi(1024)
            print(f'Kimi {t} {s} L22 ×{x:g}', flush=True)
            k.generate_arm(model, None, t, s, LAYER, x, cohorts[t], reuse=True)
            invoke(k.SCORER, 'kimi', 'score', t, s, x)
            if not k.completed(t, s, LAYER, x):
                raise RuntimeError(f'Incomplete Kimi scores for {t} {s} ×{x:g}')


def kimi_worker(k, synthesize=False, allow_shm=False):
    import kimi_livebench_natural as lb
    print('Waiting for the current Kimi ×1 worker and queue.')
    with ExitStack() as stack:
        for path in (k.folder(LAYER, 1) / 'worker.lock', k.sweep.OUT / 'test-x1/worker.lock',
                     k.sweep.OUT / 'worker.lock', k.HANDOFF / 'queue.lock'):
            stack.enter_context(lock(path, wait=True))
        if not k.all_scored((LAYER,), 1):
            raise RuntimeError('Finish Kimi L22 ×1 before resuming this queue.')
        spec = k.read(k.OUT / 'ifeval/protocol.json')
        if not all(k.prior_ifeval(spec, LAYER, x) for x in (1, 2)):
            raise RuntimeError('Missing angry IFEval L22 ×1 or ×2 scores')
        env = dict(os.environ, HF_HOME=str(k.sweep.HUB.parent), HF_HUB_DISABLE_XET='1')
        env.pop('TRANSFORMERS_CACHE', None)
        if not lb.completed():
            print('Evaluating Kimi on spoken LiveBench, natural deliveries only.')
            plan = lb.prepare(synthesize=synthesize, allow_shm=allow_shm)
            invoke(k.KIMI_PYTHON, 'kimi', 'natural', env=env)
            lb.score(plan)
        print('LiveBench scored. Reusing angry IFEval L22 ×2 and all ×1 fits.')
        invoke(k.KIMI_PYTHON, 'kimi', 'generate', env=env)
    print('Kimi strengths complete.')


def start(model, run, synthesize=False, allow_shm=False):
    out = run.OUT / 'strengths'
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        paths = [out / 'worker.lock']
        if model == 'kimi':
            if not run.SCORER.is_file() or not run.KIMI_PYTHON.is_file():
                raise RuntimeError('Start on the Kimi machine with both environments.')
            paths.extend(run.folder(LAYER, x) / 'worker.lock' for x in STRENGTHS)
        leases = []
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            lease = stack.enter_context(path.open('a'))
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f'Already queued or running at {path.parent}. No new worker.')
                return
            leases.append(lease.fileno())
        if model == 'kimi':
            # Fail immediately if the recordings are missing, before waiting overnight.
            import kimi_livebench_natural as lb
            if not lb.completed():
                lb.prepare(synthesize=synthesize, check_only=True, allow_shm=allow_shm)
        log = stack.enter_context((out / 'run.log').open('a'))
        cmd = [sys.executable, '-u', SCRIPT, model, 'worker']
        if synthesize:
            cmd.append('--synthesize-missing')
        if allow_shm:
            cmd.append('--allow-shm')
        proc = subprocess.Popen(cmd,
                                cwd=ROOT, pass_fds=tuple(leases), start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued {model} after ×1, PID {proc.pid}. Log: {log.name}')


def display(t, s, x, results):
    for metric, r in results.items():
        if metric.endswith('all_seven') or ' instructions_' in metric:
            continue
        if 'native' in r:
            a, b = r['native'], r['steered']
        elif 'neutral' in r:
            a, b = r['neutral'], r['edited']
        else:
            a, b = r['baseline_correct']/r['pairs'], r['steered_correct']/r['pairs']
        p = r.get('mcnemar_exact_p', r.get('p'))
        test = 'McNemar' if 'wins' in r else 'paired t'
        suffix = f'{test} p={p:.4g}' if p is not None else 'p unavailable'
        ci = r.get('ci95_gain_pp', r.get('ci95_pp'))
        interval = f' 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]' if ci else ''
        print(f'  {t} {s} ×{x:g} {metric} {a:.1%} → {b:.1%} ({r["gain_pp"]:+.2f} pp){interval} {suffix}')


def diffa_results(result):
    return {f"{r['order']} {r['metric']}".strip(): r for r in result['results']}


def summary(model, run, only=None):
    out = run.OUT / 'strengths'
    print(f'{model} 1024 · divergence-all · unadjusted comparisons vs neutral', flush=True)
    if (out / 'run.log').is_file():
        try:
            with lock(out / 'worker.lock'):
                status = 'Stopped or finished'
        except BlockingIOError:
            status = 'Worker active'
        with (out / 'run.log').open('rb') as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 4096))
            lines = log.read().decode(errors='replace').splitlines()
        print(f'{status} · {lines[-1] if lines else "starting"}', flush=True)
    if model == 'kimi':
        # LiveBench and IFEval import incompatible packages with the same name.
        invoke(sys.executable, 'kimi', 'natural-summary')
    total = saved = 0
    for x in STRENGTHS:
        if only is not None and x != only:
            continue
        n = done = scored = 0
        for t, s in JOBS:
            size = dict(ifeval=271 if model == 'diffa' else 254, mathif=210, pbif=198)[t]
            n += size
            if model == 'diffa':
                root = run.folder(t, s, x)
                count = len(list((root / 'answers').glob('*.json')))
                marker = root / 'paired-summary.json'
                results = diffa_results(run.read(marker)) if marker.is_file() else None
            elif (t, s, x) == REUSED:
                spec = run.OUT / 'ifeval/protocol.json'
                results = run.prior_ifeval(run.read(spec), LAYER, x) if spec.is_file() else None
                count = size if results else 0
                if results:
                    print('  Reused from the 1k layer sweep')
            else:
                root = run.folder(LAYER, x) / t / s
                count = len(list((root / 'answers' / s).glob('*.json')))
                results = run.completed(t, s, LAYER, x)
            done += count
            if results:
                scored += 1
                display(t, s, x, results)
            elif count:
                print(f'  Live {t} {s} {count}/{size} ({count/size:.1%})', flush=True)
                invoke(sys.executable, model, 'live', t, s, x)
        print(f'×{x:g} {done}/{n} ({done/n:.1%}), {scored}/{len(JOBS)} scored', flush=True)
        total += n
        saved += done
    print(f'Total including reused scores {saved}/{total} ({saved/total:.1%}). Log: {run.OUT/"strengths/run.log"}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=('diffa', 'kimi'))
    p.add_argument('action', choices=('start', 'worker', 'summary', 'natural-summary', 'natural', 'generate',
                                     'score', 'live'))
    p.add_argument('task', nargs='?', choices=TASKS)
    p.add_argument('style', nargs='?', choices=STYLES)
    p.add_argument('strength', type=float, nargs='?', choices=STRENGTHS)
    p.add_argument('--only', type=float, choices=STRENGTHS, help='Filter the summary by strength')
    p.add_argument('--synthesize-missing', action='store_true',
                   help='Authorize paid Azure Speech synthesis of missing Kimi LiveBench clips')
    p.add_argument('--allow-shm', action='store_true',
                   help='Allow temporary WAV storage in /dev/shm when workspace space is low')
    args = p.parse_args()
    if args.allow_shm and not args.synthesize_missing:
        p.error('--allow-shm requires --synthesize-missing')
    if args.synthesize_missing and (args.model != 'kimi' or args.action not in ('start', 'worker')):
        p.error('--synthesize-missing is only for Kimi startup')
    model, action = args.model, args.action
    os.chdir(ROOT)
    if (ROOT.parent / '.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent / '.hf_home'))
    run = runner(model)
    if action == 'start':
        start(model, run, args.synthesize_missing, args.allow_shm)
    elif action == 'worker':
        if model == 'diffa':
            diffa_worker(run)
        else:
            kimi_worker(run, args.synthesize_missing, args.allow_shm)
    elif action == 'summary':
        summary(model, run, args.only)
    elif action in ('score', 'live'):
        t, s, x = args.task, args.style, args.strength
        if (t, s, x) not in grid(model):
            p.error('Expected a new sweep setting')
        if model == 'diffa':
            results = diffa_results(run.score(run.cohort(t), s, final=action == 'score', strength=x))
        else:
            results = run.score(t, s, LAYER, x, final=action == 'score')
        display(t, s, x, results)
    elif model != 'kimi':
        p.error('Only Kimi has a natural LiveBench stage')
    elif action == 'generate':
        kimi_generate(run)
    else:
        import kimi_livebench_natural as lb
        if action == 'natural':
            lb.generate()
        else:
            lb.report(lb.RUN, lb.TOTAL)


if __name__ == '__main__':
    main()
