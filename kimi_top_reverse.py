"""Prioritize Kimi 1k angry IFEval −1 on the four best +1 layers, then resume strengths."""
import argparse
import fcntl
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path.cwd()))
import divergence_strengths as strengths
import kimi_spoken_divergence as k
from v2.utils import ROOT, digest, gpu, lock

SCRIPT = Path(__file__).resolve()
OUT = k.OUT / 'top4-reverse'
LEASE = k.OUT / 'strengths/worker.lock'
TASK, STYLE = 'ifeval', 'angry'
LAYERS = (22, 26, 23, 9)
L23_EXTRA = (-1.5, -2., -0.5)


def plus():
    spec = k.read(k.OUT / TASK / 'protocol.json')
    if spec['budget'] != 1024 or len(set(spec['test'])) != 254 or len(spec['test']) != 254:
        raise ValueError('Expected 254 held-out 1k prompts')
    if not k.prior_ifeval(spec, 22, 1):
        raise ValueError('Missing original 1k +1 scores')
    raw = k.read(k.sweep.OUT / 'test-x1/paired.json')
    def rank(name):
        return tuple(raw['results'][name][mode]['gain_pp'] for mode in ('strict_prompt', 'loose_prompt'))
    top = sorted(raw['arms'], key=rank, reverse=True)[:4]
    if len(raw['arms']) != 28 or {raw['arms'][name][1] for name in top} != set(LAYERS):
        raise ValueError('The saved +1 ranking differs from the requested shortlist')
    if digest(k.vector_file(TASK, STYLE)) != k.read(k.sweep.OUT / 'selection.json')['vectors']:
        raise ValueError('The fitted vectors changed')
    if not done(22):
        raise ValueError('Missing expected L22 −1 scores from the running sweep')
    return raw


def done(layer, strength=-1.):
    return bool(k.completed(TASK, STYLE, layer, strength))


def progress(layer, strength=-1.):
    folder = k.folder(layer, strength) / TASK / STYLE
    return len(list((folder / 'answers' / STYLE).glob('*.json')))


def summary(l23=False):
    from scipy.stats import binomtest
    raw = plus()
    total = len(raw['ids'])
    print('Exploratory Kimi 1k IFEval. Matched prompts per setting. Unadjusted exact McNemar tests.')
    print('Layer   neg  metric  neutral     neg      +1      neg pp   +1 pp   gap pp  p(neg vs 0)  p(+ vs neg)  p(+ > 0)  p(neg < 0 < +)')
    settings = ([(23, x) for x in (-2., -1.5, -1., -.5)] if l23 else [(l, -1.) for l in LAYERS])
    for layer, x in settings:
        name = f'divergence-all-L{layer:02d}-x1'
        prefix = f'L{layer:02d} {x:5g}'
        complete = done(layer, x)
        if complete:
            neg = k.read(k.folder(layer, x) / TASK / STYLE / 'paired.json')['scores']['']
        elif progress(layer, x):
            # Reuse official scoring in memory. Only the worker writes paired.json.
            neg = k.score(TASK, STYLE, layer, x, return_scores=True).get('', {})
        else:
            neg = {}
        if not set(neg) <= set(raw['ids']) or (complete and len(neg) != total):
            raise ValueError(f'Unexpected matched IDs for {prefix}')
        state = 'scored' if complete else 'live' if neg else 'pending'
        print(f'{prefix}  {len(neg)}/{total} ({len(neg)/total:.1%}) {state}', flush=True)
        if not neg:
            continue
        triples = []
        for q, n, y in zip(raw['ids'], raw['metrics']['neutral'], raw['metrics'][name], strict=True):
            if q not in neg:
                continue
            if neg[q]['neutral'] != n:
                raise ValueError(f'Different neutral scores for {q}')
            triples.append((neg[q]['edited'], n, y))
        for metric in ('strict_prompt', 'loose_prompt'):
            rows = [tuple(int(d[metric]) for d in triple) for triple in triples]
            def test(i, j, alternative):
                wins = sum(r[j] > r[i] for r in rows)
                losses = sum(r[i] > r[j] for r in rows)
                return binomtest(wins, wins+losses, alternative=alternative).pvalue if wins+losses else 1.
            m, n, p = [100*sum(col)/len(rows) for col in zip(*rows)]
            forward = test(1, 2, 'greater')
            both = max(test(0, 1, 'greater'), forward)
            print(f'{prefix} {metric.split("_")[0]:6} {n:7.2f}% {m:7.2f}% {p:7.2f}% {m-n:+7.2f} {p-n:+7.2f} {p-m:+8.2f}'
                  f' {test(0, 1, "two-sided"):12.4g} {test(0, 2, "two-sided"):12.4g} {forward:9.4g} {both:13.4g}')


def arguments(proc):
    return [os.fsdecode(x) for x in (proc / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')]


def owns(proc, path):
    return any(fd.resolve() == path for fd in (proc / 'fd').iterdir())


def generator():
    """Recognize only the exact generator child of the locked Kimi strength worker."""
    for proc in Path('/proc').glob('[0-9]*'):
        pid = int(proc.name)
        try:
            cmd = arguments(proc)
            if cmd[1:5] != ['-u', str(strengths.SCRIPT), 'kimi', 'worker']:
                continue
            if (os.getsid(pid) != pid or (proc/'cwd').resolve() != ROOT or not owns(proc, LEASE)):
                continue
            for child in (proc / 'task' / proc.name / 'children').read_text().split():
                path = proc.parent / child
                if (arguments(path) == [str(k.KIMI_PYTHON), '-u', str(strengths.SCRIPT), 'kimi', 'generate']
                        and os.getsid(int(child)) == pid and (path/'cwd').resolve() == ROOT
                        and owns(path, ROOT/'outputs/jenny-task-vectors.lock')):
                    start = (path/'stat').read_text().rsplit(')', 1)[1].split()[19]
                    return int(child), start
        except (FileNotFoundError, PermissionError, ProcessLookupError, NotADirectoryError):
            continue
    return None


def active():
    try:
        with lock(LEASE):
            return False
    except BlockingIOError:
        return True


@contextmanager
def priority():
    OUT.mkdir(parents=True, exist_ok=True)
    resume = OUT / 'resume-strengths'
    if active():
        import kimi_livebench_natural as lb
        if not lb.completed():
            raise RuntimeError('Strengths are not in the resumable generation stage.')
        deadline = time.monotonic() + 180
        while active():
            if time.monotonic() >= deadline:
                raise RuntimeError('Could not confirm an idle scoring boundary. Left sweep alone.')
            target = generator()
            if target is None:
                time.sleep(2)
                continue
            pid, _ = target
            fd = None
            try:
                if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
                    fd = os.pidfd_open(pid)
                if Path(f'/proc/{pid}/task/{pid}/children').read_text().strip():
                    time.sleep(2)
                    continue
                if generator() != target:
                    continue
                print(f'Pausing Kimi strengths generator {pid}. Completed answers are saved.')
                resume.touch()
                if fd is not None:
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                else:
                    os.kill(pid, signal.SIGTERM)
                break
            except (ProcessLookupError, FileNotFoundError):
                continue
            finally:
                if fd is not None:
                    os.close(fd)
    try:
        with lock(LEASE, wait=True), lock(k.HANDOFF / 'queue.lock', wait=True):
            yield
    finally:
        if resume.exists():
            print('Resuming the Kimi strength sweep from saved answers.')
            strengths.start('kimi', k)
            if not active():
                raise RuntimeError('Check the strength log and run divergence_strengths.py kimi start')
            resume.unlink()


def pending(l23):
    if l23:
        return [(23, x) for x in L23_EXTRA if not done(23, x)]
    return [(layer, -1.) for layer in LAYERS[1:] if not done(layer)]


def generate(l23=False):
    import torch
    cohort = k.prepare(TASK)
    with gpu(), torch.inference_mode():
        model = None
        for layer, x in pending(l23):
            if model is None:
                model = k.sweep.fit.Kimi(1024)
            print(f'Generating L{layer:02d} ×{x:g} with the saved divergence fit.')
            k.generate_arm(model, None, TASK, STYLE, layer, x, cohort, reuse=True)
            subprocess.run([k.SCORER, '-u', SCRIPT, 'score', '--strength', str(x),
                            '--layer', str(layer)], cwd=ROOT, check=True)
            if not done(layer, x):
                raise RuntimeError(f'Incomplete scores for L{layer:02d} ×{x:g}')


def worker(l23=False):
    # Serialize the optional follow-up behind the original shortlist, including
    # its handoff to the main sweep. Only one worker may manage the resume flag.
    if l23:
        print('Waiting for the original shortlist to finish.')
        with lock(OUT / 'worker.lock', wait=True):
            if not done(23):
                raise RuntimeError('Finish L23 −1 before the follow-up.')
            run_queue(True)
    else:
        run_queue(False)


def run_queue(l23):
    plus()
    if pending(l23) or (OUT/'resume-strengths').exists():
        k.prepare(TASK)
        env = dict(os.environ, HF_HOME=str(k.sweep.HUB.parent), HF_HUB_DISABLE_XET='1')
        env.pop('TRANSFORMERS_CACHE', None)
        with priority():
            cmd = [k.KIMI_PYTHON, '-u', SCRIPT, 'generate']
            subprocess.run(cmd + (['--l23'] if l23 else []), cwd=ROOT, env=env, check=True)
    summary(l23)


def start(l23=False):
    if not k.SCORER.is_file() or not k.KIMI_PYTHON.is_file():
        raise RuntimeError('Use the existing Kimi machine.')
    summary(l23)
    if not pending(l23) and not (OUT/'resume-strengths').exists():
        return
    folder = OUT / 'l23' if l23 else OUT
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'worker.lock').open('a') as lease, (folder / 'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Already queued or running.')
            return
        cmd = [k.SCORER, '-u', SCRIPT, 'worker']
        child = subprocess.Popen(cmd + (['--l23'] if l23 else []), cwd=ROOT,
                                 start_new_session=True, pass_fds=(lease.fileno(),),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Priority worker PID {child.pid}. Log at {log.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('summary', 'start', 'worker', 'generate', 'score'))
    parser.add_argument('--layer', type=int, choices=LAYERS[1:])
    parser.add_argument('--l23', action='store_true', help='After the shortlist, prioritize L23 −1.5, −2 and −0.5, then resume strengths.')
    parser.add_argument('--strength', type=float, default=-1., choices=(-1., *L23_EXTRA))
    args = parser.parse_args()
    if args.action == 'score':
        if args.layer is None or (args.layer != 23 and args.strength != -1):
            parser.error('Only L23 supports the extra strengths.')
        k.score(TASK, STYLE, args.layer, args.strength, final=True)
    else:
        dict(start=start, worker=worker, generate=generate, summary=summary)[args.action](args.l23)
