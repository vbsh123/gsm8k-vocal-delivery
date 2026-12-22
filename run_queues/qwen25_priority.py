"""Give Qwen2.5 priority over resumable Kimi generation in this checkout."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import signal
import time

from run_queues.kimi_x2_after_qwen import KIMI_PYTHON
from v2.utils import ROOT, lock


def jobs():
    base = ROOT / 'outputs/kimi-spoken-1k-divergence-all'
    top = base / 'top4-reverse'
    dev = ROOT / 'outputs/kimi-spoken-ifeval-1024-divergence-sweep/dev-bidirectional-1'
    # Acquire the outer launch locks first, in the same order as the L23 worker.
    return (
        (top/'l23/worker.lock', 'kimi_top_reverse.py', ['--l23']),
        (top/'worker.lock', 'kimi_top_reverse.py', []),
        (dev/'worker.lock', 'kimi_bidirectional_dev.py', []),
        (base/'strengths/worker.lock', 'divergence_strengths.py', []),
    )


def args(proc):
    return [os.fsdecode(s) for s in (proc/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')]


def owns(proc, path):
    return any(fd.resolve() == path for fd in (proc/'fd').iterdir())


def target(proc, job):
    """Match a generator, its supervising worker, checkout and locks. Skip scoring."""
    lease, name, flags = job
    script = str(ROOT/name)
    prefix = ['kimi'] if name == 'divergence_strengths.py' else []
    if args(proc) != [str(KIMI_PYTHON), '-u', script, *prefix, 'generate', *flags]:
        return False
    pid = int(proc.name)
    parent = proc.parent/((proc/'stat').read_text().rsplit(')', 1)[1].split()[1])
    if (proc/'cwd').resolve() != ROOT or (parent/'cwd').resolve() != ROOT:
        return False
    cmd = args(parent)
    if name == 'kimi_bidirectional_dev.py':
        if cmd[-1:] != ['run'] or len(cmd) < 3 or (ROOT/cmd[-2]).resolve() != ROOT/name:
            return False
    else:
        expected = ['-u', script, *prefix, 'worker', *flags]
        if cmd[1:1+len(expected)] != expected or os.getsid(pid) != int(parent.name):
            return False
    return (owns(parent, lease) and owns(proc, ROOT/'outputs/jenny-task-vectors.lock')
            and not (proc/'task'/proc.name/'children').read_text().strip())


def stop_generator():
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if args(proc)[:2] != [str(KIMI_PYTHON), '-u']:
                continue
            job = next((job for job in jobs() if target(proc, job)), None)
            if job is None:
                continue
            pid = int(proc.name)
            # Some Conda Python builds omit pidfds. Check process start time there.
            started = (proc/'stat').read_text().rsplit(')', 1)[1].split()[19]
            handle = None
            if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
                handle = os.pidfd_open(pid)
            try:
                if not target(proc, job):
                    continue
                if job[1] == 'kimi_top_reverse.py':
                    # The running parent checks this marker in finally, even on SIGTERM.
                    flag = ROOT/'outputs/kimi-spoken-1k-divergence-all/top4-reverse/resume-strengths'
                    if flag.exists():
                        flag.replace(flag.with_name('paused-by-qwen25'))
                if handle is not None:
                    signal.pidfd_send_signal(handle, signal.SIGTERM)
                elif (proc/'stat').read_text().rsplit(')', 1)[1].split()[19] == started:
                    os.kill(pid, signal.SIGTERM)
                else:
                    continue
                print(f'Stopping {job[1]} generator PID {pid}. Saved answers retained.', flush=True)
                return
            finally:
                if handle is not None:
                    os.close(handle)
        except (FileNotFoundError, NotADirectoryError, ProcessLookupError, PermissionError):
            continue


@contextmanager
def priority(timeout=180):
    """Block relaunches until Qwen exits. Leave Kimi stopped even if Qwen fails."""
    with ExitStack() as held:
        deadline = time.monotonic() + timeout
        for path, _, _ in jobs():
            while True:
                try:
                    held.enter_context(lock(path))
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f'Could not safely take over from Kimi. Check {path} and lslocks.')
                    stop_generator()
                    time.sleep(0.5)
        print('Kimi queues stopped or idle. No automatic restart. Acquiring GPU for Qwen2.5.', flush=True)
        yield


def pause_reverse(out, proc_root=Path('/proc')):
    """Interrupt only this checkout's held-out reverse generator after preflight."""
    _pause(out, 'qwen25_reverse.py', 'run', proc_root)


def pause_old_sweeps(layers, double, proc_root=Path('/proc')):
    # Stop the queued layer worker first, so it cannot take over when ×2 exits.
    _pause(layers, 'qwen25_layers.py', 'layers', proc_root)
    _pause(double, 'qwen25_l20.py', 'x2', proc_root)


def _pause(out, script, action, proc_root):
    def matches(proc):
        cmd = args(proc)
        return (len(cmd) == 4 and cmd[1] == '-u' and cmd[3] == action
                and (proc/'cwd').resolve() == ROOT
                and (ROOT/cmd[2]).resolve() == ROOT/script
                and owns(proc, out/'worker.lock')
                and (action == 'layers' or owns(proc, ROOT/'outputs/jenny-task-vectors.lock')))

    for proc in proc_root.glob('[0-9]*'):
        try:
            if not matches(proc):
                continue
            pid = int(proc.name)
            started = (proc/'stat').read_text().rsplit(')', 1)[1].split()[19]
            handle = None
            if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
                handle = os.pidfd_open(pid)
            try:
                if not matches(proc) or (proc/'stat').read_text().rsplit(')', 1)[1].split()[19] != started:
                    continue
                if handle is not None:
                    signal.pidfd_send_signal(handle, signal.SIGTERM)
                else:
                    os.kill(pid, signal.SIGTERM)
                print(f'Pausing Qwen2.5 {script} {action} PID {pid}. Completed answers retained.', flush=True)
                return
            finally:
                if handle is not None:
                    os.close(handle)
        except (FileNotFoundError, ProcessLookupError, PermissionError, NotADirectoryError):
            continue
    print(f'No active {script} {action} found. Checking sweep locks.', flush=True)
