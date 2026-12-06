"""Handoff from original DIFFA's resumable standard steering queue to a global-steering run."""

import os
import signal
from contextlib import contextmanager
from pathlib import Path

from v2.utils import ROOT, lock

GATE = ROOT / "outputs/diffa-global-steering/priority.lock"


def standard_worker():
    from run_queues.if_overnight import RUNS

    # The standard launcher creates a private session and holds start.lock throughout.
    # Confirm both the lock and the exact module, cwd and session before sending a signal.
    path = RUNS["diffa"] / "start.lock"
    if not path.is_file():
        return None
    try:
        with lock(path):
            return None
    except BlockingIOError:
        pass
    for proc in Path("/proc").glob("[0-9]*"):
        pid = int(proc.name)
        try:
            cmd = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
            if cmd[1:] != [b"-u", b"-m", b"run_queues.if_overnight", b"diffa", b"run"]:
                continue
            if (
                (proc / "cwd").resolve() != ROOT
                or os.getsid(pid) != pid
                or os.getpgid(pid) != pid
            ):
                continue
            if any(fd.resolve() == path for fd in (proc / "fd").iterdir()):
                return pid
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return None


@contextmanager
def global_priority():
    from run_queues.if_overnight import RUNS, start

    with lock(GATE, wait=True):
        pid = standard_worker()
        if pid is not None:
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            print(
                f"Yielding standard steering session {pid}; saved fits and answers are resumable.",
                flush=True,
            )
            with lock(RUNS["diffa"] / "start.lock", wait=True):
                pass
            # Rearm immediately behind GATE. An exception or process exit also releases it.
            start("diffa")
        print("Original DIFFA global steering has priority.", flush=True)
        yield


if __name__ == "__main__":
    # Wrap a legacy foreground global-steering run; launchers that detach would release the gate.
    import argparse
    import subprocess
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "script", type=Path, help="Original DIFFA foreground experiment script"
    )
    parser.add_argument("arguments", nargs="+")
    args = parser.parse_args()
    script = args.script.resolve()
    if (
        script.parent != ROOT
        or not script.name.startswith("diffa_")
        or not script.is_file()
        or args.arguments[0] != "run"
    ):
        parser.error("Supply a repository DIFFA script and its foreground run action.")
    if script.name == "diffa_spoken_timing_transfer.py":
        parser.error(
            "This experiment takes priority automatically; launch it directly."
        )
    with global_priority():
        subprocess.run(
            [sys.executable, "-u", str(script), *args.arguments], cwd=ROOT, check=True
        )
