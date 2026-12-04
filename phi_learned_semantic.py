"""Start or follow the learned-semantic priority run on Phi."""
import fcntl
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/diffa-learned-semantic"
PRIORITY_LOG = ROOT / "outputs/phi-learned-semantic-priority.log"


def active():
    with (OUT / "priority.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "complete.json").is_file():
        return subprocess.call([ROOT / ".venv-diffa/bin/python", "diffa_learned_semantic.py", "summary"], cwd=ROOT)
    with ExitStack() as stack:
        logs = []
        for path in (PRIORITY_LOG, OUT / "run.log"):
            log = stack.enter_context(path.open("a+", errors="replace"))
            log.seek(0, 2)
            logs.append(log)
        child = None
        if active():
            print("Following the existing Phi priority run.", flush=True)
        else:
            child = subprocess.Popen(
                ["bash", "phi_angry_gap_priority.sh", "learned-semantic"], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=stack.enter_context(PRIORITY_LOG.open("a")), stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            print(f"Started Phi priority launcher PID {child.pid}.", flush=True)
        print(f"{sum(1 for _ in (OUT/'source').glob('*.pt'))}/120 source pairs saved. Watching new output.", flush=True)
        while True:
            # Check for exit before draining the logs to include the final lines.
            running = (child is not None and child.poll() is None) or active()
            for log in logs:
                new = log.read()
                if new:
                    print(new, end="", flush=True)
            if not running:
                if (OUT / "complete.json").is_file():
                    print("Learned-semantic run complete.")
                    return 0
                print(f"Launcher exited before completion. Worker log: {OUT / 'run.log'}")
                return 1
            time.sleep(1)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped watching. The detached launcher continues.")
