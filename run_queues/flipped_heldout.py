"""Complete the three missing natural deliveries on the original 1,024-token held-out split."""

import argparse
import json
import os
import signal
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .flipped_budget import RUNS as BUDGET_RUNS, carrier
from v2.utils import ROOT, digest, lock, read_rows
from v2.workflow import main as stage

RUNS = ROOT / "outputs/v2/diffa-flipped-heldout-natural-1024"
REFERENCE = ROOT / "data/flipped_natural_controls.json"
SIZES = {"ifbench": 150, "mathif": 210}
STYLES = ("happy", "sad", "terrified")


def prepare(task):
    ref = json.loads(REFERENCE.read_text())[task]
    ids = ref["ids"]
    if len(set(ids)) != SIZES[task] or len(ids) != SIZES[task] or ref["recipe"]["max_new_tokens"] != 1024:
        raise ValueError(f"Unexpected historical cohort or budget for {task}")
    run = RUNS / task
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        cohort = directory / "ids.json"
        cohort.write_text(json.dumps(ids))
        stage(task, ["prepare", "--run", str(run), "--model", "diffa", "--placement", "flipped",
                     "--ids", str(cohort), "--styles", *STYLES, "--unpaired", "--budget", "1024"])
        plan = json.loads((run / "plan.json").read_text())
        bank = json.dumps(plan["bank"], sort_keys=True, separators=(",", ":")).encode()
        if sha256(bank).hexdigest() != ref["bank_sha256"]:
            raise ValueError(f"The {task} held-out bank differs from the historical run")
        for name, expected in ref.get("verifier_hashes", {}).items():
            if digest(run / "release" / name) != expected:
                raise ValueError(f"Unexpected IFBench verifier: {name}")
        rows = []
        for key, request in plan["requests"].items():
            style = request["style"]
            wav = directory / f"{style}.wav"
            cached = [BUDGET_RUNS / bench / "audio" / f"{key}.wav" for bench in ("ifeval", "pbif")]
            wav.write_bytes(carrier(style, cached))
            rows.append(dict(provider="azure", question_id="carrier", request=request["ssml"], audio_path=wav.name))
        manifest = directory / "plan.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        stage(task, ["audio", "--run", str(run), "--manifest", str(manifest)])


def scored(task, ids):
    run = RUNS / task
    path = run / "natural/scores.jsonl"
    if not path.is_file():
        return False
    rows = read_rows(path)
    expected = {(q, s) for q in ids for s in STYLES}
    sha = digest(run / "plan.json")
    return (len(rows) == len(expected) and
            {(r["record"]["question_id"], r["record"]["style"]) for r in rows} == expected and
            all(r["plan_sha256"] == sha and r["metrics"] for r in rows))


def finish_scored():
    """Resume or join the existing queue and verify both scored cohorts before returning."""
    ref = json.loads(REFERENCE.read_text())
    if all(scored(task, ref[task]["ids"]) for task in SIZES):
        return
    with lock(RUNS / "dispatch.lock", wait=True):
        (RUNS / "paused").unlink(missing_ok=True)
        start(RUNS / "queue.log")
    with lock(RUNS / "queue.lock", wait=True):
        pass
    missing = [task for task in SIZES if not scored(task, ref[task]["ids"])]
    if missing:
        raise RuntimeError(f"Incomplete 1k scores for {missing}. See {RUNS / 'queue.log'}")


def pause():
    # Older handoffs may still call "start" when their pilot lock is released.
    # Persist intent before stopping an active worker so those handoffs also skip.
    (RUNS / "paused").touch()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            argv = (proc / "cmdline").read_bytes().rstrip(b"\0").decode(errors="replace").split("\0")
            pid = int(proc.name)
            if (argv[-3:] in (["-m", "v2.flipped_heldout", "run"],
                              ["-m", "run_queues.flipped_heldout", "run"])
                    and (proc / "cwd").resolve() == ROOT
                    and os.getsid(pid) == os.getpgid(pid) == pid):
                os.killpg(pid, signal.SIGTERM)
                print(f"Stopped the 1k held-out worker group {pid}.")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    print("1k held-out queue paused. Saved answers retained. Use resume to restart it.")


def start(log):
    import fcntl
    with (RUNS / "queue.lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Queue is already running. Log: {log}")
            return
        with log.open("a") as out:
            worker = subprocess.Popen([sys.executable, "-u", "-m", "v2.flipped_heldout", "run"],
                                      stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                      start_new_session=True, pass_fds=(owner.fileno(),))
    print(f"Started queue PID {worker.pid}. Log: {log}")
    return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary", "pause", "resume"))
    action = parser.parse_args().action
    os.chdir(ROOT)
    RUNS.mkdir(parents=True, exist_ok=True)
    log = RUNS / "queue.log"
    if action == "summary":
        for task, size in SIZES.items():
            subprocess.run([sys.executable, "-m", "v2.natural_summary", str(RUNS / task),
                            str(size * len(STYLES)), "--reference", str(REFERENCE)], check=True)
        return
    if action in ("start", "pause", "resume"):
        with lock(RUNS / "dispatch.lock", wait=True):
            if action == "pause":
                pause()
                return
            if action == "resume":
                (RUNS / "paused").unlink(missing_ok=True)
            if (RUNS / "paused").exists():
                print("1k held-out queue is paused.")
                return
            start(log)
        return
    if (RUNS / "paused").exists():
        print("1k held-out queue is paused.")
        return
    if Path("/workspace/.hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
    print("Waiting for the original DIFFA 2048 queue.")
    with lock(BUDGET_RUNS / "original.lock", wait=True):
        pass
    failed = []
    for task in SIZES:
        try:
            print(f"Preparing {task}.")
            prepare(task)
            for action in ("generate", "score"):
                subprocess.run([sys.executable, "-u", "-m", f"v2.benchmarks.{task}", action,
                                "--run", str(RUNS / task)], check=True)
        except Exception:
            import traceback
            traceback.print_exc()
            failed.append(task)
    if failed:
        raise SystemExit(f"Failed: {', '.join(failed)}. See {log}.")


if __name__ == "__main__":
    main()
