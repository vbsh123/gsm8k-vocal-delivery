"""Split the original-prompt DIFFA follow-up. Launch via setup_diffa_mix.sh paper-{host}."""

import argparse
import errno
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
from unittest.mock import patch
from zipfile import ZipFile

from . import complete_reasoning as paper
from .utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, read_rows

OUT = paper.OUT
PORT = ROOT.parent / "diffa-mix"
SIX = PORT / "outputs/diffa-mix-1024/six-task"
BUNDLE = ROOT.parent / "diffa-reasoning-transfer.zip"
HOSTS = ("diffa", "kimi", "vox")
SIZES = {"gsm8k": 660, paper.TEMP: 125, paper.MULTI: 125, "math500": 250}


def owner(task, arm):
    # Temporal has no portable plan. Match Multistep/MATH fits to the six-task split.
    emotion = arm.split("-")[1]
    if task == paper.TEMP:
        return "diffa"
    if task == "gsm8k":
        return "vox" if emotion == "terrified" else "diffa"
    if task in (paper.MULTI, "math500"):
        return "kimi" if emotion == "terrified" or (task == "math500" and emotion == "sad") else "vox"
    raise ValueError(task)


def jobs(host):
    return [(t, a) for t in SIZES for a in paper.jobs(t) if owner(t, a) == host]


def read(path):
    return json.loads(path.read_bytes())


def portable(host):
    """Verify the original prompts, recordings and provenance of any reusable fit."""
    from run_queues.flipped_budget import WAV_HASHES

    if read(SIX / "assignment.json")["host"] != host:
        raise ValueError("This machine has a different six-task assignment")
    stamp = read(SIX / "plan.json")
    with ZipFile(BUNDLE) as archive:
        packet = json.loads(archive.read("reason.json"))
        if (sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest() != stamp["reasoning"]
                or (stamp["seed"], stamp["layer"], stamp["strength"]) != (42, 31, 1)):
            raise ValueError("Transfer fit inputs changed")
        clips = {s: archive.read(s + ".wav") for s in WAV_HASHES}
    if {s: sha256(v).hexdigest() for s, v in clips.items()} != WAV_HASHES:
        raise ValueError("Unexpected Jenny recordings")
    plans = {}
    for task, _ in jobs(host):
        if task not in plans:
            plan = packet["tasks"][task]["plan"]
            paper.verify(task, plan)
            plans[task] = plan
    return plans, clips


def check(host):
    if host != "diffa":
        portable(host)
    else:
        for task in paper.PLANS:
            paper.verify(task, read(OUT / task / "plan.json"))
        for other in ("kimi", "vox"):
            for task, arm in jobs(other):
                folder = OUT / task / arm
                if (folder / "rows.jsonl").exists() or any((folder / "answers").glob("*.json")):
                    raise ValueError(f"Already started {task} {arm} here. Recheck the split.")
        for arm in paper.jobs(paper.TRACK):
            if len(read_rows(OUT / paper.TRACK / arm / "rows.jsonl")) != 125:
                raise ValueError("Tracking results are incomplete")
    print(f"{host}: {len(jobs(host))} conditions, including any saved answers")


def original_worker(proc):
    args = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    return (args[1:] == [b"-u", b"-m", b"v2.complete_reasoning", b"run"]
            and (proc / "cwd").resolve() == ROOT.resolve()
            and any(f.resolve() == (OUT / "worker.lock").resolve() for f in (proc / "fd").iterdir()))


def handoff():
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if not original_worker(proc):
                continue
            if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
                print("Safe handoff unavailable. Waiting for the original worker lock.")
                return
            fd = os.pidfd_open(int(proc.name))
            try:
                if original_worker(proc):
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                    print("Replacing original follow-up PID", proc.name)
                    return
            finally:
                os.close(fd)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        except OSError as exc:
            if exc.errno != errno.ENOSYS:
                raise
            print("Kernel lacks pidfd support. Waiting for the original worker lock.")
            return


def prepare(host):
    if host == "diffa":
        from diffa_divergence_1k import cohort
        ref = cohort("ifeval")
        return {task: paper.prepare(task, ref) for task in ("gsm8k", paper.TEMP)}
    plans, clips = portable(host)
    paths = {s: OUT / "clips" / (s + ".wav") for s in clips}
    for style, data in clips.items():
        atomic_bytes(paths[style], data)
    result = {}
    for task, plan in plans.items():
        run = paper.make_run(task, plan, paths)
        freeze(run.root / "plan.json", plan)
        freeze(run.root / "audio.json", {s: digest(p) for s, p in paths.items()})
        result[task] = run, None  # The original host exports the neutral response text.
    return result


def export(host):
    files = set()
    assigned = jobs(host)
    if host == "diffa":
        assigned += [(t, "neutral") for t in paper.PLANS]
        assigned += [(paper.TRACK, a) for a in paper.jobs(paper.TRACK)]
    for task, arm in assigned:
        folder = OUT / task / arm
        files.update([folder.parent / "plan.json", folder / "rows.jsonl"])
        files.add(folder.parent / "audio.json")
        if (task, arm) in jobs(host):
            files.add(folder / "protocol.json")
            if arm.startswith("steered-"):
                files.add(folder / "direction.pt")
        for name in ("reuse.json", "paired-summary.json", "corrections.json"):
            if (folder / name).exists():
                files.add(folder / name)
    dest = ROOT.parent / f"reasoning-{host}.tar.gz"
    tmp = dest.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as out:
        for path in sorted(files):
            out.add(path, arcname=str(path.relative_to(OUT)))
    tmp.replace(dest)
    print("Download", dest)


def generate(host, runs):
    import torch
    from src.fast_dllm import diffa_generate as decoder
    from v2.diffa import Diffa

    cache = None if host == "diffa" else SIX

    def finish(run, base, arm, rows):
        if len(rows) != SIZES[run.task]:
            raise ValueError("Incomplete arm")
        if base is not None:
            paper.save(run, base, arm, rows)
        else:
            # Keep raw responses for scoring in the pinned local evaluation environment.
            paper.write_rows(run.root / arm / "rows.jsonl", rows)
            print(run.task, arm, len(rows), "saved for grading")

    pending = []
    for task, arm in jobs(host):
        run, base = runs[task]
        rows = paper.answers(run, arm, None, None, six_cache=cache)
        if len(rows) == SIZES[task]:
            finish(run, base, arm, rows)
        else:
            print(task, arm, len(rows), "/", SIZES[task])
            pending.append((run, base, arm))
    if not pending:
        return
    settings = pending[0][0].plan["settings"]
    if any(run.plan["settings"] != settings for run, _, _ in pending):
        raise ValueError("Incompatible model settings")
    with ExitStack() as locks:
        if cache:
            locks.enter_context(lock(SIX.parent / "worker.lock", wait=True))
        locks.enter_context(gpu())
        if cache:
            locks.enter_context(lock(PORT / "outputs/jenny-task-vectors.lock", wait=True))
        locks.enter_context(torch.inference_mode())
        with patch("v2.diffa.model_revisions", return_value=settings["checkpoint"]):
            model = Diffa(512, "answer")
        if model.settings != settings:
            raise ValueError("DIFFA checkpoint or decoder settings changed")
        for run, base, arm in pending:
            finish(run, base, arm, paper.answers(run, arm, model, decoder, six_cache=cache))


def worker(host):
    # Fail on missing runtime dependencies before handing off a running job.
    from src.fast_dllm import diffa_generate
    from diffa_reasoning_divergence import Run
    from diffa_vox_native import pause_transfer

    check(host)
    with ExitStack() as locks:
        if host == "diffa":
            handoff()
            locks.enter_context(lock(OUT / "start.lock", wait=True))
        locks.enter_context(lock(OUT / "worker.lock", wait=True))
        check(host)
        freeze(OUT / "split.json", {"host": host, "jobs": [list(j) for j in jobs(host)]})
        runs = prepare(host)
        resume = host == "vox" and pause_transfer(PORT, SIX / "launch.lock")
        try:
            with ExitStack() as portable_locks:
                if host != "diffa":
                    portable_locks.enter_context(lock(SIX / "launch.lock", wait=True))
                    portable_locks.enter_context(lock(SIX.parent / "launch.lock", wait=True))
                generate(host, runs)
                export(host)
        finally:
            if resume:
                print("Requeuing the paused Vox transfer worker.")
                subprocess.run(["bash", ROOT / "setup_diffa_mix.sh", "vox-split"], check=True)


def summary():
    if not (OUT / "split.json").exists():
        print(f"Split not initialized. Check {OUT}/split.log")
        return
    host = read(OUT / "split.json")["host"]
    done = total = 0
    for task, arm in jobs(host):
        path = OUT / task / arm
        count = len(list((path / "answers").glob("*.json")))
        done += count
        total += SIZES[task]
        state = "saved" if (path / "rows.jsonl").exists() else ""
        if not state and arm.startswith("steered-") and not (path / "direction.pt").exists():
            state = f"fit {len(list((path / 'pairs').glob('*.pt')))}/{SIZES[task]}"
        print(task, arm, f"{count}/{SIZES[task]}", state)
    print(f"{host}: {done}/{total} answers · {OUT}/split.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "summary"))
    parser.add_argument("host", nargs="?", choices=HOSTS)
    args = parser.parse_args()
    if args.action == "summary":
        summary()
    elif args.host is None:
        parser.error("Specify a host")
    elif args.action == "check":
        check(args.host)
    else:
        if args.host == "diffa" and (ROOT.parent / ".hf_home/hub").is_dir():
            os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
        worker(args.host)
