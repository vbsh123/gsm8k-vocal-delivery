"""Resume original DIFFA after the disk outage, behind running BBH and PBIF jobs."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

from . import full_reasoning as full, spoken_pair as pair
from .utils import ROOT, lock

MODULE = "v2.diffa_resume"
RAM = Path("/dev/shm")
LOG = pair.OUT / "resume.log"
GSM = "kimi-gsm8k-audio.tar.gz"
INPUTS = {"mathif": (pair.media.MATH, pair.media.MORE), "gsm8k": (GSM,)}
# Exact PC backups for this run. Partial uploads are left untouched.
FILES = {
    pair.media.MATH: (1539367535, "38701d45a9206023d6d42d3bdbf00e8fe6b5854284f21d657f8728b944b05b9e"),
    pair.media.MORE: (2170033660, "877887fe6daaf25b3bf7b344500511f787b73a3e4212504fb22e95a06d994f96"),
    GSM: (4154417276, "7062576ac24f2caf4376e434d331993c3679c9f59d2bdf1e2823114bbc3e0a31"),
}


def uploads(tasks=INPUTS):
    paths = {}
    for name, (expected, checksum) in FILES.items():
        if not any(name in INPUTS[t] for t in tasks):
            continue
        for path in (RAM/"incoming"/name, RAM/name, RAM/"audio-inbox"/name):
            if not path.is_file():
                continue
            size = path.stat().st_size
            if size != expected:
                print("Partial or different file", path, size, "expected", expected)
                continue
            h = sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(4 * 1024**2), b""):
                    h.update(block)
            if h.hexdigest() == checksum:
                paths[name] = str(path)
                break
            print("Checksum mismatch", path)
        if name not in paths:
            print("Waiting for", RAM/"incoming"/name)
    return paths


def ready_task(pending, paths):
    for task, names in INPUTS.items():
        if task in pending and all(name in paths for name in names):
            return task


def run_pair(model, task, paths):
    if task in INPUTS:
        os.environ["DIFFA_VERIFIED_UPLOADS"] = json.dumps(paths)
        pair.child("import", model, task)
    pair.child("generate", model, task)
    pair.child("score", model, task)


def extra(job):
    full.child("diffa", "generate", job)
    full.child("diffa", "score", job)
    full.archive("diffa")


def schedule(pbif_failed=False):
    # Run ready imports first. Never sleep holding the GPU locks.
    missing = [t for t in INPUTS if not pair.result("diffa", t).is_file()]
    retry = [(m,t) for m in pair.LAYERS for t in pair.BBH if not pair.result(m,t).is_file()]
    pending = [j for j in full.JOBS["diffa"] if not (full.OUT.joinpath(*j)/"full/summary.json").is_file()]
    failures = ["pbif"] if pbif_failed else []
    while missing or retry or pending:
        paths = uploads(missing) if missing else {}
        task = ready_task(missing, paths)
        if task:
            missing.remove(task)
            model = "diffa"
        elif retry:
            model, task = retry.pop(0)
        else:
            job = next((j for j in pending if j[1]=="written" or pair.result(j[0],j[2]).is_file()), None)
            if job is None:
                if missing:
                    time.sleep(120)
                    continue
                failures.extend(pending)
                break
            pending.remove(job)
        with lock(pair.prior.OUT/"worker.lock", wait=True), lock(full.kr.LEASE, wait=True):
            try:
                if task:
                    print("Resuming", model, task)
                    run_pair(model, task, paths)
                else:
                    print("Additional delivery", *job)
                    extra(job)
            except (OSError, ValueError, subprocess.CalledProcessError) as e:
                label = (model, task) if task else job
                print("Incomplete", label, e)
                failures.append(label)
    full.archive("diffa")
    if failures:
        raise SystemExit(f"Check failed jobs and resume: {failures}")
    print("Completed spoken recovery and additional delivery.")


def worker():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    print("Verifying uploads before waiting for BBH")
    print("Verified", *uploads().values())
    print("Waiting for the existing spoken pair worker to release its lock")
    with lock(pair.OUT/"worker.lock", wait=True):
        # Use the original lock even though the new files live in RAM.
        old = ROOT/"outputs/reasoning-extra-delivery"
        with lock(old/"worker.lock", wait=True):
            # Preserve any pre-outage answers, plans and their exact audio links.
            for job in full.JOBS["diffa"]:
                src, dst = old.joinpath(*job), full.OUT.joinpath(*job)
                if src.exists() and not dst.exists():
                    tmp = dst.with_name(dst.name+".copy")
                    shutil.copytree(src, tmp, symlinks=True, dirs_exist_ok=True)
                    tmp.rename(dst)
            pbif_failed = False
            with lock(pair.prior.OUT/"worker.lock", wait=True):
                if not (pair.prior.OUT/"pbif/natural/summary.json").exists() or not pair.prior.result("pbif").exists():
                    print("PBIF export missing, retrying from checkpoints")
                    try:
                        pair.prior.worker(["pbif"])
                    except (SystemExit, OSError) as e:
                        pbif_failed = True
                        print("Check PBIF separately", e)
            schedule(pbif_failed=pbif_failed)


def start():
    for path in (pair.GRADE, pair.KIMI, full.kr.BUNDLE, pair.prior.OUT/"pbif/plan.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if shutil.disk_usage(RAM).free < 20*1024**3:
        raise SystemExit("Insufficient /dev/shm space for both audio sets and results")
    (RAM/"incoming").mkdir(exist_ok=True)
    tmp = pair.OUT/"tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    with (pair.OUT/"resume.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already queued", LOG)
            return
        env = dict(os.environ, TMPDIR=str(tmp), DIFFA_EXTRA_IN_RAM="1", PYTHONDONTWRITEBYTECODE="1")
        for name in ("AZURE_SPEECH_KEY","AZURE_SPEECH_REGION","DIFFA_VERIFIED_UPLOADS"):
            env.pop(name, None)
        with LOG.open("a") as log:
            proc = subprocess.Popen([pair.GRADE,"-u","-m",MODULE,"worker"], env=env, cwd=ROOT,
                                    pass_fds=(lease.fileno(),), start_new_session=True,
                                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        print("Recovery PID", proc.pid, "Log", LOG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start","worker","summary"))
    action = parser.parse_args().action
    if action == "start":
        start()
    elif action == "worker":
        if full.OUT != pair.OUT/"reasoning-extra-delivery":
            parser.error("Use start to set the recovery paths")
        worker()
    else:
        print("Verified", *uploads().values())
        full.OUT = pair.OUT/"reasoning-extra-delivery"
        pair.prior.summary(["pbif"])
        pair.summary()
        full.summary("diffa")
        print("Log", LOG)
