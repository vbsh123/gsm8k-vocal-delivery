"""Finish Qwen, then run or resume both Kimi +2 answer-layer screens on Phi."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import kimi_ifeval_1k_layers_x2 as short
import kimi_ifeval_2k_layers_x2 as long
import qwen_ifeval_layer_sweep as qwen_sweep
from run_queues import qwen_after_kimi as qwen_queue
from run_queues.kimi_phi_space import HUB, reclaim_weights, space_needed, wait_for_space
from v2.utils import ROOT, digest, gpu, lock, read_rows

OUT = ROOT / "outputs/kimi-spoken-ifeval-x2-after-qwen"
KIMI_PYTHON = Path("/venv/kimi-audio/bin/python")
SCORER = ROOT / ".venv-diffa/bin/python"
SCREENS = (long, short)


def natural_scored():
    for placement in qwen_sweep.natural.PLACEMENTS:
        run = qwen_sweep.natural.OUT / placement
        path = run / "natural/scores.jsonl"
        if not path.is_file():
            return False
        plan = short.aligned.read(run / "plan.json")
        checksum = digest(run / "plan.json")
        expected = {(r["question_id"], r["style"]) for r in plan["records"]}
        rows = read_rows(path)
        if len(rows) != len(expected) or {(r["record"]["question_id"], r["record"]["style"])
               for r in rows if r["plan_sha256"] == checksum and "strict_prompt" in r["metrics"]} != expected:
            return False
    return True


def sweep_scored():
    receipt = qwen_sweep.OUT / "scored.json"
    return receipt.is_file() and short.aligned.read(receipt) == dict(
        protocol=digest(qwen_sweep.OUT / "protocol.json"), answers=5600)


def finish_qwen():
    print("Waiting for Qwen spoken and flipped natural scores.", flush=True)
    natural_lock = qwen_sweep.natural.OUT / "after-kimi.lock"
    with lock(natural_lock, wait=True):
        ready = natural_scored()
    if not ready:
        qwen_queue.launch("worker", False)
        with lock(natural_lock, wait=True):
            if not natural_scored():
                raise RuntimeError(f"Qwen natural evaluation incomplete. See {qwen_queue.LOG}")
    print("Waiting for both Qwen steering groups on all 100 questions.", flush=True)
    queue_lock = qwen_sweep.OUT / "queue.lock"
    with lock(queue_lock, wait=True), lock(qwen_sweep.OUT / "worker.lock", wait=True):
        ready = sweep_scored()
    if not ready:
        # A previously completed generation without the scoring receipt only needs scoring.
        qwen_sweep.queue()
        with lock(queue_lock, wait=True):
            if not sweep_scored():
                raise RuntimeError(f"Qwen steering incomplete. See {qwen_sweep.OUT/'run.log'}")


def pending(screen):
    ids = short.aligned.partition(short.aligned.read(short.aligned.SPLIT))["dev"]
    dirs = ([long.OUT / "screen" / short.aligned.arm_name(arm) for arm in long.ARMS] if screen is long
            else [short.OUT / "answers" / f"L{layer:02}" for layer in short.LAYERS])
    return sum(not (folder / f"{q}.json").is_file() for folder in dirs for q in ids)


def invoke(python, screen, action):
    subprocess.run([python, "-u", screen.__file__, action], cwd=ROOT, check=True)


def worker():
    if ROOT.parent != Path("/workspace"):
        raise RuntimeError("Run this queue from the Phi checkout in /workspace.")
    os.environ.update(HF_HOME=str(HUB.parent), HF_HUB_CACHE=str(HUB), HF_HUB_OFFLINE="0",
                      TRANSFORMERS_OFFLINE="0", HF_HUB_DISABLE_XET="1")
    finish_qwen()
    todo = []
    for screen in SCREENS:
        with lock(screen.OUT / "worker.lock", wait=True):
            count = pending(screen)
        print(f"{screen.OUT.name}: {count} missing answers.", flush=True)
        if count:
            invoke(KIMI_PYTHON, screen, "prepare")
            todo.append(screen)
    if todo:
        if not SCORER.is_file():
            raise FileNotFoundError(f"Missing IFEval scoring interpreter: {SCORER}")
        with gpu():
            print("Qwen scoring complete. Releasing its verified checkpoint and restoring Kimi.", flush=True)
            reclaim_weights(qwen_sweep.qwen.MODEL, None, revision=qwen_sweep.qwen.REVISION)
            wait_for_space(ROOT, space_needed(HUB.parent, installed=True))
    for screen in SCREENS:
        if screen in todo:
            invoke(KIMI_PYTHON, screen, "run")
        if pending(screen):
            raise RuntimeError(f"Incomplete Kimi answers in {screen.OUT}")
        if screen is long or screen not in todo:  # The 1k run scores itself.
            invoke(SCORER, screen, "summary")
    print("Both Kimi +2 screens complete.", flush=True)


def start():
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "run.log"
    with (OUT / "queue.lock").open("a") as lease, log.open("ab") as stream:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Already queued. Log: {log}")
            return
        proc = subprocess.Popen([sys.executable, "-u", "-m", "run_queues.kimi_x2_after_qwen", "worker"],
                                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=(lease.fileno(),))
        print(f"Queued PID {proc.pid}. Log: {log}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "worker", "summary"))
    action = parser.parse_args().action
    if action == "start":
        start()
    elif action == "worker":
        worker()
    else:
        for screen in SCREENS:
            print(screen.OUT.name, flush=True)
            invoke(SCORER if SCORER.is_file() else sys.executable, screen, "summary")
