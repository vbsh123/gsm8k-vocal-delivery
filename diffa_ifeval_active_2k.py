"""Run just the 2k flipped IFEval angry active-block fit and its held-out ×1 evaluation."""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import diffa_ifeval_first_1024 as prefix
from run_queues import flipped_heldout as heldout
from run_queues import if_overnight as standard
from run_queues.diffa_global_priority import GATE
from v2.benchmarks import ifeval
from v2.evaluation import load_answers
from v2.experiment import row_id
from v2.recordings import clip_path
from v2.scoring import paired
from v2.utils import ROOT, digest, lock, write_json

RUN = prefix.RUN
OUT = ROOT / "outputs/diffa-ifeval-2048-angry-active"
VECTOR = RUN / "vectors/angry-L31-active/direction.pt"
ARM = RUN / "steered/angry-L31-active-all-x1"


def stop_session(folder, args, *, optional_suffix=()):
    """Only signal the matching detached launcher holding this job's start.lock."""
    path = folder / "start.lock"
    deadline = time.monotonic() + 15
    while True:
        try:
            with lock(path):
                return False
        except BlockingIOError:
            pass
        for proc in Path("/proc").glob("[0-9]*"):
            pid = int(proc.name)
            try:
                argv = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
                expected = [os.fsencode(a) for a in args]
                if argv[1:] not in (expected, expected + list(map(os.fsencode, optional_suffix))) or (proc / "cwd").resolve() != ROOT:
                    continue
                if os.getsid(pid) != pid or os.getpgid(pid) != pid:
                    continue
                if not any(fd.resolve() == path for fd in (proc / "fd").iterdir()):
                    continue
                os.killpg(pid, signal.SIGTERM)
                print(f"Stopped {folder.name} session {pid}.", flush=True)
                with lock(path, wait=True):
                    return True
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Could not identify the process holding {path}.")
        time.sleep(0.1)


def report():
    paths = sorted((ARM / "answers").glob("*.json"))
    print(f"Angry IFEval 2k: {len(list((VECTOR.parent/'pairs').glob('*.pt')))}/270 fitting pairs, "
          f"{len(paths)}/271 held-out answers.", flush=True)
    if not paths:
        return
    plan, _, records, full, settings = prefix.controls()
    answers = load_answers(paths, records, settings["plan"])
    if any(x["audio_sha256"] != standard.natural.WAV_HASHES["neutral"] for x in answers):
        raise ValueError("Held-out waveform differs from the full-buffer control.")
    metrics = ifeval.score(RUN / "release", plan["bank"], [dict(x["record"], response=x["response"]) for x in answers])
    neutral = standard.reference()["tasks"]["ifeval"]["neutral"]
    keys = [row_id(x["record"]) for x in answers]
    results = {}
    for name in ("strict_prompt", "loose_prompt"):
        edited = [m[name] for m in metrics]
        baseline = [neutral[k][name] for k in keys]
        full_fit = [full[k]["metrics"][name] for k in keys]
        print(f"{name}: neutral {sum(baseline)}, full-buffer fit {sum(full_fit)}, "
              f"active-block fit {sum(edited)} of {len(keys)}.")
        results[name] = {}
        for label, control in (("neutral", baseline), ("full-buffer fit", full_fit)):
            stats = paired(list(zip(control, edited)))
            results[name][label] = stats
            print(f"  vs {label}: {stats['wins']} rescued / {stats['losses']} broken, "
                  f"{stats['gain_pp']:+.2f} pp, exact p={stats['mcnemar_exact_p']:.4g}")
    if len(paths) == 271:
        write_json(OUT / "paired-summary.json", dict(vector_sha256=digest(VECTOR), results=results))


def run():
    plan, fit, _, _, _ = prefix.controls()
    if len(fit["collection_ids"]) != 270:
        raise ValueError("Unexpected fitting cohort.")
    for style in ("neutral", "angry"):
        clips = {r["clip"] for r in plan["records"] if r["style"] == style}
        if len(clips) != 1 or digest(clip_path(RUN, clips.pop())) != standard.natural.WAV_HASHES[style]:
            raise ValueError(f"Unexpected {style} carrier.")
    # Stop the supervisor first: it may own a prefix subprocess or rearm other queues.
    stop_session(ROOT / "outputs/diffa-ifeval-prefix-then-1k",
                 ["-u", str(ROOT / "diffa_ifeval_then_missing_eval.py"), "run"])
    stop_session(prefix.OUT, ["-u", str(ROOT / "diffa_ifeval_first_1024.py"), "run"])
    with lock(heldout.RUNS / "dispatch.lock", wait=True):
        heldout.pause()
        with lock(heldout.RUNS / "queue.lock", wait=True):
            pass
    with lock(GATE, wait=True):
        stop_session(standard.RUNS["diffa"], ["-u", "-m", "run_queues.if_overnight", "diffa", "run"])
        # Its stage child may still be releasing the shared run lock.
        with lock(RUN / ".lock", wait=True):
            pass
        # Run the stages directly while holding the standard queue gate.
        cmd = [sys.executable, "-u", "-m", "v2.benchmarks.ifeval"]
        print("Collecting L31 from the active 32-position block at 2,048 tokens.", flush=True)
        subprocess.run([*cmd, "collect", "--run", str(RUN), "--split", str(RUN / "split.json"),
                        "--emotion", "angry", "--layer", "31", "--group", "active"], check=True)
        print("Applying the active-fit vector at ×1 to the full answer buffer.", flush=True)
        subprocess.run([*cmd, "steer", "--run", str(RUN), "--vector", str(VECTOR), "--strength", "1"], check=True)
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "start":
        from diffa_multiarith_angry_gap import start
        start(OUT, __file__, "Angry IFEval active-block experiment")
    elif action == "summary":
        report()
    else:
        with lock(OUT / "worker.lock"):
            run()
