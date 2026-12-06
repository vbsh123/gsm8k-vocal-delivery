"""Original DIFFA sequence: angry IFEval prefix, missing 1k natural evaluation, standard 2k steering."""
import argparse
import multiprocessing
import os
from contextlib import nullcontext

import diffa_ifeval_first_1024 as prefix
from run_queues import flipped_heldout as heldout
from run_queues import if_overnight as standard
from run_queues.diffa_global_priority import global_priority
from v2.utils import ROOT, digest, lock, read_rows

OUT = ROOT / "outputs/diffa-ifeval-prefix-then-1k"


def finish_prefix():
    # This process exits before 1k generation starts, releasing its CUDA context.
    # The supervisor owns both the prefix worker lock and the steering priority gate.
    prefix.run(priority=nullcontext)
    prefix.summary()


def scored(task, ids):
    run = heldout.RUNS / task
    path = run / "natural/scores.jsonl"
    if not path.is_file():
        return False
    rows = read_rows(path)
    expected = {(q, s) for q in ids for s in heldout.STYLES}
    sha = digest(run / "plan.json")
    return (len(rows) == len(expected) and
            {(r["record"]["question_id"], r["record"]["style"]) for r in rows} == expected and
            all(r["plan_sha256"] == sha and r["metrics"] for r in rows))


def run():
    prefix.controls()
    ref = standard.read(heldout.REFERENCE)
    missing = [t for t in heldout.SIZES if not scored(t, ref[t]["ids"])]
    if missing:
        # An older detached 1k queue may still be running or have an automatic handoff.
        with lock(heldout.RUNS / "dispatch.lock", wait=True):
            heldout.pause()
            with lock(heldout.RUNS / "queue.lock", wait=True):
                pass
    print("1/3: joining or completing angry IFEval prefix steering.", flush=True)
    # Join an already-started prefix BEFORE taking the gate it needs to finish.
    with lock(prefix.OUT / "worker.lock", wait=True), global_priority():
        child = multiprocessing.get_context("spawn").Process(target=finish_prefix)
        child.start()
        child.join()
        if child.exitcode != 0:
            raise RuntimeError(f"Prefix worker exited with status {child.exitcode}.")
        print("2/3: completing held-out 1k natural answers and official scores.", flush=True)
        if missing:
            with lock(heldout.RUNS / "dispatch.lock", wait=True):
                (heldout.RUNS / "paused").unlink(missing_ok=True)
                heldout.start(heldout.RUNS / "queue.log")
            with lock(heldout.RUNS / "queue.lock", wait=True):
                pass
        for task in heldout.SIZES:
            if not scored(task, ref[task]["ids"]):
                raise RuntimeError(f"Incomplete {task} 1k scores. See {heldout.RUNS / 'queue.log'}")
            print(f"{task}: {len(ref[task]['ids']) * len(heldout.STYLES)} held-out scores verified.", flush=True)
        print("3/3: resuming standard DIFFA 2k steering.", flush=True)
        standard.start("diffa")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "start":
        from diffa_multiarith_angry_gap import start
        start(OUT, __file__, "IFEval prefix → missing 1k eval → standard 2k steering")
    else:
        with lock(OUT / "worker.lock"):
            run()
