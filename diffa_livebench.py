"""Priority DIFFA 1k flipped natural evaluation on LiveBench IF (November 2024)."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import diffa_flipped_1k_queue as sweep
from run_queues import flipped_budget
from v2 import recordings
from v2.benchmarks import livebench
from v2.evaluation import load_answers
from v2.natural_summary import report
from v2.utils import ROOT, digest, freeze, lock
from v2.workflow import main as stage

OUT = ROOT / "outputs/v2/diffa-flipped-livebench-1024"
RUN = OUT / livebench.NOVEMBER
CONTROLS = sweep.OUT / "ifbench-controls"
STYLES = tuple(flipped_budget.WAV_HASHES)
TOTAL = 200 * len(STYLES)


def prepare():
    stage("livebench", ["prepare", "--run", str(RUN), "--placement", "flipped",
                        "--model", "diffa", "--budget", "1024", "--styles", *STYLES])
    plan = sweep.read(RUN / "plan.json")
    baseline = [dict(question_id=q, response="Yes.") for q in plan["bank"]]
    passed = sum(m["strict_prompt"] for m in livebench.score(RUN / "release", plan["bank"], baseline))
    if len(plan["records"]) != TOTAL or passed != 3:
        raise ValueError("Unexpected November cohort or fixed-reply result")
    # Use the exact same carrier and decoder as the completed 1k IFBench sweep.
    source = sweep.OUT / "ifbench"
    settings = sweep.read(source / "model.json")
    if settings["model"] != "diffa" or settings["budget"] != 1024:
        raise ValueError("Expected original DIFFA 1k settings")
    freeze(RUN / "model.json", settings)
    with TemporaryDirectory() as directory:
        manifest = Path(directory) / "manifest.jsonl"
        rows = []
        for key, req in plan["requests"].items():
            style = req["style"]
            path = manifest.parent / f"{style}.wav"
            path.write_bytes(flipped_budget.carrier(style, [
                run / "audio" / f"{key}.wav" for run in (RUN, source, flipped_budget.RUNS / "ifeval")
            ]))
            rows.append(json.dumps(dict(provider="azure", request=req["ssml"], audio_path=path.name)))
        manifest.write_text("\n".join(rows) + "\n")
        recordings.audio(RUN, plan, manifest)
    for key, req in plan["requests"].items():
        if digest(recordings.clip_path(RUN, key)) != flipped_budget.WAV_HASHES[req["style"]]:
            raise ValueError("Carrier differs from 1k reference")
    files = sorted((RUN / "natural/answers").glob("*.json"))
    for saved in load_answers(files, plan["records"], digest(RUN / "plan.json")):
        if (saved["audio_sha256"] != flipped_budget.WAV_HASHES[saved["record"]["style"]]
                or not isinstance(saved["response"], str)):
            raise ValueError("Incompatible LiveBench answer")
    print(f"Verified November 2024, strict fixed reply {passed}/200, {len(files)}/{TOTAL} answers saved.", flush=True)
    return TOTAL - len(files)


@contextmanager
def priority():
    """Pause only the recognised, resumable DIFFA jobs. Keep their existing priority flag."""
    from diffa_ifeval_active_2k import stop_session
    stop_session(CONTROLS, ["-u", str(ROOT / "diffa_ifbench_controls.py"), "run"])
    with lock(CONTROLS / "start.lock"), lock(CONTROLS / "worker.lock"):
        stop_session(sweep.OUT, ["-u", str(ROOT / "diffa_flipped_1k_queue.py"), "run"])
        with lock(sweep.OUT / "start.lock"), lock(sweep.OUT / "worker.lock"):
            stop_session(sweep.overnight.queue_folder("diffa", "active", 2),
                         ["-u", "-m", "run_queues.if_overnight", "diffa", "run",
                          "--active-block", "--strength", "2"],
                         optional_suffix=("--finish-1k-first",))
            with lock(sweep.GATE, wait=True):
                yield


def worker():
    with lock(OUT / "worker.lock"):
        if prepare():
            with priority():
                print("LiveBench has priority. Saved work is resumable.", flush=True)
                stage("livebench", ["generate", "--run", str(RUN)])
        stage("livebench", ["score", "--run", str(RUN)])
        report(RUN, TOTAL)
        print("LiveBench complete. Previous queues remain paused.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "start", "run", "summary"))
    args = parser.parse_args()
    os.chdir(ROOT)
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if args.action == "summary":
        report(RUN, TOTAL)
    elif args.action == "run":
        worker()
    else:
        with lock(OUT / "prepare.lock"):
            pending = prepare()
            if args.action == "check":
                return
            if not pending:
                stage("livebench", ["score", "--run", str(RUN)])
                report(RUN, TOTAL)
                print("Already complete. No workers stopped.")
                return
            from diffa_multiarith_angry_gap import start
            start(OUT, __file__, "LiveBench November · DIFFA flipped 1k")


if __name__ == "__main__":
    main()
