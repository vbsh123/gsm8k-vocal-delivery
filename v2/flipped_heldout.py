"""Complete the three missing natural deliveries on the original 1,024-token held-out split."""

import argparse
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .flipped_budget import RUNS as BUDGET_RUNS, carrier
from .utils import ROOT, digest, lock
from .workflow import main as stage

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary"))
    action = parser.parse_args().action
    os.chdir(ROOT)
    RUNS.mkdir(parents=True, exist_ok=True)
    log = RUNS / "queue.log"
    if action == "summary":
        for task, size in SIZES.items():
            natural = RUNS / task / "natural"
            count = sum(1 for _ in (natural / "answers").glob("*.json"))
            print(f"{task}: {count}/{size * len(STYLES)} added answers, scores saved: {(natural / 'scores.jsonl').is_file()}")
        return
    if action == "start":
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
