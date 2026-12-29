"""Original DIFFA host: complete natural delivery on the unused halves of Table 1.

Run python -m v2.reasoning_delivery start from the DIFFA environment. The
archive contains only the additional responses for the existing offline graders.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from zipfile import ZipFile

from run_queues.flipped_budget import WAV_HASHES
from . import complete_reasoning as paper
from .benchmarks.written import half_split
from .utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/diffa-reasoning-delivery-remaining"
BUNDLE = ROOT.parent / "diffa-reasoning-transfer.zip"
ARCHIVE = ROOT.parent / "reasoning-delivery-remaining.tar.gz"
STYLES = ("neutral", "angry", "happy", "sad", "terrified")
SIZES = {"gsm8k": 659, paper.MULTI: 125, paper.TRACK: 125, paper.TEMP: 125, "math500": 250}
TOTAL = sum(SIZES.values()) * len(STYLES)


def read(path):
    return json.loads(path.read_bytes())


def load_plans():
    plans = {}
    for task, n in SIZES.items():
        plan = read(paper.OUT / task / "plan.json")
        paper.verify(task, plan)
        fit, test = half_split(plan["bank"])
        if (fit != plan["collection_ids"] or test != plan["test_ids"] or len(fit) != n
                or plan["placement"] != "flipped" or plan["task"] != task
                or plan["settings"] != plans.get("gsm8k", plan)["settings"]
                or any(WAV_HASHES[s] != h for s, h in plan["audio"].items())):
            raise ValueError(f"Original delivery configuration changed for {task}")
        plans[task] = plan
    return plans


def clips():
    paths = {}
    with ZipFile(BUNDLE) as archive:
        for style in STYLES:
            path = OUT / "clips" / (style + ".wav")
            data = archive.read(path.name)
            if hashlib.sha256(data).hexdigest() != WAV_HASHES[style]:
                raise ValueError(f"Wrong Jenny recording for {style}")
            if not path.exists():
                atomic_bytes(path, data)
            if digest(path) != WAV_HASHES[style]:
                raise ValueError(f"Recording changed: {path}")
            paths[style] = path
    return paths


def prepare():
    plans = load_plans()
    paths = clips()
    for task, plan in plans.items():
        freeze(OUT / task / "plan.json", plan)
        for style in STYLES:
            freeze(OUT / task / style / "protocol.json", dict(
                plan=paper.PLANS[task], split="collection_ids", style=style,
                recording=WAV_HASHES[style], seed=42, steering=False))
    print(f"Verified {len(plans)} original plans and {len(paths)} recordings. "
          f"{TOTAL} answers including resume.")
    return plans, paths


def complete(task, plan, style, clip, model=None):
    """Never expose the reference answer or use the steering test IDs."""
    folder = OUT / task / style
    receipt = digest(folder / "protocol.json")
    ids = plan["collection_ids"]
    rows = []
    for i, q in enumerate(ids, 1):
        record = dict(question_id=q, order="", style=style,
                      prompt=plan["instruction"] + "\n\n" + plan["bank"][q]["question"])
        path = folder / "answers" / (q + ".json")
        if not path.exists():
            if model is None:
                continue
            if model.settings != plan["settings"]:
                raise ValueError("DIFFA checkpoint or decoder settings changed")
            result = model.generate(clip, record["prompt"])
            write_json(path, dict(record=record, protocol=receipt, vector=None, **result))
            if i == 1 or i % 10 == 0 or i == len(ids):
                print(task, style, f"{i}/{len(ids)}", q)
        row = read(path)
        paper.validate_answers([row], [record], style, receipt, None)
        rows.append(row)
    if len(rows) == len(ids):
        paper.write_rows(folder / "rows.jsonl", rows)
        return True
    return False


def export():
    tmp = ARCHIVE.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as archive:
        for task in SIZES:
            base = OUT / task
            archive.add(base / "plan.json", arcname=f"{task}/plan.json")
            for style in STYLES:
                for name in ("protocol.json", "rows.jsonl"):
                    file = base / style / name
                    archive.add(file, arcname=str(file.relative_to(OUT)))
    tmp.replace(ARCHIVE)
    print("Complete. Download", ARCHIVE)


def run():
    with lock(OUT / "worker.lock"):
        plans, paths = prepare()
        pending = [(t, s) for t in SIZES for s in STYLES
                   if not complete(t, plans[t], s, paths[s])]
        if pending:
            import torch
            from .diffa import Diffa
            print("Waiting for the original DIFFA GPU lock.")
            with gpu(), torch.inference_mode():
                print("Loading DIFFA-2.")
                model = Diffa(512, "answer")
                if model.settings != plans["gsm8k"]["settings"]:
                    raise ValueError("DIFFA checkpoint or decoder settings changed")
                for t, s in pending:
                    if digest(paths[s]) != WAV_HASHES[s]:
                        raise ValueError(f"Recording changed: {s}")
                    if not complete(t, plans[t], s, paths[s], model):
                        raise RuntimeError(f"Incomplete {t} {s}")
        export()


def start():
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "run.log"
    with (OUT / "launch.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already queued.", log)
            return
        prepare()
        with log.open("a") as stream:
            child = subprocess.Popen(
                [sys.executable, "-u", "-m", "v2.reasoning_delivery", "run"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                pass_fds=(lease.fileno(),), start_new_session=True)
        print(f"Queued DIFFA delivery PID {child.pid}. Log {log}")


def summary():
    total = 0
    for t, n in SIZES.items():
        counts = {s: sum(1 for _ in (OUT / t / s / "answers").glob("*.json")) for s in STYLES}
        total += sum(counts.values())
        print(t, " ".join(f"{s} {v}/{n}" for s, v in counts.items()))
    print(f"{total}/{TOTAL} generated ({total/TOTAL:.1%}). Log", OUT / "run.log")
    if total == TOTAL and ARCHIVE.exists():
        print("Download", ARCHIVE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "start", "summary", "run"))
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    {"check": prepare, "start": start, "summary": summary, "run": run}[parser.parse_args().action]()
