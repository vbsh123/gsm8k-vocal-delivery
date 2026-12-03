"""Within-MultiArith L0 semantic fixed/adaptive steering on natural angry-only wins."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
from hashlib import sha256
from zipfile import ZipFile

import torch

from diffa_ifeval_angry_gap import STYLES, calibrate, generate_arms
from v2.benchmarks import multiarith
from v2.diffa import Diffa
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, write_json

DATA = ROOT / "data/multiarith_spoken_steering"
OUT = ROOT / "outputs/diffa-multiarith-angry-gap"
PRIMARY = "flexible-numeric"


def prepare():
    vector = DATA / "direction.pt"
    fit = torch.load(vector, map_location="cpu", weights_only=True)
    bundle = DATA / "angry-gap-pilot.zip"
    with ZipFile(bundle) as z:
        plan = json.loads(z.read("plan.json"))
        train = set(fit["collection_ids"])
        heldout = set(plan["test_ids"])
        cal = plan["calibration"]
        cases = plan["tests"]
        vec = fit["direction"]
        if (digest(vector) != plan["direction_sha256"] or fit["benchmark"] != "multiarith"
                or (fit["model"], fit["layer"], fit["group"], fit["emotion"]) != ("diffa", 0, "semantic", "angry")
                or vec.shape != (4096,) or not vec.isfinite().all() or vec.norm() == 0
                or plan["budget"] != multiarith.BUDGET or plan["prompt"] != multiarith.INSTRUCTION
                or len(train) != 290 or len(heldout) != 290 or train & heldout
                or len(cal) != 32 or len({r["id"] for r in cal}) != 32
                or any(r["id"] not in train or r["style"] != "angry" for r in cal)
                or len(cases) != 30 or len({r["id"] for r in cases}) != 30):
            raise ValueError("Mismatched MultiArith fit, split, or generation recipe.")
        for style in STYLES:
            group = [r for r in cases if r["style"] == style]
            if len(group) != 10 or any(r["id"] not in heldout or r["natural_scores"][PRIMARY]
                                       or not r["natural_angry_scores"][PRIMARY] for r in group):
                raise ValueError(f"Invalid angry-win cohort for {style}.")
        freeze(OUT / "settings.json", dict(protocol="multiarith-L0-semantic-angry-gap-v1",
               direction=digest(vector), bundle=digest(bundle)))
        for r in cal + cases:
            if r["file"] != f"{r['id']}-{r['style']}.wav":
                raise ValueError("Unexpected audio filename.")
            path = OUT / "audio" / r["file"]
            if not path.exists():
                atomic_bytes(path, z.read(r["file"]))
            if digest(path) != r["sha256"]:
                raise ValueError(f"Recording differs: {path}")
    return plan, fit


def generate(plan, fit):
    pending = [r for r in plan["tests"] if not answer_path(r).exists()]
    if not pending:
        return
    print("Waiting for the shared DIFFA GPU lock.", flush=True)
    with gpu(), torch.inference_mode():
        model = Diffa(plan["budget"], group="semantic")
        if model.checkpoint != fit["checkpoint"]:
            raise ValueError("DIFFA revisions differ from the pilot.")
        vec = fit["direction"].float()
        unit = vec / vec.norm()
        target = calibrate(model, plan, unit, OUT)
        for row in pending:
            arms = generate_arms(model, OUT / "audio" / row["file"], plan["prompt"], vec, unit, target)
            write_json(answer_path(row), arms)
            print(f"{row['id']} {row['style']} complete", flush=True)


def answer_path(row):
    return OUT / "answers" / f"{row['id']}-{row['style']}.json"


def summary(plan):
    cases = []
    batch = []
    bank = {}
    for r in plan["tests"]:
        path = answer_path(r)
        if path.exists():
            responses = json.loads(path.read_text())
            bank[r["id"]] = r["example"]
            for arm in ("unsteered", "fixed", "adaptive"):
                batch.append(dict(question_id=r["id"], arm=arm, response=responses[arm]))
            cases.append(r)
    print(f"{len(cases)}/30 cases complete.", flush=True)
    if not cases:
        return
    scored = multiarith.score(OUT / "harness", bank, batch)
    by_id = {}
    for item, metrics in zip(batch, scored, strict=True):
        by_id.setdefault(item["question_id"], {})[item["arm"]] = metrics
    write_json(OUT / "scores.json", by_id)
    for st in STYLES:
        group = [r for r in cases if r["style"] == st]
        if not group:
            continue
        failures = [r["id"] for r in group if not by_id[r["id"]]["unsteered"][PRIMARY]]
        exact = sum(sha256(json.loads(answer_path(r).read_text())["unsteered"].encode()).hexdigest()
                    == r["natural_answer_sha256"] for r in group)
        fixed = {q for q in failures if by_id[q]["fixed"][PRIMARY]}
        adapted = {q for q in failures if by_id[q]["adaptive"][PRIMARY]}
        print(f"{st}: reproduced {len(failures)}/{len(group)} numeric failures ({exact} exact texts). "
              f"Rescued: fixed {len(fixed)}, adaptive {len(adapted)}, both {len(fixed & adapted)}, "
              f"adaptive only {len(adapted - fixed)}, fixed only {len(fixed - adapted)}.")
        strict = [sum(by_id[r["id"]][arm]["strict-match"] for r in group)
                  for arm in ("unsteered", "fixed", "adaptive")]
        print(f"  Strict-match passes (unsteered / fixed / adaptive): {strict[0]} / {strict[1]} / {strict[2]}")


def start(folder=OUT, script=__file__, label="MultiArith pilot"):
    folder.mkdir(parents=True, exist_ok=True)
    log_path = folder / "run.log"
    with (folder / "start.lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"{label} already queued. Log: {log_path}")
            return
        with log_path.open("a") as log:
            child = subprocess.Popen([sys.executable, "-u", script, "run"], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(owner.fileno(),))
    print(f"{label} queued, PID {child.pid}. Log: {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "start", "run", "summary"])
    action = parser.parse_args().action
    if not os.environ.get("HF_HOME") and (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ["HF_HOME"] = str(ROOT.parent / ".hf_home")
    if action == "start":
        start()
    elif action == "summary":
        with ZipFile(DATA / "angry-gap-pilot.zip") as z:
            summary(json.loads(z.read("plan.json")))
    else:
        with lock(OUT / ".lock"):
            plan, fit = prepare()
            print("Verified 32 calibration recordings and 30 held-out starting recordings.", flush=True)
            if action == "run":
                generate(plan, fit)
                summary(plan)
