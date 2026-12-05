"""Match the pre-L0 semantic mean of the flipped IFEval terrified carrier at ×1."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import os
from statistics import mean
import subprocess
import sys

import diffa_terrified_pilot as pilot
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/diffa-terrified-carrier-centroid-x1"
ARM = "centroid-x1"


def shift_mean(semantic, target):
    """Translate every position equally, keeping the starting length and token differences."""
    if semantic.ndim != 3 or semantic.size(0) != 1 or semantic.size(1) == 0:
        raise ValueError("Expected the semantic positions of one recording")
    if target.shape != (1, 1, semantic.size(-1)):
        raise ValueError("Target and current semantic widths differ")
    x = semantic.float()
    return (x + (target - x.mean(dim=1, keepdim=True))).to(semantic.dtype)


def controls(task):
    from v2.flipped_budget import CARRIER, WAV_HASHES

    base = pilot.OUT / task
    spec = pilot.read(base / "plan.json")
    cases = spec["cases"]
    if (spec["task"], spec["budget"], spec["carrier"], spec["hashes"], spec["styles"]) != (
        task, 2048, CARRIER, WAV_HASHES, list(pilot.STARTING)
    ) or len(cases) != 20 or len({c["question_id"] for c in cases}) != 20:
        raise ValueError(f"Unexpected flipped pilot cohort for {task}")
    gold = {}
    prompts = {(c["question_id"], c["order"]): c["prompt"] for c in cases}
    for row in pilot.read(base / "scores.json"):
        if row["arm"] != "native":
            continue
        key = row["question_id"], row["order"], row["style"]
        if key in gold or row["prompt"] != prompts[key[:2]]:
            raise ValueError(f"Duplicate or mismatched natural control: {key}")
        gold[key] = row["metrics"]
    if set(gold) != {(*k, s) for k in prompts for s in (*pilot.STARTING, pilot.TARGET)}:
        raise ValueError(f"Incomplete natural controls for {task}")
    return spec, gold


def fit_target(model, count):
    import torch
    from diffa_ifeval_semantic_replay import inputs
    from diffa_angry_style_probe import save_tensor

    from v2.flipped_budget import WAV_HASHES

    path = OUT / "target.pt"
    target_wav = pilot.OUT / "carriers" / "terrified.wav"
    if digest(target_wav) != WAV_HASHES["terrified"]:
        raise ValueError("Unexpected terrified carrier")
    held_out = {r["question_id"] for r in pilot.read(pilot.OUT / "ifeval/plan.json")["cases"]}
    plan = pilot.read(pilot.NATURAL / "ifeval/plan.json")
    record = next(r for r in plan["records"] if r["style"] == "terrified" and r["question_id"] not in held_out)
    if (plan["placement"], plan["budget"], plan["benchmark"], plan["model"]) != ("flipped", 2048, "ifeval", "diffa"):
        raise ValueError("Expected the completed flipped IFEval run")
    freeze(OUT / "target.json", dict(
        source_id=record["question_id"], prompt=record["prompt"], carrier_sha256=digest(target_wav),
        model=model.settings, prefix_positions=count, space="pre-L0 semantic", strength=1,
        reduction="mean over semantic positions of one unique carrier",
    ))
    if not path.exists():
        speech = inputs(model, target_wav, record["prompt"])["speech_embeds"]
        if speech.ndim != 3 or speech.size(0) != 1 or not 0 < count < speech.size(1):
            raise ValueError("Invalid acoustic/semantic boundary")
        target = speech[:, count:].float().mean(dim=1, keepdim=True).cpu()
        if not torch.isfinite(target).all():
            raise ValueError("Nonfinite target")
        save_tensor(path, target)
    return torch.load(path, map_location="cpu", weights_only=True)


def scorer_cache(task):
    cache = pilot.NATURAL / task / "release"
    return cache if cache.is_dir() else pilot.OUT / task / "release"


def evaluate(task):
    import torch
    from diffa_learned_semantic import intervention
    from v2.diffa import Diffa
    from v2.experiment import row_id

    base = pilot.OUT / task
    out = OUT / task
    spec, _ = controls(task)
    records = [dict(c, style=s) for c in spec["cases"] for s in pilot.STARTING]
    freeze(out / "inputs.json", dict(
        cohort=digest(base / "plan.json"), controls=digest(base / "scores.json"),
        model=digest(base / "model.json"), arm=ARM,
    ))
    for style, checksum in spec["hashes"].items():
        if digest(pilot.OUT / "carriers" / f"{style}.wav") != checksum:
            raise ValueError(f"Changed carrier for {style}")
    files = [out / "answers" / (row_id(r) + ".json") for r in records]
    pending = [(r, p) for r, p in zip(records, files, strict=True) if not p.is_file()]
    if pending:
        print(f"{task}: {len(pending)}/80 pending. Waiting for the shared GPU.", flush=True)
        with gpu(), torch.inference_mode():
            model = Diffa(spec["budget"])
            if model.settings != pilot.read(base / "model.json"):
                raise ValueError(f"Model or decoder differs from {task} controls")
            count = model.model.config.prompt_size
            target = fit_target(model, count).to(next(model.layers[0].parameters()).device)
            freeze(out / "target.json", dict(sha256=digest(OUT / "target.pt")))
            for i, (r, p) in enumerate(pending, 81 - len(pending)):
                with intervention(lambda x: shift_mean(x, target), count):
                    answer = model.generate(pilot.OUT / "carriers" / (r["style"] + ".wav"), r["prompt"])
                write_json(p, dict(record=r, arm=ARM, **answer))
                print(f"{task} {i}/80 {r['question_id']} {r['style']}", flush=True)
    answers = [pilot.read(p) for p in files]
    if any(a["record"] != r or a["arm"] != ARM for a, r in zip(answers, records, strict=True)):
        raise ValueError(f"Saved answers differ from the frozen cohort for {task}")
    scores = pilot.score_rows(task, scorer_cache(task), spec["bank"], answers)
    write_json(out / "scores.json", scores)


def score_partial(task, bank, files):
    # A live summary must not publish a final score file or modify the worker's scorer cache.
    answers = [pilot.read(p) for p in files]
    with TemporaryDirectory() as temp:
        snapshot = Path(temp) / "release"
        cache = scorer_cache(task)
        if cache.is_dir():
            shutil.copytree(cache, snapshot)
        return pilot.score_rows(task, snapshot, bank, answers)


def summary():
    groups = defaultdict(list)
    print("PBIF: fraction of constraints met. IFEval/IFBench: strict prompt pass. MathIF: math correct.")
    for task in pilot.TASKS:
        out = OUT / task
        scores = out / "scores.json"
        final = scores.is_file()
        files = [] if final else sorted((out / "answers").glob("*.json"))
        if not final and not files:
            print(f"{task}: 0/80 answers saved.")
            continue
        spec, gold = controls(task)
        if final:
            rows = pilot.read(scores)
        else:
            # The official benchmark scorers import conflicting module names.
            with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
                rows = pool.submit(score_partial, task, spec["bank"], files).result()
        prompts = {(c["question_id"], c["order"]): c["prompt"] for c in spec["cases"]}
        metric = pilot.ENDPOINT[task]
        by_style = defaultdict(list)
        seen = set()
        for r in rows:
            q = r["question_id"], r["order"]
            s = r["style"]
            if ((q, s) in seen or s not in pilot.STARTING or r["arm"] != ARM
                    or q not in prompts or prompts[q] != r["prompt"]):
                raise ValueError(f"Unexpected score in centroid summary: {task}/{q}/{s}")
            seen.add((q, s))
            by_style[s].append((gold[q + (s,)][metric], r["metrics"][metric], gold[q + (pilot.TARGET,)][metric]))
        expected = len(prompts) * len(pilot.STARTING)
        if final and len(seen) != expected:
            raise ValueError(f"Incomplete final scores for {task}")
        status = "final" if final else "live snapshot"
        print(f"{task}: {len(rows)}/{expected} answers scored ({status}).")
        for s, values in by_style.items():
            for key in (f"{task} / {s}", f"{task} / all", f"all scored tasks / {s}", "TOTAL"):
                groups[key].extend(values)
    labels = [f"{t} / {s}" for t in pilot.TASKS for s in (*pilot.STARTING, "all")]
    labels += [f"all scored tasks / {s}" for s in pilot.STARTING] + ["TOTAL"]
    if groups:
        print("Totals pool the matched style-cases scored so far.")
    for label in labels:
        if label not in groups:
            continue
        values = groups[label]
        base, edited, target = (100 * mean(v) for v in zip(*values))
        up = sum(b > a for a, b, _ in values)
        down = sum(b < a for a, b, _ in values)
        print(f"{label} N={len(values)}: native {base:.1f}% → centroid {edited:.1f}% "
              f"({edited-base:+.2f} pp); natural terrified {target:.1f}%; {up} improved / {down} worsened.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "evaluate", "summary"))
    parser.add_argument("task", nargs="?", choices=pilot.TASKS)
    args = parser.parse_args()
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if args.action == "summary":
        summary()
    elif args.action == "evaluate":
        if not args.task:
            parser.error("evaluate requires a task")
        evaluate(args.task)
    elif args.action == "start":
        # The child inherits this descriptor so duplicate launch attempts are detectable.
        import fcntl
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "start.lock").open("a") as owner:
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Centroid pilot already queued.")
                return
            with (OUT / "run.log").open("a") as log:
                child = subprocess.Popen([sys.executable, "-u", __file__, "run"], cwd=ROOT,
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True, pass_fds=(owner.fileno(),))
            print(f"Centroid pilot queued as PID {child.pid}. Log: {OUT / 'run.log'}")
    else:
        with lock(OUT / "worker.lock"):
            for task in pilot.TASKS:
                controls(task)
            for task in pilot.TASKS:
                subprocess.run([sys.executable, "-u", __file__, "evaluate", task], check=True)
            summary()


if __name__ == "__main__":
    main()
