"""Standard DIFFA steering on original and audio-first flipped Kimi evaluation on Phi."""

import argparse
import fcntl
import gzip
import json
import os
import shutil
import subprocess
import sys
import traceback
from collections import defaultdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from run_queues import flipped_budget as natural
from v2.evaluation import load_answers
from v2.experiment import row_id
from v2.utils import ROOT, atomic_bytes, digest, freeze, lock, write_json
from v2.workflow import main as stage

TASKS = ("ifeval", "pbif", "mathif", "ifbench")
STYLES = tuple(natural.WAV_HASHES)
EMOTIONS = ("angry", "terrified", "happy", "sad")
OUTPUTS = ROOT / "outputs/v2"
RUNS = {
    "diffa": OUTPUTS / "diffa-flipped-standard-steering-2048",
    "kimi": OUTPUTS / "kimi-audio-first-flipped-2048",
}
SPOKEN = OUTPUTS / "kimi-spoken-2048"
SCORER = ROOT / ".venv-diffa/bin/python"
REFERENCE = ROOT / "data/diffa-flipped-2048-reference.json.gz"


def read(path):
    return json.loads(path.read_text())


def reference():
    with gzip.open(REFERENCE, "rt") as f:
        return json.load(f)


def prepare(model, task, *, destination=None, budget=2048):
    with gzip.open(ROOT / "data/kimi-spoken-if-source.json.gz", "rt") as f:
        bank = json.load(f)[task]["bank"]
    ref = reference()
    if task == "ifeval":
        bank.update(ref["ifeval_extra"])
    run = destination if destination is not None else RUNS[model] / task
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_json(tmp / "bank.json", bank)
        stage(
            task,
            [
                "prepare",
                "--run",
                str(run),
                "--bank",
                str(tmp / "bank.json"),
                "--model",
                model,
                "--placement",
                "flipped",
                "--budget",
                str(budget),
                "--styles",
                *STYLES,
                *(["--kimi-audio-first"] if model == "kimi" else []),
            ],
        )
        plan = read(run / "plan.json")
        ordered = sorted(plan["records"], key=row_id)
        meta = ref["tasks"][task]
        if (
            sha256(json.dumps(ordered, sort_keys=True).encode()).hexdigest()
            != meta["records_sha256"]
        ):
            raise ValueError(
                f"{task}: prompts, orders or styles differ from the scored 2k cohort"
            )
        manifest = []
        for key, req in plan["requests"].items():
            s = req["style"]
            local = [natural.RUNS / t / "audio" / (key + ".wav") for t in TASKS]
            local.append(
                ROOT
                / "outputs/diffa-terrified-spoken-to-flipped/carriers"
                / (s + ".wav")
            )
            name = s + ".wav"
            (tmp / name).write_bytes(natural.carrier(s, local))
            manifest.append(
                dict(provider="azure", request=req["ssml"], audio_path=name)
            )
        path = tmp / "manifest.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in manifest))
        stage(task, ["audio", "--run", str(run), "--manifest", str(path)])
    for old in (
        RUNS[model] / task / "release",
        natural.RUNS / task / "release",
        SPOKEN / task / "release",
        ROOT / "outputs/diffa-terrified-spoken-to-flipped" / task / "release",
    ):
        if old.is_dir() and not (run / "release").exists():
            shutil.copytree(old, run / "release", dirs_exist_ok=True)
    if model == "diffa":
        # Freeze the decoder against the completed baseline before collecting activations.
        settings = read(natural.RUNS / "ifeval/model.json")
        if settings["budget"] != 2048:
            raise ValueError("Unexpected natural DIFFA decoder budget")
        freeze(run / "model.json", dict(settings, budget=budget))
        stage(task, ["split", "--run", str(run)])


def score_direction(task, emotion, group="answer", *, strength=1.0, snapshot=None):
    from v2.scoring import paired, paired_mean

    run = RUNS["diffa"] / task
    plan = read(run / "plan.json")
    test_ids = set(read(run / "split.json")["test_ids"])
    records = [
        r
        for r in plan["records"]
        if r["style"] == "neutral" and r["question_id"] in test_ids
    ]
    arm = run / "steered" / f"{emotion}-L31-{group}-all-x{strength:g}"
    meta = reference()["tasks"][task]
    files = snapshot if snapshot is not None else [arm / "answers" / (row_id(r) + ".json") for r in records]
    answers = load_answers(files, records, digest(run / "plan.json"))
    module = import_module("v2.benchmarks." + task)
    scores = module.score(
        run / "release",
        plan["bank"],
        [dict(a["record"], response=a["response"]) for a in answers],
    )
    groups = defaultdict(list)
    for answer, metrics in zip(answers, scores, strict=True):
        r = answer["record"]
        if answer["audio_sha256"] != natural.WAV_HASHES["neutral"]:
            raise ValueError("Unexpected steered waveform")
        groups[r["order"]].append((meta["neutral"][row_id(r)], metrics))
    result = []
    for order, pairs in groups.items():
        for metric, example in pairs[0][0].items():
            vals = [(b[metric], e[metric]) for b, e in pairs]
            if isinstance(example, list):
                if any(len(b) != len(e) for b, e in vals):
                    raise ValueError("Mismatched constraint counts")
                total = sum(len(b) for b, _ in vals)
                native = sum(sum(b) for b, _ in vals) / total
                edited = sum(sum(e) for _, e in vals) / total
                result.append(
                    dict(
                        order=order,
                        metric=metric,
                        pairs=len(vals),
                        constraints=total,
                        native=native,
                        steered=edited,
                        gain_pp=100 * (edited - native),
                    )
                )
                metric += "_mean_per_prompt"
                vals = [(mean(b), mean(e)) for b, e in vals]
            stats = (
                paired(vals)
                if isinstance(example, bool)
                else paired_mean([e - b for b, e in vals])
            )
            result.append(
                dict(
                    order=order,
                    metric=metric,
                    pairs=len(vals),
                    native=mean(b for b, e in vals),
                    steered=mean(e for b, e in vals),
                    gain_pp=stats["gain_pp"],
                    vs_neutral=stats,
                )
            )
    if snapshot is not None:
        return result
    atomic_bytes(
        arm / "scores.jsonl",
        "".join(
            json.dumps(dict(a, metrics=m)) + "\n"
            for a, m in zip(answers, scores, strict=True)
        ).encode(),
    )
    write_json(
        arm / "paired-summary.json",
        dict(source_plan=meta["source_plan_sha256"], results=result),
    )


def benchmark(python, task, action, run, *args):
    if run.parent == RUNS["diffa"] and action in ("collect", "steer"):
        from run_queues.diffa_global_priority import GATE

        with lock(GATE, wait=True):
            pass
        priority = ROOT / "outputs/diffa-pbif-retimed-centroid/start.lock"
        if priority.exists():
            with lock(priority, wait=True):
                pass
    subprocess.run(
        [
            str(python),
            "-u",
            "-m",
            "v2.benchmarks." + task,
            action,
            "--run",
            str(run),
            *args,
        ],
        check=True,
    )


def summary(model, group="answer", strength=1.0):
    for task in TASKS:
        run = RUNS[model] / task
        if model == "kimi":
            total = natural.BANKS[task][1] * (10 if task == "pbif" else 5)
            if any((run / "natural/answers").glob("*.json")):
                subprocess.run(
                    [str(SCORER), "-m", "v2.natural_summary", str(run), str(total)],
                    check=True,
                )
            else:
                print(f"{task}: 0/{total} responses")
            continue
        print(task, flush=True)
        if not (run / "split.json").is_file():
            print("  queued")
            continue
        split = read(run / "split.json")
        for e in EMOTIONS:
            vector = run / "vectors" / f"{e}-L31-{group}"
            arm = run / "steered" / f"{vector.name}-all-x{strength:g}"
            files = sorted((arm / "answers").glob("*.json"))
            count = len(files)
            print(
                f"  {e}: fit {len(list((vector / 'pairs').glob('*.pt')))}/{len(split['collection_ids'])}, "
                f"answers {count}/{len(split['test_ids']) * (2 if task == 'pbif' else 1)}"
            )
            if (arm / "paired-summary.json").exists():
                rows = read(arm / "paired-summary.json")["results"]
            elif files:
                print(f"    Live scores on {count} matched answers", flush=True)
                rows = score_direction(task, e, group, strength=strength, snapshot=files)
            else:
                continue
            for row in rows:
                print(
                    f"    {row['order']} {row['metric']}: {100 * row['native']:.1f}% -> "
                    f"{100 * row['steered']:.1f}% ({row['gain_pp']:+.2f} pp)"
                )


def queue_folder(model, group, strength=1.0):
    if group == "active":
        base = OUTPUTS / "diffa-flipped-active-steering-2048"
        return base if strength == 1 else base.with_name(f"{base.name}-x{strength:g}")
    return RUNS[model]


def worker(model, group="answer", strength=1.0, finish_1k_first=False):
    base = queue_folder(model, group, strength)
    with lock(base / "worker.lock"):
        if group == "active" and strength == 2:
            if (OUTPUTS / "diffa-flipped-1024-followup" / "priority.requested").exists():
                print("1k strengths and transfers have priority; their launcher will resume this queue.", flush=True)
                return
            from diffa_ifeval_cross_budget import OUT as frozen
            from diffa_ifeval_terrified_strength import OUT as strength_pilot

            for label, folder in (("terrified ×2 run", strength_pilot), ("frozen-vector check", frozen)):
                print(f"Waiting for any queued {label}.", flush=True)
                with lock(folder / "start.lock", wait=True), lock(folder / "worker.lock", wait=True):
                    pass
            # A manually launched evaluation can hold the dataset lock alone.
            print("Waiting for the IFEval run lock before preparing the sweep.", flush=True)
            with lock(RUNS[model] / "ifeval/.lock", wait=True):
                pass
        if finish_1k_first:
            from run_queues import flipped_heldout
            from diffa_ifeval_terrified_strength import OUT as strength_pilot

            print("Waiting for the current terrified strength pilot.", flush=True)
            with lock(strength_pilot / "start.lock", wait=True), lock(strength_pilot / "worker.lock", wait=True):
                pass
            print("Resuming the flipped 1k natural IFBench and MathIF cohorts.", flush=True)
            flipped_heldout.finish_scored()
            print(f"1k scores verified. Starting flipped 2k active-block steering at ×{strength:g}.", flush=True)
        if group == "active":
            pilot = ROOT / "outputs/diffa-ifeval-2048-angry-active"
            print("Waiting for the angry IFEval active-block pilot before continuing.", flush=True)
            with lock(pilot / "start.lock", wait=True), lock(pilot / "worker.lock", wait=True):
                pass
        python = SCORER
        if model == "kimi":
            print(
                "Waiting for the current spoken Kimi queue to release its locks.",
                flush=True,
            )
            with (
                lock(SPOKEN / "phi.start.lock", wait=True),
                lock(SPOKEN / "worker.lock", wait=True),
            ):
                pass
            from run_queues.kimi_spoken_phi import kimi_python

            python = Path("/venv/kimi-audio/bin/python")
            if not python.is_file():
                python = kimi_python()
            if not python or not python.is_file():
                raise FileNotFoundError("Kimi inference interpreter unavailable")
        failed = []
        for task in TASKS:
            run = RUNS[model] / task
            try:
                prepare(model, task)
                if model == "kimi":
                    benchmark(python, task, "generate", run)
                    benchmark(SCORER, task, "score", run)
                else:
                    for e in EMOTIONS:
                        vector = run / "vectors" / f"{e}-L31-{group}" / "direction.pt"
                        benchmark(
                            python,
                            task,
                            "collect",
                            run,
                            "--split",
                            str(run / "split.json"),
                            "--emotion",
                            e,
                            "--layer",
                            "31",
                            "--group",
                            group,
                        )
                        benchmark(
                            python,
                            task,
                            "steer",
                            run,
                            "--vector",
                            str(vector),
                            "--strength",
                            f"{strength:g}",
                        )
                        subprocess.run(
                            [str(SCORER), "-m", __spec__.name, model, "score", task, e,
                             *(["--active-block"] if group == "active" else []),
                             *(["--strength", f"{strength:g}"] if strength != 1 else [])],
                            check=True,
                        )
            except Exception:
                traceback.print_exc()
                failed.append(task)
        if failed:
            raise SystemExit("Incomplete: " + ", ".join(failed))
        print("Queue complete.", flush=True)


def start(model, group="answer", strength=1.0, finish_1k_first=False):
    base = queue_folder(model, group, strength)
    base.mkdir(exist_ok=True, parents=True)
    with (base / "start.lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Already queued. Log: {base / 'run.log'}")
            return
        with (base / "run.log").open("a") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", "-m", __spec__.name, model, "run",
                 *(["--active-block"] if group == "active" else []),
                 *(["--strength", f"{strength:g}"] if strength != 1 else []),
                 *(["--finish-1k-first"] if finish_1k_first else [])],
                cwd=ROOT,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(owner.fileno(),),
            )
        print(f"Queued PID {child.pid}. Log: {base / 'run.log'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=RUNS)
    p.add_argument("action", choices=("start", "run", "summary", "score"))
    p.add_argument("task", nargs="?", choices=TASKS)
    p.add_argument("emotion", nargs="?", choices=EMOTIONS)
    p.add_argument("--active-block", action="store_true",
                   help="Collect DIFFA L31 from the active 32-position block and steer held-out neutral.")
    p.add_argument("--strength", type=float, choices=(1.0, 1.5, 2.0), default=1.0)
    p.add_argument("--finish-1k-first", action="store_true",
                   help="Join the IFEval strength pilot, then complete and verify the flipped 1k natural scores before steering.")
    args = p.parse_args()
    if args.strength != 1 and not args.active_block:
        p.error("Strengths other than 1 require --active-block")
    if args.finish_1k_first and (not args.active_block or args.action not in ("start", "run")):
        p.error("--finish-1k-first requires an active-block start or run")
    if args.active_block and args.model != "diffa":
        p.error("--active-block requires DIFFA")
    group = "active" if args.active_block else "answer"
    os.chdir(ROOT)
    if (ROOT.parent / ".hf_home").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if args.action == "score":
        if args.model != "diffa" or not args.task or not args.emotion:
            p.error("score requires diffa, benchmark and emotion")
        score_direction(args.task, args.emotion, group, strength=args.strength)
    elif args.action == "summary":
        summary(args.model, group, args.strength)
    else:
        {"run": worker, "start": start}[args.action](args.model, group, args.strength, args.finish_1k_first)
