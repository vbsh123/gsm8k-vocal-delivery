"""Kimi reasoning on the paper cohorts. Use start --spoken for spoken questions."""
import argparse
import fcntl
import gc
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from zipfile import ZipFile

from . import experiment, kimi_spoken
from .benchmarks.written import half_split
from .complete_reasoning import MULTI, TEMP, TRACK, verify
from .utils import ROOT, atomic_bytes, digest, freeze, lock

SPOKEN = False
OUT = ROOT / "outputs/kimi-written-reasoning-L22"
BUNDLE = ROOT.parent / "diffa-reasoning-transfer.zip"
LEASE = ROOT.parent / "diffa-mix/outputs/diffa-mix-1024/six-task/launch.lock"
PYTHON = Path(os.environ.get("KIMI_REASONING_PYTHON", "/venv/kimi-audio/bin/python"))
TASKS = (MULTI, "gsm8k", "math500", TRACK, TEMP)
STYLES = ("angry", "happy", "sad", "terrified")
# Paper fit IDs, test IDs, instruction and question bank with fit labels removed.
CHOICES = {
    TEMP: "b35102635ad2df9372b3a7573288be4eb4a63b46b778ffb10adae2fac27d6b1c",
    TRACK: "0b42f071acafebc791639b845d6a2ac1666077d28177b3768314c82dbecfdc42",
}


def read(path):
    return json.loads(path.read_bytes())


def inputs(task, bundle, cache):
    if task not in CHOICES:
        plan = json.loads(bundle.read("reason.json"))["tasks"][task]["plan"]
        verify(task, plan)
        return plan["bank"], plan["instruction"], plan["collection_ids"], plan["test_ids"]
    bench = import_module("v2.benchmarks." + task)
    bank = bench.examples(cache)
    fit, test = half_split(bank)
    for q in fit:
        bank[q].pop("answer")
    vals = [[k, v["question"], v.get("answer")] for k, v in sorted(bank.items())]
    payload = json.dumps([fit, test, bench.INSTRUCTION, vals], sort_keys=True).encode()
    if sha256(payload).hexdigest() != CHOICES[task]:
        raise ValueError("Wrong BBH cohort or prompt")
    return bank, bench.INSTRUCTION, fit, test


def written_audio(run, z):
    from run_queues.flipped_budget import WAV_HASHES
    for style, sha in WAV_HASHES.items():
        data = z.read(style + ".wav")
        path = run / "audio" / (style + ".wav")
        if sha256(data).hexdigest() != sha or (path.exists() and digest(path) != sha):
            raise ValueError("Changed Jenny clip " + style)
        if not path.exists():
            atomic_bytes(path, data)
        freeze(path.with_suffix(".json"), dict(clip_id=style, audio_sha256=sha))
    return WAV_HASHES


def prepare(task):
    run = OUT / task
    with ZipFile(BUNDLE) as z:
        bank, instruction, fit, test = inputs(task, z, run / "release")
        if (fit, test) != half_split(bank) or any("answer" in bank[q] for q in fit):
            raise ValueError("Unexpected split or label in fitting pool")
        styles = ["neutral", *STYLES]
        if SPOKEN:
            media = kimi_spoken.inputs(task, bank, instruction, fit + test, styles)
        else:
            audio = written_audio(run, z)
            records = [dict(question_id=q, order="", style=s, clip=s,
                            prompt=instruction + "\n\n" + bank[q]["question"])
                       for q in fit + test for s in styles]
            media = dict(placement="flipped", audio=audio, records=records)
    plan = dict(benchmark=task, model="kimi", budget=512, seed=42, styles=styles, bank=bank,
                reasoning_split=dict(collection_ids=fit, test_ids=test),
                layer=22, strength=1, method="divergence", schedule="all", input_order="text-first",
                **media)
    freeze(run / "plan.json", plan)
    return plan


def generate(task, plan, emotion):
    run = OUT / task
    split = plan["reasoning_split"]
    # Use a view of the immutable full plan to generate only this round's recordings.
    styles = [emotion] + (["neutral"] if emotion == STYLES[0] else [])
    subset = [r for r in plan["records"] if r["style"] in styles]
    experiment.generate(run, dict(plan, records=subset))
    gc.collect()
    path = experiment.collect(run, plan, split["collection_ids"], split["test_ids"],
                              emotion, 22, "answer", None, method="divergence")
    gc.collect()
    if not completed_legacy_arm(run, plan, emotion, path):
        experiment.generate(run, plan, vector=path, strength=1., schedule="all")


def completed_legacy_arm(run, plan, emotion, vector):
    """Skip only fully scored written runs from before per-answer intervention hashes.

    collect() already rechecks the stored direction against all fitting pairs.
    Do not infer individual receipts, append to a legacy arm or edit saved rows.
    """
    if plan.get("placement") != "flipped":
        return False
    folder = run / "steered" / f"{emotion}-L22-answer-divergence-all-x1"
    score_file = run / "scores" / f"steered-{emotion}.json"
    if not score_file.is_file():
        return False
    files = list((folder / "answers").glob("*.json"))
    if not files or not any("intervention_sha256" not in read(p) for p in files):
        return False
    ids = plan["reasoning_split"]["test_ids"]
    expected = dict(vector_sha256=digest(vector), source_benchmark=plan["benchmark"],
                    target_ids=sorted(ids), emotion=emotion, layer=22, group="answer",
                    head=None, strength=1., schedule="all", method="divergence")
    if read(folder / "intervention.json") != expected:
        raise ValueError(f"Legacy intervention differs: {folder}")
    if len(files) != len(ids) or any("intervention_sha256" in read(p) for p in files):
        raise ValueError(f"Mixed or incomplete legacy answers: {folder}")
    rows = answers(run, plan, folder, "neutral")
    checksum = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    saved = read(score_file)
    if ([r["question_id"] for r in rows] != ids or saved["response_hash"] != checksum
            or not saved["scores"] or any(len(v) != len(ids) for v in saved["scores"].values())):
        raise ValueError(f"Legacy responses differ from saved scores: {folder}")
    print(f"Retaining {len(ids)} scored legacy answers in {folder}. "
          "Verified against the original intervention file and response hash. "
          "Per-answer intervention hashes unavailable.", flush=True)
    return True


def folders(run):
    for s in ["neutral", *STYLES]:
        yield s, run / "natural", s
        if s != "neutral":
            yield "steered-" + s, run / "steered" / (s + "-L22-answer-divergence-all-x1"), "neutral"


def answers(run, plan, folder, style):
    heldout = set(plan["reasoning_split"]["test_ids"])
    token = digest(run / "plan.json")
    rows = []
    for r in plan["records"]:
        if r["question_id"] not in heldout or r["style"] != style:
            continue
        path = folder / "answers" / (experiment.row_id(r) + ".json")
        if not path.exists():
            continue
        row = read(path)
        if plan.get("placement") == "spoken":
            receipt = read(run / "audio" / (r["clip"] + ".json"))
            if receipt["clip_id"] != r["clip"]:
                raise ValueError(f"Unmatched recording {path}")
            expected = receipt["audio_sha256"]
        else:
            expected = plan["audio"][style]
        if (row["record"] != r or row["audio_sha256"] != expected
                or row["plan_sha256"] != token or not isinstance(row["response"], str)):
            raise ValueError(f"Unmatched response {path}")
        rows.append(dict(question_id=r["question_id"], response=row["response"]))
    return rows


def grade_math(cache, bank, rows):
    """Pass whole responses and original solutions to the released minerva_math500 task."""
    from .benchmarks import math500

    return [item["math_verify"] for item in math500.score(cache, bank, rows)]


def score(task):
    from .scoring import HarnessTaskScorer, paired
    run = OUT / task
    if not (run / "plan.json").exists():
        print("No plan yet for", task)
        return
    plan = read(run / "plan.json")
    ids = plan["reasoning_split"]["test_ids"]
    bank = plan["bank"]
    if task != "math500":
        choice = task in CHOICES
        if choice:
            from v2.bbh_scorer import BBHScorer
            scorer = BBHScorer(task, run / "release")
        else:
            scorer = HarnessTaskScorer("gsm8k", run / "release")
        docs = [dict(input=bank[q]["question"], target=bank[q]["answer"]) if choice else bank[q] for q in ids]
    base = None
    for arm, folder, style in folders(run):
        if not folder.exists():
            continue
        rows = answers(run, plan, folder, style)
        if [r["question_id"] for r in rows] != ids:
            continue
        path = run / "scores" / (arm + ".json")
        token = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        if path.exists():
            saved = read(path)
            if saved["response_hash"] != token:
                raise ValueError("Changed answers for " + arm)
            scores = saved["scores"]
        else:
            if task == "math500":
                scores = {"math_verify": grade_math(run / "release", bank, rows)}
            else:
                out = scorer.score([r["response"] for r in rows], docs)
                scores = {m: [x["correct"] for x in out[m]] for m in ("strict-match", "flexible-extract")}
            if arm != "neutral" and base is None:
                raise ValueError("Missing matched neutral answers")
            stats = {k: paired(list(zip(base[k], v, strict=True))) for k, v in scores.items()} if base else {}
            freeze(path, dict(response_hash=token, scores=scores, paired=stats))
        if arm == "neutral":
            base = scores


def summary():
    for task in TASKS:
        run = OUT / task
        if not (run / "plan.json").exists():
            continue
        plan = read(run / "plan.json")
        if SPOKEN:
            count = sum(1 for _ in (run / "audio").glob("*.json"))
            print(task, f"{count}/{len(plan['requests'])} recordings")
        n = len(plan["reasoning_split"]["test_ids"])
        for arm, folder, style in folders(run):
            path = run / "scores" / (arm + ".json")
            if not path.exists():
                count = len(answers(run, plan, folder, style)) if folder.is_dir() else 0
                print(task, arm, f"{count}/{n} generated")
                continue
            saved = read(path)
            for k, vals in saved["scores"].items():
                comp = saved["paired"].get(k)
                note = f" ({comp['gain_pp']:+.2f} pp, p={comp['mcnemar_exact_p']:.4g})" if comp else ""
                print(task, arm, k, f"{sum(vals)/n:.1%}" + note)
    print("Log:", OUT / "run.log")


def export():
    target = OUT.parent.parent.parent / ("kimi-spoken-reasoning.tar.gz" if SPOKEN
                                        else "kimi-written-reasoning.tar.gz")
    temp = target.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz") as z:
        for task in TASKS:
            for path in sorted((OUT/task).rglob("*")):
                if path.is_file() and (path.suffix == ".json" or path.name == "direction.pt"):
                    z.add(path, arcname=str(path.relative_to(OUT)))
    temp.replace(target)
    print(target)


def delegated(task):
    # An existing worker launches a fresh interpreter per round. Honor the
    # explicit handoff between rounds without interrupting an active child.
    return (not SPOKEN and task in (TRACK, TEMP)
            and (OUT / "vox-math-only").is_file())


def mode_args():
    return ["--spoken"] if SPOKEN else []


def run_round(task, style):
    subprocess.run([sys.executable, "-u", "-m", "v2.kimi_reasoning", "generate",
                    "--tasks", task, "--emotion", style, *mode_args()], cwd=ROOT, check=True)
    try:
        grader = Path(os.environ.get("KIMI_REASONING_GRADER", ROOT / ".venv-diffa/bin/python"))
        if task == "math500":
            # Reuse the pinned, isolated CPU grading environment from the native queue.
            from diffa_vox_native import GRADE, install_grader
            install_grader()
            grader = GRADE
        subprocess.run([grader, "-u", "-m", "v2.kimi_reasoning",
                        "score", "--tasks", task, *mode_args()], cwd=ROOT, check=True, timeout=1600)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print("Scoring deferred. Saved answers retained.", exc, flush=True)


def worker(tasks):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    rounds = [(task, style) for style in STYLES for task in tasks]
    stop = Event()

    def audio_for(task, style):
        run = OUT / task
        kimi_spoken.materialize(run, read(run / "plan.json"), style, stop)

    # One CPU thread can prepare the next task while the GPU works on this one.
    print("Waiting for the Kimi queue lock", LEASE, flush=True)
    with lock(LEASE, wait=True), ThreadPoolExecutor(max_workers=1) as pool:
        print("Starting", "spoken" if SPOKEN else "written", "reasoning", flush=True)
        pending = pool.submit(audio_for, *rounds[0]) if SPOKEN else None
        try:
            for i, (task, style) in enumerate(rounds):
                if pending is not None:
                    pending.result()
                    if i+1 < len(rounds):
                        pending = pool.submit(audio_for, *rounds[i+1])
                print("Starting", task, style, flush=True)
                run_round(task, style)
        finally:
            stop.set()
        export()


def start(tasks):
    if not BUNDLE.is_file():
        raise SystemExit(f"Missing paper inputs {BUNDLE}")
    if not PYTHON.is_file():
        raise SystemExit(f"Missing Kimi environment {PYTHON}")
    OUT.mkdir(parents=True, exist_ok=True)
    # Keep the same open file description locked in the detached worker.
    with (OUT / "worker.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for task in tasks:
            plan = prepare(task)
            print(task, len(plan["reasoning_split"]["test_ids"]), "test")
            if SPOKEN:
                kimi_spoken.preflight(OUT / task, plan)
        env = dict(os.environ, HF_HOME=os.environ.get("KIMI_REASONING_CACHE", str(ROOT.parent/".hf_home")), HF_HUB_DISABLE_XET="1")
        env.pop("TRANSFORMERS_CACHE", None)
        with (OUT/"run.log").open("a") as log:
            cmd = [PYTHON, "-u", "-m", "v2.kimi_reasoning", "worker", "--tasks", *tasks, *mode_args()]
            child = subprocess.Popen(cmd,
                                     env=env, cwd=ROOT, start_new_session=True, pass_fds=(lease.fileno(),),
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("Kimi", "spoken" if SPOKEN else "written", "reasoning queued, PID", child.pid, "Log:", OUT/"run.log")
        return child


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start","worker","generate","score","summary","export","check"))
    parser.add_argument("--spoken", action="store_true", help="Synthesize the question and options in each delivery")
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--emotion", choices=STYLES, default="angry")
    args = parser.parse_args()
    if args.spoken:
        SPOKEN = True
        OUT = ROOT / "outputs/kimi-spoken-reasoning-L22"
        TASKS = kimi_spoken.TASKS
    args.tasks = args.tasks or TASKS
    if not set(args.tasks) <= set(TASKS) or len(set(args.tasks)) != len(args.tasks):
        parser.error("Choose distinct supported tasks from " + ", ".join(TASKS))
    if args.action == "start":
        try:
            start(args.tasks)
        except BlockingIOError:
            print("Already queued or running", OUT/"run.log")
    elif args.action == "worker":
        worker(args.tasks)
    elif args.action == "summary":
        summary()
    elif args.action == "export":
        export()
    else:
        for name in args.tasks:
            if args.action in ("generate", "score") and delegated(name):
                print("Assigned to DIFFA host", name, args.action)
                continue
            if args.action == "score":
                score(name)
            else:
                config = prepare(name)
                if args.action == "generate":
                    generate(name, config, args.emotion)
                else:
                    print(name, "ready")
