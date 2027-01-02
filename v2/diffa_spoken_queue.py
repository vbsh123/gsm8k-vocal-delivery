"""Original DIFFA spoken queue. Run with .venv-diffa/bin/python -m v2.diffa_spoken_queue start."""
import argparse
from collections import Counter
import fcntl
import gc
from importlib import import_module
import os
import resource
import subprocess
import sys
import tarfile
import time

from . import diffa_spoken_inputs as media, evaluation, experiment
from .kimi_reasoning import STYLES, read
from .utils import ROOT, atomic_bytes, digest, lock

MODULE = "v2.diffa_spoken_queue"
OUT = media.BASE
TASKS = ("mathif", "ifeval", "pbif", *media.kimi_spoken.TASKS)
LOG = OUT / "run.log"


def result(task):
    return ROOT.parent / f"diffa-spoken-{task}-L31.tar.gz"


def steer(run, plan, style):
    split = plan["reasoning_split"]
    gc.collect()
    path = experiment.collect(run, plan, split["collection_ids"], split["test_ids"],
                              style, 31, "answer", None, method="divergence")
    gc.collect()
    experiment.generate(run, plan, vector=path, strength=1, schedule="all")


def generate(task):
    run = OUT / task
    if task == "mathif":
        plan = media.prepare_math()
        # Let the GPU start before the remaining clips arrive from Kimi.
        first = [r for r in plan["records"] if r["style"] in ("neutral", "angry")]
        experiment.generate(run, dict(plan, records=first))
        while True:
            try:
                media.math_audio(plan, extra=True)
                break
            except (media.MissingAudio, EOFError, tarfile.ReadError) as exc:
                print(exc, "Waiting for the remaining three styles.", flush=True)
                time.sleep(60)
        gc.collect()
        experiment.generate(run, plan)
        # Make the delivery answers available even if later fitting or grading fails.
        export(task, delivery=True)
    else:
        plan = media.prepare_other(task)
        experiment.generate(run, plan)
    for style in STYLES:
        steer(run, plan, style)
    export(task)


def export(task, *, delivery=False, scored=False):
    run = OUT / task
    target = result(task)
    if delivery:
        target = target.with_name(target.name.replace("-L31", "-delivery"))
    tmp = target.with_suffix(".tmp")
    names = ["plan.json", "model.json", "natural/answers"]
    if not delivery:
        names += ["vectors", "steered"]
    if scored:
        names += ["natural/summary.json", "natural/scores.jsonl"]
    with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
        for name in names:
            tar.add(run / name, arcname=name)
    tmp.replace(target)
    print("Download" if scored else "Saved answers before scoring", target, flush=True)


def score_run(task, run, layer):
    plan = read(run / "plan.json")
    folders = {f"{s}-L{layer}-answer-divergence-all-x1" for s in STYLES}
    if {p.name for p in (run / "steered").iterdir()} != folders:
        raise ValueError("Missing or unexpected intervention")
    for s in STYLES:
        vector = run / "vectors" / f"{s}-L{layer}-answer-divergence"
        edit = run / "steered" / (vector.name + "-all-x1")
        fit = read(vector / "fit.json")
        expected = dict(vector_sha256=digest(vector / "direction.pt"), source_benchmark=task,
                        target_ids=sorted(plan["reasoning_split"]["test_ids"]), emotion=s, layer=layer,
                        group="answer", head=None, strength=1, schedule="all", method="divergence")
        if (read(edit / "intervention.json") != expected or
                fit["plan_sha256"] != digest(run / "plan.json") or
                any(fit[k] != v for k, v in plan["reasoning_split"].items())):
            raise ValueError(f"Wrong fit or intervention for {task}/{s}")
    bench = import_module("v2.benchmarks." + task)
    scorer = None
    if task in ("gsm8k", "bbh_multistep"):
        # Same released strict and flexible filters as the spoken Kimi run.
        from .scoring import HarnessTaskScorer

        def scorer(cache, bank, rows):
            data = HarnessTaskScorer("gsm8k", cache).score(
                [r["response"] for r in rows], [bank[r["question_id"]] for r in rows])
            return [{k: data[k][i]["correct"] for k in ("strict-match", "flexible-extract")}
                    for i in range(len(rows))]
    evaluation.evaluate(run, plan, bench, scorer=scorer)


def score(task):
    score_run(task, OUT / task, 31)
    export(task, scored=True)


def assigned(tasks):
    path = OUT / "delegated.txt"
    delegated = set(path.read_text().split()) if path.exists() else set()
    return [t for t in tasks if t not in delegated]


def launch(tasks):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "worker.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already queued.", LOG)
            return
        if "mathif" in assigned(tasks) and not (OUT / "mathif/audio").is_dir():
            media.archive(media.MATH)
        with LOG.open("a") as log:
            proc = subprocess.Popen([sys.executable, "-u", "-m", MODULE, "worker", *tasks],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=ROOT, pass_fds=(lease.fileno(),))
        print("Queued DIFFA spoken PID", proc.pid, "in order:", *assigned(tasks))
        print("Log", LOG)


def worker(tasks):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    failures = []
    for task in tasks:
        with lock(OUT / "assignment.lock", wait=True):
            if task not in assigned(tasks):
                print("Delegated", task)
                continue
            atomic_bytes(OUT / "current", task.encode())
        try:
            for phase in ("generate", "score"):
                print(phase, task, flush=True)
                child = subprocess.run([sys.executable, "-u", "-m", MODULE, phase, task], cwd=ROOT)
                if child.returncode:
                    failures.append((task, phase, child.returncode))
                    print("Incomplete:", failures[-1], "Check traceback above. Saved work retained.")
                    break
        finally:
            atomic_bytes(OUT / "current", b"")
    if failures:
        raise SystemExit(f"Retry incomplete jobs with start and their task names: {failures}")
    print("All assigned tasks scored.")


def delegate(tasks):
    with lock(OUT / "assignment.lock", wait=True):
        if any((OUT / t / "plan.json").exists() for t in tasks) or (
                (OUT / "current").is_file() and (OUT / "current").read_text() in tasks):
            raise ValueError("Only delegate unstarted tasks")
        previous = set(TASKS) - set(assigned(TASKS))
        atomic_bytes(OUT / "delegated.txt", ("\n".join(sorted(previous | set(tasks))) + "\n").encode())
    print("Removed from this host's queue. Start on the other host:", *tasks)


def summary(tasks):
    for task in tasks:
        run = OUT / task
        if task not in assigned(tasks):
            print(task, "delegated")
            continue
        if not (run / "plan.json").exists():
            print(task, "no plan yet")
            continue
        plan = read(run / "plan.json")
        total = len(experiment.natural_records(plan))
        counts = Counter(read(p)["record"]["style"] for p in (run / "natural/answers").glob("*.json"))
        print(task, f"{sum(counts.values())}/{total} natural", dict(counts))
        n = len(plan["reasoning_split"]["test_ids"]) * (2 if task == "pbif" else 1)
        for label, path in [("natural", run / "natural")] + [
                (s, run / "steered" / f"{s}-L31-answer-divergence-all-x1") for s in STYLES]:
            if label != "natural":
                print(task, "steered-" + label, f"{len(list((path/'answers').glob('*.json')))}/{n}")
            if (path / "summary.json").is_file():
                for row in read(path / "summary.json"):
                    if "rate" in row:
                        arm = row["style"] if label == "natural" else "steered-" + label
                        detail = ""
                        if "vs_neutral" in row:
                            stats = row["vs_neutral"]
                            p = next(stats[k] for k in ("mcnemar_exact_p", "paired_swap_p", "p") if k in stats)
                            detail = f" {stats['gain_pp']:+.2f} pp"
                            if p is not None:
                                detail += f" p={p:.5g}"
                        print(task, arm, row["order"], row["metric"], f"N={row['n']} {row['rate']:.2%}{detail}")
        if result(task).is_file():
            print("Archive", result(task))
    current = OUT / "current"
    if current.exists() and current.read_text().strip():
        print("Current task", current.read_text().strip())
    print("Log", LOG)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "summary", "worker", "generate", "score", "pack", "delegate"))
    parser.add_argument("tasks", nargs="*")
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks) or set(args.tasks) - set(TASKS):
        parser.error("Choose distinct tasks from " + " ".join(TASKS))
    os.environ["NLTK_DATA"] = os.pathsep.join(filter(None, [
        str(ROOT / "outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk"),
        str(ROOT / "outputs/omni-ifeval/nltk"), os.environ.get("NLTK_DATA")]))
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if args.action == "pack":
        return media.pack()
    if args.action in ("generate", "score"):
        if len(args.tasks) != 1:
            parser.error("Choose one task")
        return (generate if args.action == "generate" else score)(args.tasks[0])
    if args.action == "delegate" and not args.tasks:
        parser.error("Name the tasks being moved")
    return dict(start=launch, summary=summary, worker=worker, delegate=delegate)[args.action](args.tasks or TASKS)


if __name__ == "__main__":
    main()
