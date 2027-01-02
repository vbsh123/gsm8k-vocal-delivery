"""Complete natural delivery on the missing reasoning IDs, preserving all original runs."""
import argparse
from contextlib import ExitStack
import fcntl
from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from tempfile import TemporaryDirectory

from . import evaluation, experiment, kimi_reasoning as kr, spoken_pair as pair
from .benchmarks.written import half_split
from .reasoning_delivery import SIZES, STYLES
from .utils import ROOT, atomic_bytes, digest, freeze, lock

MODULE = "v2.full_reasoning"
OUT = ROOT / "outputs/reasoning-extra-delivery"
if os.environ.get("DIFFA_EXTRA_IN_RAM") == "1":
    OUT = pair.OUT / "reasoning-extra-delivery"
SPOKEN = ROOT / "outputs/kimi-spoken-reasoning-L22"
JOBS = {
    "kimi": [("kimi", "spoken", "gsm8k"),
             *(("kimi", "written", t) for t in (kr.MULTI, "gsm8k", "math500"))],
    "diffa": [(m, "spoken", t) for m in ("diffa", "kimi") for t in pair.BBH]
             + [("diffa", "spoken", "gsm8k"), ("kimi", "written", kr.TRACK),
                ("kimi", "written", kr.TEMP)],
}


def source(model, mode, task):
    if mode == "written":
        return kr.OUT / task
    if model == "kimi" and task == "gsm8k":
        return SPOKEN / task
    return pair.folder(model, task)


def select(plan, model, mode, task):
    fit, test = half_split(plan["bank"])
    split = plan["reasoning_split"]
    if (len(fit) != SIZES[task] or fit != split["collection_ids"] or test != split["test_ids"]
            or plan["benchmark"] != task or plan["model"] != model
            or plan["placement"] != ("flipped" if mode == "written" else "spoken")
            or plan["budget"] != 512 or plan["seed"] != 42 or tuple(plan["styles"]) != STYLES
            or plan.get("full_delivery") or plan.get("kimi_audio_first") or any("answer" in plan["bank"][q] for q in fit)):
        raise ValueError("Changed reasoning cohort, decoder or input format")
    ids = set(fit)
    records = plan["records"]
    expected = {(q, s) for q in fit + test for s in STYLES}
    if len(records) != len(expected) or {(r["question_id"], r["style"]) for r in records} != expected:
        raise ValueError("Missing or duplicate delivery records")
    if mode == "spoken":
        for r in records:
            request = plan["requests"][r["clip"]]
            if (request["text"] != plan["bank"][r["question_id"]]["question"]
                    or request["style"] != r["style"] or request["audio_id"] != r["question_id"]):
                raise ValueError("Expected raw questions in the matching style")
    return [r for r in records if r["question_id"] in ids]


def prepare(model, mode, task):
    src = source(model, mode, task)
    if mode == "written":
        kr.prepare(task)
    plan = kr.read(src/"plan.json")
    records = select(plan, model, mode, task)
    run = OUT/model/mode/task
    run.mkdir(parents=True, exist_ok=True)
    # Preserve the exact original checksum. Like kimi_reasoning.generate, use
    # an in-memory record subset only. No label or vector is passed to generation.
    if not (run/"plan.json").exists():
        atomic_bytes(run/"plan.json", (src/"plan.json").read_bytes())
    if digest(run/"plan.json") != digest(src/"plan.json"):
        raise ValueError("Source plan changed")
    audio = run/"audio"
    if not audio.is_symlink():
        audio.symlink_to(src/"audio", target_is_directory=True)
    if audio.resolve(strict=True) != (src/"audio").resolve(strict=True):
        raise ValueError("Wrong audio directory")
    if (src/"model.json").exists():
        freeze(run/"model.json", kr.read(src/"model.json"))
    if mode == "spoken" and (src/"wav-hashes.json").exists():
        pair.verify_audio(src, plan)
    freeze(run/"scope.json", dict(source_plan=digest(src/"plan.json"), split="collection_ids",
                                  responses=len(records), steering=False))
    return run, plan, records


def generate(*job):
    run, plan, records = prepare(*job)
    experiment.generate(run, dict(plan, full_delivery=True, records=records))
    evaluation.load_answers(sorted((run/"natural/answers").glob("*.json")), records,
                            digest(run/"plan.json"), run=run, complete=True)


def arithmetic(cache, bank, rows):
    from .scoring import HarnessTaskScorer
    data = HarnessTaskScorer("gsm8k", cache).score(
        [r["response"] for r in rows], [bank[r["question_id"]] for r in rows])
    return [{m: data[m][i]["correct"] for m in ("strict-match", "flexible-extract")}
            for i in range(len(rows))]


def score(model, mode, task):
    run, plan, records = prepare(model, mode, task)
    src = source(model, mode, task)
    name = "gsm8k_full" if task == "gsm8k" else task
    bench = import_module("v2.benchmarks."+name)
    bank = bench.examples(run/"release")
    if bank.keys() != plan["bank"].keys() or any(
            bank[q]["question"] != item["question"] or
            ("answer" in item and bank[q]["answer"] != item["answer"])
            for q, item in plan["bank"].items()):
        raise ValueError("Question bank differs from release")
    scorer = arithmetic if task in ("gsm8k", kr.MULTI) else bench.score
    # Only combine a complete original test set from the same model and plan.
    old = src/"natural/answers"
    held = experiment.natural_records(plan)
    full = all((old/(experiment.row_id(r)+".json")).is_file() for r in held)
    if full:
        if kr.read(run/"model.json") != kr.read(src/"model.json"):
            raise ValueError("Original decoder changed")
        records = plan["records"]
    label = "full" if full else "additional"
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        view = Path(tmp)
        for part in ("plan.json", "audio", "release"):
            (view/part).symlink_to(run/part)
        answers = view/"natural/answers"
        answers.mkdir(parents=True)
        test = set(plan["reasoning_split"]["test_ids"])
        for r in records:
            folder = old if r["question_id"] in test else run/"natural/answers"
            key = experiment.row_id(r)+".json"
            (answers/key).symlink_to(folder/key)
        evaluation.evaluate(view, dict(plan, records=records, bank=bank, full_delivery=True),
                            bench, scorer=scorer)
        for part in ("scores.jsonl", "summary.json"):
            atomic_bytes(run/label/part, (view/"natural"/part).read_bytes())
    print(model, mode, task, label, len(records), "responses scored")


def archive(role):
    dest = (OUT.parent if OUT == pair.OUT/"reasoning-extra-delivery" else ROOT.parent) / f"reasoning-extra-{role}.tar.gz"
    temp = dest.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz", compresslevel=1) as tar:
        for job in JOBS[role]:
            run = OUT.joinpath(*job)
            for name in ("plan.json", "scope.json", "model.json", "natural/answers", "additional", "full"):
                path = run/name
                if path.exists():
                    tar.add(path, arcname=str(path.relative_to(OUT)))
    temp.replace(dest)
    print("Snapshot", dest)


def child(role, action, job):
    python = pair.GRADE
    home = ROOT.parent/".hf_home"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_XET="1")
    for name in ("PYTHONHOME", "PYTHONPATH", "TRANSFORMERS_CACHE", "AZURE_SPEECH_KEY"):
        env.pop(name, None)
    if action == "score" and job[2] == "math500":
        grader = ROOT/"outputs/diffa-vox-native-512/grader/bin/python"
        if grader.is_file():
            python = grader
    if action == "generate":
        if job[0] == "diffa":
            env["PYTHONPATH"] = str(ROOT/"external/DIFFA/DIFFA-2")
        elif role == "diffa":
            python = pair.KIMI
            home = Path(f"/dev/shm/kimi-written-{os.getuid()}/hf")
        else:
            python = kr.PYTHON
    env.update(HF_HOME=str(home), HF_HUB_CACHE=str(home/"hub"), HUGGINGFACE_HUB_CACHE=str(home/"hub"))
    subprocess.run([python, "-u", "-m", MODULE, action, role, str(JOBS[role].index(job))],
                   cwd=ROOT, env=env, check=True)


def recover_tracking_audio():
    """Retry the interrupted raw synthesis, keeping all validated receipts."""
    from .azure import TransientTTSError
    for attempt in range(4):
        try:
            pair.prepare_raw(kr.TRACK)
            return
        except TransientTTSError:
            if attempt == 3:
                raise
            print("Tracking network interruption. Retrying from receipts in one minute.")
            time.sleep(60)


def ensure_tracking():
    """The old worker remembers its failed audio future, even after audio is repaired."""
    for model in pair.LAYERS:
        if not pair.result(model, kr.TRACK).is_file():
            pair.child("generate", model, kr.TRACK)
            pair.child("score", model, kr.TRACK)


def worker(role, recover=False):
    pending = list(JOBS[role])
    failed = []
    print("Waiting behind existing experiments", role)
    if recover:
        if role != "diffa":
            raise ValueError("Tracking audio lives on original DIFFA")
        try:
            recover_tracking_audio()
        except (OSError, ValueError, RuntimeError) as error:
            print("Tracking audio incomplete", error)
            failed.append(("tracking", "audio"))
            pending = [j for j in pending if j[1:] != ("spoken", kr.TRACK)]
            recover = False
    if role == "kimi":
        for folder in ("diffa-davis-ifeval-100", "kimi-spoken-IF-L26", "kimi-written-mathif-L22"):
            with lock(ROOT/"outputs"/folder/"worker.lock", wait=True):
                pass
    while pending:
        with ExitStack() as stack:
            if role == "diffa":
                stack.enter_context(lock(pair.prior.OUT/"worker.lock", wait=True))
            stack.enter_context(lock(kr.LEASE, wait=True))
            if recover:
                try:
                    ensure_tracking()
                except (OSError, subprocess.CalledProcessError) as error:
                    print("Tracking held-out run incomplete", error)
                    failed.append(("tracking", "held-out"))
                    pending = [j for j in pending if j[1:] != ("spoken", kr.TRACK)
                               or pair.result(j[0], kr.TRACK).is_file()]
                recover = False
            job = next((j for j in pending if j[1]=="written" or
                        (source(*j)/"model.json").exists()), None)
            if job:
                pending.remove(job)
                print("Starting additional delivery", *job)
                try:
                    child(role, "generate", job)
                    child(role, "score", job)
                except (OSError, subprocess.CalledProcessError) as error:
                    print("Incomplete", *job, error)
                    failed.append(job)
                archive(role)
        if job is None:
            print("Waiting for source runs", pending)
            time.sleep(120)
    if failed:
        raise SystemExit(f"Saved progress. Check failures and restart: {failed}")
    print("All additional delivery jobs complete", role)


def start(role, recover=False):
    if recover:
        if role != "diffa" or not (pair.folder("diffa", kr.TRACK)/"plan.json").is_file():
            raise ValueError("Expected the existing raw Tracking run on original DIFFA")
        if not all(os.getenv(k) for k in ("AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION")):
            raise SystemExit("Set Azure key and region before resuming Tracking")
    needed = [pair.GRADE, kr.BUNDLE, pair.KIMI if role=="diffa" else kr.PYTHON]
    if role == "kimi":
        needed.append(SPOKEN/"gsm8k/plan.json")
    for p in needed:
        if not p.is_file():
            raise FileNotFoundError(p)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"worker.lock").open("a") as lease, (OUT/"run.log").open("a") as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already queued", log.name)
            return
        cmd = [sys.executable, "-u", "-m", MODULE, "worker", role]
        if recover:
            cmd.append("--recover-tracking")
        proc = subprocess.Popen(cmd,
                                cwd=ROOT, pass_fds=(lease.fileno(),), start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("Queued", sum(SIZES[j[2]]*5 for j in JOBS[role]), "including resume. PID", proc.pid, log.name)


def summary(role):
    for job in JOBS[role]:
        run = OUT.joinpath(*job)
        count = len(list((run/"natural/answers").glob("*.json")))
        print(*job, f"{count}/{SIZES[job[2]]*5} additional answers")
        for label in ("full", "additional"):
            path = run/label/"summary.json"
            if path.is_file():
                for row in kr.read(path):
                    print(label, row["style"], row["metric"], row["n"], f"{row['rate']:.2%}")
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "worker", "summary", "generate", "score"))
    parser.add_argument("role", choices=JOBS)
    parser.add_argument("index", type=int, nargs="?")
    parser.add_argument("--recover-tracking", action="store_true",
                        help="Original DIFFA only, after the Tracking audio child exited")
    a = parser.parse_args()
    if a.recover_tracking and (a.role != "diffa" or a.action not in ("start","worker")):
        parser.error("Tracking recovery requires start diffa")
    if a.action in ("generate", "score"):
        (generate if a.action=="generate" else score)(*JOBS[a.role][a.index])
    elif a.action=="summary":
        summary(a.role)
    else:
        (start if a.action=="start" else worker)(a.role, a.recover_tracking)
