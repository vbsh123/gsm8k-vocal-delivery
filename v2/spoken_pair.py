"""Original DIFFA host. Synthesize raw BBH once, then run DIFFA and Kimi sequentially."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tarfile
import time
from zipfile import ZipFile

from . import diffa_spoken_inputs as media, diffa_spoken_queue as prior
from . import experiment, kimi_reasoning as reasoning, recordings
from .utils import ROOT, atomic_bytes, digest, freeze, lock

MODULE = "v2.spoken_pair"
OUT = Path("/dev/shm/spoken-pair")
LOG = OUT / "run.log"
BBH = (reasoning.MULTI, reasoning.TRACK, reasoning.TEMP)
TASKS = ("mathif", *BBH, "gsm8k")
IMPORTS = {"mathif": (media.MATH, media.MORE), "gsm8k": ("kimi-audio.tar.gz",)}
KIMI = ROOT / ".venv-kimi-written/bin/python"
GRADE = ROOT / ".venv-diffa/bin/python"
SAMPLE_HASH = "683b1c0c36b44e63122155a86f9e6adfb927505272f586eecfc68dbc2caf28f2"
LAYERS = {"diffa": 31, "kimi": 22}


def folder(model, task):
    return OUT / model / task


def result(model, task):
    return OUT / f"{model}-{task}-L{LAYERS[model]}.tar.gz"


def previews(task, plan, folder):
    try:
        path = media.archive("spoken-samples.zip")
    except media.MissingAudio:
        return 0
    if digest(path) != SAMPLE_HASH:
        raise ValueError(f"Check upload of {path}. Expected the reviewed sample ZIP.")
    keys = {(r["question_id"], r["style"]): r["clip"] for r in plan["records"]}
    count = 0
    with ZipFile(path) as z:
        for row in json.loads(z.read("samples.json")):
            if row["task"] != task or row["version"] != "raw":
                continue
            key = keys[row["q"], row["style"]]
            if row["original"] != row["text"] or row["text"] != plan["requests"][key]["text"]:
                raise ValueError("Preview differs from raw benchmark")
            if not (folder / (key + ".json")).exists():
                media.store(folder, key, z.read(row["file"]), row["sha256"])
                count += 1
    return count


def verify_audio(run, plan):
    hashes = {k: digest(recordings.clip_path(run, k)) for k in plan["requests"]}
    freeze(run / "wav-hashes.json", hashes)
    return hashes


def prepare_raw(task):
    if task not in BBH:
        raise ValueError(task)
    run = folder("diffa", task)
    plan = media.reasoning_plan(task, run, raw=True)
    freeze(run / "plan.json", plan)
    audio = run / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    print(task, previews(task, plan, audio), "raw previews imported", flush=True)
    pending = [(k, req) for k, req in plan["requests"].items() if not (audio/(k+".json")).exists()]
    print(task, len(pending), "new WAVs to synthesize", flush=True)
    for i in range(0, len(pending), 20):
        recordings.audio(run, dict(placement="spoken", requests=dict(pending[i:i+20])))
        print(task, len(plan["requests"])-max(0, len(pending)-i-20), "WAVs ready", flush=True)
    hashes = verify_audio(run, plan)
    other = folder("kimi", task)
    other.mkdir(parents=True, exist_ok=True)
    link = other / "audio"
    if not link.is_symlink():
        link.symlink_to(audio, target_is_directory=True)
    if link.resolve() != audio.resolve():
        raise ValueError("Kimi audio directory differs from DIFFA")
    freeze(other / "plan.json", dict(plan, model="kimi", layer=22, input_order="text-first"))
    freeze(other / "wav-hashes.json", hashes)
    target = OUT / (task + "-audio.tar.gz")
    if not target.exists():
        tmp = target.with_suffix(".tmp")
        with tarfile.open(tmp, "w:gz", compresslevel=1) as z:
            for part in ("audio", "wav-hashes.json", "plan.json"):
                z.add(run / part, arcname=part)
        tmp.replace(target)
    print("Shared raw inputs ready", target, flush=True)


def gsm_archive():
    try:
        return media.archive("kimi-gsm8k-audio.tar.gz").name
    except media.MissingAudio:
        return "kimi-audio.tar.gz"


def prepare_import(task):
    # Existing pipeline resolves audio symlinks under /dev/shm. Only this child uses the new root.
    media.BASE = OUT / "diffa"
    if task == "mathif":
        plan = media.prepare_math()
        media.math_audio(plan, extra=True)
    elif task == "gsm8k":
        plan = media.prepare_reasoning(task, archive_name=gsm_archive())
    else:
        raise ValueError(task)
    run = folder("diffa", task)
    hashes = {r["clip"]: digest(recordings.clip_path(run, r["clip"])) for r in plan["records"]}
    freeze(run/"wav-hashes.json", hashes)


def generate(model, task):
    run = folder(model, task)
    plan = reasoning.read(run/"plan.json")
    layer = LAYERS[model]
    if (plan["model"], plan["layer"], plan["benchmark"]) != (model, layer, task):
        raise ValueError("Wrong model or task")
    if task in BBH:
        verify_audio(run, plan)
    experiment.generate(run, plan)
    split = plan["reasoning_split"]
    for style in reasoning.STYLES:
        gc.collect()
        vector = experiment.collect(run, plan, split["collection_ids"], split["test_ids"],
                                    style, layer, "answer", None, method="divergence")
        gc.collect()
        experiment.generate(run, plan, vector=vector, strength=1, schedule="all")


def score(model, task):
    run = folder(model, task)
    prior.score_run(task, run, LAYERS[model])
    target = result(model, task)
    tmp = target.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=1) as z:
        for name in ("model.json", "plan.json", "wav-hashes.json", "natural", "vectors", "steered"):
            z.add(run / name, arcname=name)
    tmp.replace(target)
    print("Download", target, flush=True)
    # Keep a second copy of compact result archives when the overlay has room.
    saved = ROOT / "outputs/spoken-pair" / target.name
    if not saved.exists() and shutil.disk_usage(ROOT).free > target.stat().st_size + 400*1024**2:
        try:
            atomic_bytes(saved, target.read_bytes())
            print("Copied results to", saved)
        except OSError as error:
            print("RAM archive available, disk copy failed", error)


def child(phase, model, task):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_XET="1",
               NLTK_DATA=os.pathsep.join([str(ROOT/"outputs/omni-ifeval/nltk"),
                   str(ROOT/"outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk"),
                   os.getenv("NLTK_DATA", "")]))
    kimi = phase == "generate" and model == "kimi"
    home = Path(f"/dev/shm/kimi-written-{os.getuid()}/hf") if kimi else ROOT.parent/".hf_home"
    for name in ("TRANSFORMERS_CACHE", "PYTHONHOME", "PYTHONPATH"):
        env.pop(name, None)
    env.update(HF_HOME=str(home), HF_HUB_CACHE=str(home/"hub"), HUGGINGFACE_HUB_CACHE=str(home/"hub"))
    if phase == "generate" and model == "diffa":
        env["PYTHONPATH"] = str(ROOT/"external/DIFFA/DIFFA-2")
    print(phase, model, task, flush=True)
    subprocess.run([KIMI if kimi else GRADE, "-u", "-m", MODULE, phase, model, task],
                   env=env, cwd=ROOT, check=True)


def missing(task):
    absent = []
    names = (gsm_archive(),) if task == "gsm8k" else IMPORTS.get(task, ())
    for name in names:
        try:
            media.archive(name)
        except media.MissingAudio:
            absent.append(name)
    return absent


def schedule(tasks, pending, failures):
    # Prefer MathIF whenever its archives are present. Don't idle while uploads are pending.
    for model in LAYERS:
        remaining = [t for t in tasks if (model == "diffa" or t in BBH)
                     and not result(model, t).is_file()]
        while remaining:
            task = next((t for t in remaining if not missing(t)), None)
            if task is None:
                print("Waiting for upload", *[n for t in remaining for n in missing(t)], flush=True)
                break
            remaining.remove(task)
            try:
                if task in BBH:
                    pending[task].result()
                else:
                    child("import", model, task)
                child("generate", model, task)
                child("score", model, task)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                failures.append((model, task))
                print("Incomplete", model, task, error, flush=True)


def worker(tasks):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    failures = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = {t: pool.submit(child, "audio", "diffa", t) for t in tasks if t in BBH}
        print("Waiting for existing DIFFA spoken queue. Raw audio can prepare now.", flush=True)
        with lock(prior.OUT/"worker.lock", wait=True), lock(reasoning.LEASE, wait=True):
            schedule(tasks, pending, failures)
    # Recheck any archives that arrived during inference without holding the GPU while idle.
    waiting = [t for t in tasks if t in IMPORTS and not result("diffa", t).exists()
               and ("diffa", t) not in failures]
    while waiting:
        ready = [t for t in waiting if not missing(t)]
        if ready:
            with lock(prior.OUT/"worker.lock", wait=True), lock(reasoning.LEASE, wait=True):
                schedule(ready, {}, failures)
            waiting = [t for t in waiting if t not in ready]
        else:
            print("Waiting for", [n for t in waiting for n in missing(t)], flush=True)
            time.sleep(120)
    if failures:
        raise SystemExit(f"Retry with start after checking failures: {failures}")
    print("Finished", *tasks)


def start(tasks):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"worker.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already queued", LOG)
            return
        for task in tasks:
            if missing(task):
                print(task, "will wait for", *missing(task))
        if not reasoning.BUNDLE.is_file():
            raise FileNotFoundError(reasoning.BUNDLE)
        if set(tasks).intersection(BBH):
            try:
                print("Using raw previews from", media.archive("spoken-samples.zip"))
            except media.MissingAudio:
                print("No sample ZIP here. Synthesizing missing raw BBH clips directly.")
            if not KIMI.is_file():
                raise FileNotFoundError(KIMI)
            if not all(os.getenv(k) for k in ("AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION")):
                raise SystemExit("Set Azure speech key and region before start")
        with LOG.open("a") as log:
            proc = subprocess.Popen([GRADE, "-u", "-m", MODULE, "worker", *tasks],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=ROOT, pass_fds=(lease.fileno(),))
        print("Queued spoken pair PID", proc.pid, "Log", LOG)


def summary():
    for task in TASKS:
        for model, layer in LAYERS.items():
            if task not in BBH and model == "kimi":
                continue
            run = folder(model, task)
            if not (run/"plan.json").exists():
                print(model, task, "pending", *missing(task))
                continue
            plan = reasoning.read(run/"plan.json")
            print(model, task, len(list((run/"audio").glob("*.wav"))), "clips")
            for name, count in [("natural", len(experiment.natural_records(plan)))] + [
                (f"steered/{s}-L{layer}-answer-divergence-all-x1", len(plan["reasoning_split"]["test_ids"]))
                for s in reasoning.STYLES]:
                arm = run/name
                if (arm/"summary.json").is_file():
                    for r in reasoning.read(arm/"summary.json"):
                        if "rate" in r:
                            print(name if name!="natural" else r["style"], r["metric"], f"{r['rate']:.2%}")
                else:
                    print(name, len(list((arm/"answers").glob("*.json"))), "/", count)
            if result(model, task).is_file():
                print("Download", result(model, task))
    print("Log", LOG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start","worker","summary","audio","import","generate","score"))
    parser.add_argument("args", nargs="*")
    a = parser.parse_args()
    if a.action in ("start", "worker"):
        if set(a.args)-set(TASKS) or len(set(a.args)) != len(a.args):
            parser.error("Expected distinct spoken task names")
        (start if a.action == "start" else worker)(a.args or TASKS)
    elif a.action == "summary":
        summary()
    else:
        model, task = a.args
        if task not in TASKS or model not in LAYERS or (model == "kimi" and task not in BBH):
            parser.error("Unsupported model or task")
        if a.action == "audio":
            prepare_raw(task)
        elif a.action == "import":
            prepare_import(task)
        else:
            (generate if a.action == "generate" else score)(model, task)
