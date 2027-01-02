"""Voxtral: compare alternate Jenny instructions after written Kimi releases the GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from unittest.mock import patch

from . import azure, davis_ifeval as pilot, evaluation, experiment, recordings
from .benchmarks import ifeval
from .kimi_reasoning import LEASE
from .utils import ROOT, digest, freeze, lock

OUT = ROOT / "outputs/diffa-jenny-utterances"
ARCHIVE = ROOT.parent / "diffa-jenny-utterances.tar.gz"
WORDS = {"please": "Please do the task described in the text.",
         "read": "Read the text and follow its instructions."}
VOICE = "en-US-JennyNeural"
STYLES = list(pilot.WAV)
MODULE = "v2.vox_utterances"


def prepare(run, text):
    bank, ids = pilot.sample(run)
    requests = {s: dict(text=text, style=s, ssml=azure.azure_ssml(text, s, VOICE, 1.5))
                for s in STYLES}
    freeze(run/"requests.json", requests)
    if any(not (run/"audio"/(s+".json")).exists() for s in STYLES):
        if not all(os.getenv(k) for k in ("AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION")):
            raise SystemExit("Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION in this shell.")
        freeze(run/"region.json", os.environ["AZURE_SPEECH_REGION"])
    recordings.audio(run, dict(placement="flipped", requests=requests))
    audio = {s: digest(recordings.clip_path(run, s)) for s in STYLES}
    if len(set(audio.values())) != len(STYLES):
        raise ValueError("Identical clips across styles")
    records = [dict(question_id=q, order="", style=s, clip=s, prompt=bank[q]["prompt"])
               for q in ids for s in STYLES]
    plan = dict(benchmark="ifeval", revision=ifeval.REVISION, model="diffa", placement="flipped",
                voice=VOICE, intensity=1.5, rate_offset=0, carrier=text, styles=STYLES,
                audio=audio, seed=42, budget=1024, bank={q: bank[q] for q in ids}, records=records)
    freeze(run/"plan.json", plan)
    freeze(run/"model.json", pilot.MODEL)
    return plan


def environment():
    mix = pilot.MIX/"outputs/diffa-mix-1024"
    env = pilot.environment()
    env["PYTHONPATH"] += os.pathsep + str(mix/"diffa-packages")
    env["NLTK_DATA"] += os.pathsep + str(ROOT/"outputs/omni-ifeval/nltk")
    env["PYTHONNOUSERSITE"] = "1"
    env.pop("PYTHONHOME", None)
    return env


def summary():
    for name, text in WORDS.items():
        run = OUT/name/"natural"
        print(text, len(list((run/"answers").glob("*.json"))), "/ 500 generated")
        if (run/"summary.json").exists():
            for row in json.loads((run/"summary.json").read_text()):
                comp = row.get("vs_neutral")
                note = ""
                if comp:
                    p = comp.get("mcnemar_exact_p", comp.get("paired_swap_p"))
                    note = f" ({comp['gain_pp']:+.2f} pp, p={p:.5g})"
                print(row["style"], row["metric"], f"{row['rate']:.2%}"+note)
    print("Log", OUT/"run.log")
    if ARCHIVE.exists():
        print("Download", ARCHIVE)


def check_hub(hub):
    # The previous Vox transfers requested exact revisions. Its offline cache
    # therefore contains snapshots but need not have a mutable refs/main.
    pilot.check_weights(pilot.MODEL["checkpoint"], hub)


def worker():
    import nltk
    from src.modeling_DIFFA import DIFFAModel
    from src.fast_dllm.model.modeling_llada import LLaDAModelLM
    from peft import get_peft_model

    for hub in (Path("/dev/shm/diffa-mix/hub"), pilot.HUB, Path("/dev/shm/diffa1/hub"),
                ROOT.parent/".hf_home/hub"):
        try:
            check_hub(hub)
        except ValueError as error:
            print(error)
            continue
        break
    else:
        raise FileNotFoundError("Missing complete DIFFA cache on Vox")
    # A fresh interpreter must see this hub before importing transformers.
    os.environ.update(HF_HOME=str(hub.parent), HF_HUB_CACHE=str(hub), HUGGINGFACE_HUB_CACHE=str(hub))
    print("Verified DIFFA-2, LLaDA and Whisper in", hub)
    nltk.word_tokenize("Test.")
    for name, text in WORDS.items():
        run = OUT/name
        pilot.sample(run)
        if name == next(iter(WORDS)):
            ifeval.official_scorer(run/"release")
        prepare(run, text)
    print("10 verified clips. Waiting for written Kimi to release the GPU.")
    for k in ("AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION"):
        os.environ.pop(k, None)
    with lock(LEASE, wait=True):
        for name in WORDS:
            print("Running", name)
            subprocess.run([sys.executable, "-u", "-m", MODULE, "run", name], cwd=ROOT, check=True)
    temp = ARCHIVE.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz") as z:
        for name in WORDS:
            for part in ("plan.json", "requests.json", "region.json", "audio", "model.json",
                         "natural/scores.jsonl", "natural/summary.json"):
                z.add(OUT/name/part, arcname=name+"/"+part)
    temp.replace(ARCHIVE)
    summary()


def start():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"worker.lock").open("a") as lease, (OUT/"run.log").open("a") as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already queued", log.name)
            return
        if ARCHIVE.is_file():
            summary()
            return
        proc = subprocess.Popen([ROOT/".venv-omni/bin/python", "-u", "-m", MODULE, "worker"],
                                env=environment(), cwd=ROOT, pass_fds=(lease.fileno(),),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        print("Vox DIFFA preflight PID", proc.pid, "Log", log.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "summary", "worker", "run"))
    parser.add_argument("name", nargs="?", choices=WORDS)
    args = parser.parse_args()
    if args.action == "run":
        run = OUT/args.name
        plan = prepare(run, WORDS[args.name])
        with patch("v2.diffa.model_revisions", return_value=pilot.MODEL["checkpoint"]):
            experiment.generate(run, plan)
        evaluation.evaluate(run, plan, ifeval)
    else:
        dict(start=start, summary=summary, worker=worker)[args.action]()
