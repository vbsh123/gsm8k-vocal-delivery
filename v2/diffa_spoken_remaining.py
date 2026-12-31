"""Complete spoken DIFFA-2 IFEval delivery for the 33 duration-excluded prompts.

Run from the original host with python -m v2.diffa_spoken_remaining start.
Short recordings use native generation. Longer ones use v2's full-audio chunking.
"""
import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from . import experiment
from .benchmarks import ifeval
from .kimi_spoken_remaining import INDEX, SOURCE
from .kimi_written_ifeval import COHORT, SPLIT, STYLES_ALL, score, summary
from .utils import ROOT, atomic_bytes, digest, freeze, lock

OUT = ROOT / "outputs/diffa-spoken-ifeval-remaining33"
ARCHIVE = ROOT.parent / "diffa-spoken-ifeval-remaining33.tar.gz"
LABEL = "DIFFA-2 spoken IFEval remaining"


def prepare():
    split = json.loads(SPLIT.read_bytes())
    prior = sorted(split["collection_ids"] + split["test_ids"])
    if (split["official_revision"] != ifeval.REVISION or
            sha256(json.dumps(prior).encode()).hexdigest() != COHORT):
        raise ValueError("Unexpected original spoken IFEval cohort")
    # Reuse the original host's Google release, verified by ifeval.examples.
    for name, expected in ifeval.CHECKSUMS.items():
        src = ROOT / "external/ifeval/instruction_following_eval" / name
        dest = OUT / "release/instruction_following_eval" / name
        if not dest.exists() and src.is_file() and digest(src) == expected:
            atomic_bytes(dest, src.read_bytes())
    examples = ifeval.examples(OUT / "release")
    bank = {q: row for q, row in examples.items() if q not in prior}
    if len(bank) != 33 or not set(prior) <= examples.keys():
        raise ValueError("Expected the exact 33 missing questions")

    index, clips, records = {}, {}, []
    with ExitStack() as stack:
        sources = [stack.enter_context(ZipFile(p)) for p in (
            SOURCE, ROOT.parent / "diffa-ifeval-33-terrified.zip",
            ROOT.parent / "jenny-terrified-math-ifeval.zip",
        ) if p.is_file()]
        for i, q in enumerate(examples):
            if q not in bank:
                continue
            for style in STYLES_ALL:
                key = f"{q}-{style}"
                name = f"{q}/{style}.wav"
                folder = "jenny-terrified-ifeval/spoken" if style == "terrified" else "azure-spoken-ifeval"
                original = f"outputs/{folder}/q{i:05d}-azure-{style}.wav"
                saved = OUT / "audio" / (key + ".wav")
                if saved.exists():
                    data = saved.read_bytes()
                else:
                    data = next((z.read(member) for z in sources for member in (name, original)
                                 if member in z.NameToInfo), None)
                    if data is None:
                        src = ROOT / original
                        if not src.is_file():
                            raise FileNotFoundError(f"Missing {src}. Supply {SOURCE} and retry.")
                        data = src.read_bytes()
                index[name] = sha256(data).hexdigest()
                clips[key] = data
                records.append(dict(question_id=q, order="", style=style, clip=key, prompt=ifeval.INSTRUCTION))
    if sha256(json.dumps(index, sort_keys=True).encode()).hexdigest() != INDEX:
        raise ValueError("Recordings differ from the archived 165 original Jenny WAVs")
    audio = {}
    for row in records:
        key = row["clip"]
        path = OUT / "audio" / (key + ".wav")
        if not path.exists():
            atomic_bytes(path, clips[key])
        audio[key] = index[row["question_id"] + "/" + row["style"] + ".wav"]
        freeze(path.with_suffix(".json"), dict(clip_id=key, audio_sha256=audio[key]))
    plan = dict(benchmark="ifeval", model="diffa", placement="spoken", budget=1024,
                seed=42, styles=list(STYLES_ALL), revision=ifeval.REVISION, bank=bank,
                audio=audio, records=records)
    freeze(OUT / "plan.json", plan)
    print("Verified 33 prompts and 165 recordings. Full audio, 1024 tokens, seed 42.")
    return plan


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
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "v2.diffa_spoken_remaining", "run"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(lease.fileno(),))
        print("Queued DIFFA PID", proc.pid, "Log", log)


def run():
    with lock(OUT / "worker.lock"):
        plan = prepare()
        experiment.generate(OUT, plan)
        score(plan, OUT, ARCHIVE)
        summary(OUT, ARCHIVE, LABEL, 33)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "check", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "summary":
        summary(OUT, ARCHIVE, LABEL, 33)
        print("Log", OUT / "run.log")
    else:
        {"check": prepare, "start": start, "run": run}[action]()
