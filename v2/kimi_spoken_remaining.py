"""Run only the 33 remaining spoken IFEval prompts with the archived Jenny WAVs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from . import experiment
from .benchmarks import ifeval
from .kimi_written_ifeval import COHORT, LEASE, SPLIT, STYLES_ALL, score, summary
from .utils import ROOT, atomic_bytes, digest, freeze, lock

OUT = ROOT / "outputs/kimi-spoken-ifeval-remaining33"
SOURCE = ROOT.parent / "kimi-ifeval-33.zip"
ARCHIVE = ROOT.parent / "kimi-spoken-ifeval-remaining33.tar.gz"
KIMI = Path("/venv/kimi-audio/bin/python")
GRADE = ROOT / ".venv-diffa/bin/python"
INDEX = "60c86def801e33382c52bc5d745a46f610621c326591b0d4a86e20ab99c83f4e"


def prepare():
    split = json.loads(SPLIT.read_bytes())
    prior = sorted(split["collection_ids"] + split["test_ids"])
    if (split["official_revision"] != ifeval.REVISION or
            sha256(json.dumps(prior).encode()).hexdigest() != COHORT):
        raise ValueError("Unexpected prior cohort")
    all_items = ifeval.examples(OUT / "release")
    bank = {q: item for q, item in all_items.items() if q not in prior}
    if len(bank) != 33:
        raise ValueError("Unexpected remaining cohort")
    files = {f"{q}/{s}.wav": (q,s) for q in bank for s in STYLES_ALL}
    records, audio, index = [], {}, {}
    with ZipFile(SOURCE) as z:
        if sorted(z.namelist()) != sorted(files):
            raise ValueError("Expected all 165 original recordings")
        for name, (q,s) in files.items():
            key = f"{q}-{s}"
            path = OUT / "audio" / (key + ".wav")
            data = z.read(name)
            index[name] = audio[key] = sha256(data).hexdigest()
            if path.exists() and digest(path) != audio[key]:
                raise ValueError("Changed saved recording " + key)
            if not path.exists():
                atomic_bytes(path, data)
            records.append(dict(question_id=q, order="", style=s, clip=key, prompt=ifeval.INSTRUCTION))
    if sha256(json.dumps(index,sort_keys=True).encode()).hexdigest() != INDEX:
        raise ValueError("Audio differs from original Jenny archives")
    for key, sha in audio.items():
        freeze(OUT / "audio" / (key+".json"), dict(clip_id=key, audio_sha256=sha))
    plan = dict(benchmark="ifeval", model="kimi", placement="spoken", input_order="text-first",
                budget=1024, seed=42, styles=list(STYLES_ALL), revision=ifeval.REVISION,
                bank=bank, audio=audio, records=records)
    freeze(OUT / "plan.json", plan)
    return plan


def launch():
    for path in (SOURCE, KIMI, GRADE):
        if not path.is_file():
            raise FileNotFoundError(path)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"run.log").open("a") as log:
        env = dict(os.environ, HF_HOME=str(ROOT.parent/".hf_home"), HF_HUB_DISABLE_XET="1")
        env.pop("TRANSFORMERS_CACHE", None)
        env["NLTK_DATA"] = os.pathsep.join([str(ROOT/"outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk"),
                                            str(OUT/"nltk"), env.get("NLTK_DATA","")])
        proc = subprocess.Popen([GRADE, "-u", "-m", "v2.kimi_spoken_remaining", "worker"],
                                env=env, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    print("Kimi spoken IFEval queue PID",proc.pid, OUT/"run.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start","worker","generate","summary"])
    action = parser.parse_args().action
    if action == "start":
        launch()
        return
    if action == "generate":
        with lock(LEASE, wait=True):
            experiment.generate(OUT, prepare())
        return
    if action == "worker":
        with lock(OUT/"worker.lock"):
            import nltk
            plan = prepare()
            ifeval.official_scorer(OUT/"release")
            try:
                nltk.word_tokenize("Test.")
            except LookupError:
                nltk.download("punkt_tab", download_dir=str(OUT/"nltk"), raise_on_error=True)
                nltk.word_tokenize("Test.")
            print("Verified 165 recordings. Waiting for GPU.")
            subprocess.run([KIMI, "-u", "-m", "v2.kimi_spoken_remaining", "generate"],check=True)
            score(plan, OUT, ARCHIVE)
    summary(OUT, ARCHIVE, "Spoken IFEval remaining", 33)


if __name__ == "__main__":
    main()
