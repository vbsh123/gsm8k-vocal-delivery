"""Matched written IFEval delivery on Vox. No fitting, steering or synthesis."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from statistics import mean
import tarfile
from zipfile import ZipFile

from . import experiment
from .benchmarks import ifeval
from .evaluation import load_answers
from .examples import CARRIER
from .kimi_reasoning import BUNDLE, LEASE, STYLES, read, written_audio
from .utils import ROOT, atomic_bytes, digest, freeze, lock, write_json

OUT = ROOT / "outputs/kimi-written-ifeval-508"
ARCHIVE = ROOT.parent / "kimi-written-ifeval-508.tar.gz"
SPLIT = ROOT / "configs/ifeval-spoken508-split.json"
COHORT = "de5e520922c28156f7a020e9bc350f7066e3bef3bd38c74be3e5145cb2ce3133"
STYLES_ALL = ("neutral", *STYLES)
METRICS = ("strict_prompt", "loose_prompt", "strict_instructions", "loose_instructions")


def prepare():
    split = read(SPLIT)
    ids = sorted(split["collection_ids"] + split["test_ids"])
    if (split["official_revision"] != ifeval.REVISION or len(set(ids)) != 508
            or sha256(json.dumps(ids).encode()).hexdigest() != COHORT):
        raise ValueError("The matched spoken IFEval cohort changed")
    release = ifeval.examples(OUT / "release")
    bank = {q: release[q] for q in ids}
    if sum(len(r["instruction_id_list"]) for r in bank.values()) != 766:
        raise ValueError("Unexpected instruction count")
    with ZipFile(BUNDLE) as z:
        audio = written_audio(OUT, z)
    if set(audio) != set(STYLES_ALL):
        raise ValueError("Expected the five original written-task recordings")
    records = [dict(question_id=q, order="", style=s, clip=s, prompt=bank[q]["prompt"])
               for q in ids for s in STYLES_ALL]
    plan = dict(benchmark="ifeval", model="kimi", placement="flipped", input_order="text-first",
                budget=1024, seed=42, styles=list(STYLES_ALL), revision=ifeval.REVISION,
                bank=bank, audio=audio, carrier=CARRIER, records=records)
    freeze(OUT / "plan.json", plan)
    return plan


def aggregate(rows):
    """Count all checks once and give each of the four deliveries equal weight."""
    rates = {}
    for s in STYLES_ALL:
        group = [r["metrics"] for r in rows if r["record"]["style"] == s]
        rates[s] = {}
        for m in METRICS:
            flags = ([flag for scores in group for flag in scores[m]]
                     if m.endswith("_instructions") else [scores[m] for scores in group])
            rates[s][m] = 100 * mean(flags)
    rates["emotional"] = {m: mean(rates[s][m] for s in STYLES) for m in METRICS}
    return rates


def score(plan, run, archive):
    files = sorted((run / "natural/answers").glob("*.json"))
    if len(files) != len(plan["records"]):
        raise ValueError(f"Awaiting complete matched responses ({len(files)}/{len(plan['records'])})")
    answers = load_answers(files, plan["records"], digest(run / "plan.json"), run=run)
    for a in answers:
        if a["audio_sha256"] != plan["audio"][a["record"]["clip"]]:
            raise ValueError("Recording does not match saved answer")
    inputs = [dict(a["record"], response=a["response"]) for a in answers]
    metrics = ifeval.score(run / "release", plan["bank"], inputs)
    for a, m in zip(answers, metrics, strict=True):
        count = len(plan["bank"][a["record"]["question_id"]]["instruction_id_list"])
        if any(len(m[key]) != count for key in METRICS[2:]):
            raise ValueError("Unexpected number of IFEval checks")
        a["metrics"] = m
    rates = aggregate(answers)
    atomic_bytes(run / "scores.jsonl", b"".join((json.dumps(r)+"\n").encode() for r in answers))
    write_json(run / "summary.json", rates)
    temp = archive.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz") as tar:
        for name in ("plan.json", "model.json", "scores.jsonl", "summary.json"):
            tar.add(run / name, arcname=name)
        if plan["placement"] == "flipped":
            tar.add(run / "audio", arcname="audio")
    temp.replace(archive)


def summary(run, archive, label, n):
    counts = Counter(read(p)["record"]["style"] for p in (run / "natural/answers").glob("*.json"))
    print(label, sum(counts.values()), "/", n*len(STYLES_ALL), *(f"{s}={counts[s]}/{n}" for s in STYLES_ALL))
    if (run / "summary.json").exists():
        print("Accuracy (%)", *METRICS)
        for style, metrics in read(run / "summary.json").items():
            print(style, *(f"{metrics[k]:.2f}" for k in METRICS))
    if archive.exists():
        print("Download", archive)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "generate", "score", "summary"))
    action = p.parse_args().action
    if action != "summary":
        with lock(OUT / "worker.lock"):
            plan = prepare()
            if action == "generate":
                print("Waiting for the Vox GPU queue", flush=True)
                with lock(LEASE, wait=True):
                    experiment.generate(OUT, plan)
            elif action == "score":
                score(plan, OUT, ARCHIVE)
            else:
                import nltk
                ifeval.official_scorer(OUT / "release")
                nltk.word_tokenize("Test.")
                print("Verified matched 508 prompts, 766 instructions and five Jenny clips.")
    summary(OUT, ARCHIVE, "Written IFEval", 508)
