"""Paired, five-style Qwen2.5-Omni IFEval at 1,024 tokens, spoken and flipped."""
import argparse
import gzip
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import qwen_omni_text as qwen
from run_queues import flipped_budget
from v2 import examples
from v2.benchmarks import ifeval
from v2.evaluation import evaluate
from v2.experiment import row_id
from v2.natural_summary import report
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/qwen-ifeval-200-1024"
SPOKEN = ROOT / "outputs/v2/kimi-spoken-2048/ifeval/audio"
REFERENCE = ROOT / "data/kimi-spoken-if-source.json.gz"
PLACEMENTS = ("spoken", "flipped")
STYLES = ("neutral", "angry", "happy", "sad", "terrified")
SIZE = 200
BUDGET = 1024


def prepare(out):
    with gzip.open(REFERENCE, "rt") as stream:
        reference = json.load(stream)["ifeval"]
    bank = reference["bank"]
    ids = random.Random(42).sample(sorted(bank), SIZE)
    subset = {q: bank[q] for q in ids}
    historical = {(q, s): h for q, order, s, h, size in reference["clips"] if not order}
    freeze(out / "questions.json", ids)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "bank.json"
        write_json(path, subset)
        for placement in PLACEMENTS:
            run = out / placement
            args = SimpleNamespace(bank=path, ids=None, limit=None, instruction=None,
                                   run=run, placement=placement, model=qwen.MODEL, styles=list(STYLES),
                                   budget=BUDGET, voice="en-US-JennyNeural", intensity=1.5, carrier=examples.CARRIER)
            examples.prepare(ifeval, "ifeval", args)
            plan = json.loads((run / "plan.json").read_text())
            hashes = {r["clip"]: (historical[r["question_id"], r["style"]] if placement == "spoken"
                                  else flipped_budget.WAV_HASHES[r["style"]]) for r in plan["records"]}
            freeze(run / "wav-hashes.json", hashes)
            freeze(run / "model.json", dict(model=qwen.MODEL, revision=qwen.REVISION,
                   transformers=qwen.TRANSFORMERS, system_prompt=qwen.SYSTEM_PROMPT,
                   input_order="audio-first", max_new_tokens=BUDGET, do_sample=False,
                   return_audio=False, sample_rate=16000, attention="sdpa", dtype="bfloat16"))


def verified_audio(run, plan, spoken_audio):
    hashes = json.loads((run / "wav-hashes.json").read_text())
    clips = {}
    for key, request in plan["requests"].items():
        if plan["placement"] == "spoken":
            path = spoken_audio / (key + ".wav")
            if not path.exists() and spoken_audio == SPOKEN:
                path = run / "audio" / path.name
        else:
            path = run / "audio" / (key + ".wav")
            if not path.exists():
                candidates = [ROOT / "outputs/v2/kimi-audio-first-flipped-2048/ifeval/audio" / path.name]
                candidates.extend(flipped_budget.RUNS / t / "audio" / path.name for t in flipped_budget.BANKS)
                candidates.append(ROOT / "outputs/diffa-terrified-spoken-to-flipped/carriers" /
                                  (request["style"] + ".wav"))
                atomic_bytes(path, flipped_budget.carrier(request["style"], candidates))
        if not path.is_file() or digest(path) != hashes[key]:
            raise ValueError(f"Missing or changed {plan['placement']} recording: {path}")
        clips[key] = path, hashes[key]
    return clips


def generate(out, spoken_audio, *, check_only=False):
    pending = []
    for placement in PLACEMENTS:
        run = out / placement
        plan = json.loads((run / "plan.json").read_text())
        checksum = digest(run / "plan.json")
        clips = verified_audio(run, plan, spoken_audio)
        for row in plan["records"]:
            target = run / "natural/answers" / (row_id(row) + ".json")
            path, wav_hash = clips[row["clip"]]
            receipt = dict(record=row, plan_sha256=checksum, audio_sha256=wav_hash)
            if target.exists():
                saved = json.loads(target.read_text())
                if any(saved.get(k) != v for k, v in receipt.items()) or not isinstance(saved.get("response"), str):
                    raise ValueError(f"Incompatible saved answer: {target}")
            else:
                pending.append((path, row["prompt"], receipt, target))
        print(f"{placement}: {len(clips)} verified WAVs for {len(plan['records'])} answers.", flush=True)
    print(f"{len(pending)}/{2*SIZE*len(STYLES)} generations pending.", flush=True)
    if check_only or not pending:
        return
    with gpu():
        model, processor = qwen.load_model()
        for idx, (path, prompt, receipt, target) in enumerate(pending, 1):
            text = processor.apply_chat_template(qwen.conversation(prompt), tokenize=False, add_generation_prompt=True)
            response, tokens = qwen.generate_text(model, processor, path, text, BUDGET)
            write_json(target, dict(**receipt, response=response, output_tokens=tokens))
            print(f"{idx}/{len(pending)} · {target.parent.parent.parent.name} · "
                  f"{receipt['record']['question_id']} · {receipt['record']['style']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "run", "score", "summary"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--spoken-audio", type=Path, default=SPOKEN)
    args = parser.parse_args()
    if args.action == "summary":
        for placement in PLACEMENTS:
            report(args.out / placement, SIZE * len(STYLES))
        return
    with lock(args.out / ".lock"):
        prepare(args.out)
        if args.action in ("check", "run"):
            if (ROOT.parent / ".hf_home").is_dir():
                os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
            generate(args.out, args.spoken_audio, check_only=args.action == "check")
        if args.action == "score":
            for placement in PLACEMENTS:
                run = args.out / placement
                evaluate(run, json.loads((run / "plan.json").read_text()), ifeval)


if __name__ == "__main__":
    main()
