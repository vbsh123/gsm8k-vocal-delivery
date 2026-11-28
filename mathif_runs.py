"""Paired natural delivery on the complete MathIF release."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import runpy
from statistics import mean
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch
from urllib.request import urlopen
import wave

from winning_diffa_sweeps import digest, freeze
from phi4_sweep import job_lock
from steer import read_rows

CODE_REV = "0f92ee5c9435f7329e3e508b8c8ec56e890eaa70"
DATA_REV = "66acb2bca9a7a9318f8790eea951e2c18a97148f"
HASHES = json.loads((Path(__file__).parent/"data/mathif_release_hashes.json").read_text())
UPSTREAM = Path("outputs/mathif-release")
INPUTS = Path("outputs/mathif-spoken-inputs")
AUDIO = INPUTS/"audio"
FOLDERS = {"diffa": Path("outputs/diffa-mathif-flipped"), "kimi": Path("outputs/kimi-mathif-spoken")}
STYLES = ("neutral", "angry")
COT = r"Let's think step by step and output the final answer within \boxed{}."
EXAMPLE = "math500_single/level2-single-0"


def prompt(item):
    return item["question"] + COT + " ".join(item["constraint_desc"])


def release():
    bank = {}
    for name, checksum in HASHES.items():
        path = UPSTREAM/name
        if not path.exists():
            if name.startswith("data/"):
                url = f"https://huggingface.co/datasets/TingchenFu/MathIF/resolve/{DATA_REV}/{path.name}"
            else:
                url = f"https://raw.githubusercontent.com/TingchenFu/MathIF/{CODE_REV}/{name}"
            with urlopen(url, timeout=120) as response:
                data = response.read()
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"Downloaded release file differs: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
        if digest(path) != checksum:
            raise ValueError(f"Local MathIF release file differs: {path}")
        if name.startswith("data/"):
            for row in read_rows(path):
                # Some official IDs recur in different files.
                key = f"{path.stem}/{row['id']}"
                if key in bank:
                    raise ValueError(f"Duplicate MathIF item: {key}")
                bank[key] = row
    if len(bank) != 420 or Counter(len(r["constraint_desc"]) for r in bank.values()) != {1:140, 2:140, 3:140}:
        raise ValueError("Incomplete MathIF release")
    return bank


def questions(bank):
    return {q: dict(question_id=q, question=prompt(r), answer="") for q,r in bank.items()}


def recordings(bank):
    from cloud_tts_smoke import azure_ssml
    from run_reasoning_transfer import source_records
    voice = "en-US-JennyNeural"
    for row in read_rows(AUDIO/"plan.jsonl"):
        if (row["provider"] != "azure" or row["voice"] != voice or row["style"] not in STYLES
                or row["request"] != azure_ssml(row["question"], row["style"], voice, 1.5)):
            raise ValueError("Unexpected MathIF audio manifest")
    return source_records(AUDIO, questions(bank), STYLES)


def hashes(clips):
    return {f"{q}/{s}": r["audio_sha256"] for (q,s),r in clips.items()}


def prepare_audio(bank):
    from run_reasoning_transfer import generate_audio
    generate_audio(AUDIO, list(questions(bank).values()), STYLES)
    clips = recordings(bank)
    for clip in clips.values():
        with wave.open(clip["audio_file"]) as wav:
            if len(wav.readframes(wav.getnframes())) != wav.getnframes()*wav.getsampwidth()*wav.getnchannels():
                raise ValueError(f"Truncated WAV: {clip['audio_file']}")
    freeze(INPUTS/"wav-hashes.json", hashes(clips))
    print(f"{len(clips)}/840 verified WAVs ready", flush=True)


def pack(bank):
    clips = recordings(bank)
    manifest = INPUTS/"wav-hashes.json"
    if hashes(clips) != json.loads(manifest.read_text()):
        raise ValueError("WAVs differ from completed synthesis")
    dest = Path("outputs/mathif-spoken-inputs.tar.gz")
    tmp = dest.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
        for name in HASHES:
            tar.add(UPSTREAM/name)
        for path in [manifest, AUDIO/"plan.jsonl", AUDIO/"questions.jsonl"]:
            tar.add(path)
        for clip in clips.values():
            tar.add(AUDIO/Path(clip["audio_file"]).name)
    tmp.replace(dest)
    checksum = sha256()
    with dest.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            checksum.update(chunk)
    print(f"{dest.resolve()}  SHA-256 {checksum.hexdigest()}", flush=True)


def make_plan(model, bank):
    import run_diffa_spoken_prompt as pilot
    from run_spoken_ifeval import PROMPT
    plan = dict(name=FOLDERS[model].name, task="mathif", protocol="mathif-v1", model=model,
                data_revision=DATA_REV, scorer_revision=CODE_REV, primary_metric="soft",
                seed=42, max_new_tokens=1024, bank=bank)
    if model == "diffa":
        from collie_placement import flipped_carriers
        from pbif_emotions import PHRASE
        clips = flipped_carriers(FOLDERS[model])
        plan["recipe"] = dict(pilot.evaluation.night.vanilla.RECIPE, max_new_tokens=1024)
        plan["records"] = [dict(clips[s], question_id=q, style=s, condition=s, prompt=prompt(row),
                                spoken_prompt=PHRASE) for q,row in bank.items() for s in STYLES]
    else:
        from evaluate_kimi_audio import MODEL, REVISION, SOURCE_REVISION, TOKENIZER_REVISION
        from kimi_bbh_layer_diagnostic import PARAMS
        clips = recordings(bank)
        if hashes(clips) != json.loads((INPUTS/"wav-hashes.json").read_text()):
            raise ValueError("Kimi WAVs differ from the audio-generation machine")
        plan.update(model=MODEL, revision=REVISION, source_revision=SOURCE_REVISION,
                    tokenizer_revision=TOKENIZER_REVISION, prompt=PROMPT, params=dict(PARAMS, max_new_tokens=1024))
        plan["records"] = [dict(clips[q,s], condition=s, spoken_prompt=prompt(row))
                           for q,row in bank.items() for s in STYLES]
    return plan


def official_scores(items, responses):
    """Execute the pinned author script and retain its per-example score lists."""
    from langdetect import DetectorFactory
    DetectorFactory.seed = 42
    with TemporaryDirectory() as tmp:
        answers = Path(tmp)/"responses.jsonl"
        data = Path(tmp)/"items.jsonl"
        answers.write_text("".join(json.dumps({"response": r})+"\n" for r in responses))
        data.write_text("".join(json.dumps(r)+"\n" for r in items))
        script = UPSTREAM/"code/eval_if.py"
        argv = [str(script), "--hypothesis_path", str(answers), "--data_path", str(data)]
        with (patch.object(sys, "argv", argv),
              patch("pdb.set_trace", side_effect=ValueError("Upstream MathIF verifier failed")),
              patch.object(sys, "path", [str(script.parent.resolve()), *sys.path]),
              redirect_stdout(io.StringIO())):
            result = runpy.run_path(str(script), run_name="__main__")
    metrics = dict(hard=result["strict"], soft=result["loose"], correct=result["correct"])
    if any(len(v) != len(items) for v in metrics.values()):
        raise ValueError("MathIF scorer skipped items")
    return metrics


def report(folder, plan, *, export=False):
    import run_diffa_spoken_prompt as pilot
    from pbif_emotions import paired_mean
    from rescore_audio_steering import paired
    saved = pilot.saved(folder, plan)
    ids = [q for q in plan["bank"] if all((q,s) in saved for s in STYLES)]
    print(f"{folder.name}: {len(saved)}/840 responses, {len(ids)}/420 matched prompts.", flush=True)
    if not ids:
        return
    scores = [official_scores([plan["bank"][q] for q in ids], [saved[q,s]["response"] for q in ids]) for s in STYLES]
    if export:
        from winning_diffa_sweeps import atomic_text
        rows = (dict(question_id=q, condition=s, **{k:v[i] for k,v in metrics.items()})
                for s,metrics in zip(STYLES, scores) for i,q in enumerate(ids))
        atomic_text(folder/"official-scored.jsonl", "".join(json.dumps(r)+"\n" for r in rows))
    for metric in ("soft", "hard", "correct"):
        n, a = (group[metric] for group in scores)
        differences = [y-x for x,y in zip(n,a)]
        if metric == "soft":
            result = paired_mean(differences)
            ci, p = result["ci95_pp"], result["p"]
            if all(v == 0 for v in differences):
                ci, p = [0,0], 1
        else:
            result = paired(list(zip(n,a)))
            ci, p = result["ci95_gain_pp"], result["mcnemar_exact_p"]
        print(f"{metric}: neutral {mean(n):.1%} -> angry {mean(a):.1%}, "
              f"{100*mean(differences):+.2f} pp, 95% CI {ci}, p={p}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=("prompt", "audio", *FOLDERS))
    parser.add_argument("action", nargs="?", default="run")
    args = parser.parse_args()
    if args.target == "audio" and args.action == "summary":
        print(f"{sum(1 for _ in AUDIO.glob('q*-azure-*.wav'))}/840 WAVs present")
        return
    bank = release()
    if args.target == "prompt":
        key = EXAMPLE if args.action == "run" else args.action
        print(prompt(bank[key]))
        return
    if args.target == "audio":
        with job_lock(INPUTS):
            if args.action == "pack":
                pack(bank)
            elif args.action == "run":
                prepare_audio(bank)
            else:
                parser.error("Unknown audio action")
        return
    import run_diffa_spoken_prompt as pilot
    folder = FOLDERS[args.target]
    config = folder/"run_config.json"
    if args.action == "summary":
        if config.is_file():
            report(folder, json.loads(config.read_text()))
        else:
            print(f"{folder.name}: awaiting preparation")
        return
    if args.action != "run":
        parser.error("Unknown inference action")
    with job_lock(folder):
        plan = make_plan(args.target, bank)
        freeze(config, plan)
        if len(pilot.saved(folder, plan, repair=True)) < len(plan["records"]):
            official_scores([next(iter(bank.values()))], ["Preflight."])
            if args.target == "diffa":
                from diffa_model_receipts import model_revisions
                with pilot.gpu_queue():
                    from src.dataloader import build_chat_prompt
                    freeze(folder/"model-revisions.json", model_revisions())
                    pilot.generate(folder, plan, pilot.evaluation.night.DiffaBackend(), build_chat_prompt)
            else:
                from kimi_pbif_spoken import long_audio_guard
                from kimi_spoken_ifeval import generate
                generate(plan, folder, input_guard=long_audio_guard)
        report(folder, plan, export=True)


if __name__ == "__main__":
    main()
