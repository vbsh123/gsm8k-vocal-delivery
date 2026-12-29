"""Fresh neutral-only replay on the fitting half of Kimi spoken IFEval.

Place this file next to kimi_ifeval_replay.py. The prior test replay and all
fitting artifacts are read-only. This is a generation check, not evaluation
of a fitted vector on its own examples.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile

import kimi_ifeval_refit as refit
from kimi_ifeval_refit import old, read, spoken, sweep
from v2.benchmarks import ifeval
from v2.experiment import row_id
from v2.utils import ROOT, digest, freeze, gpu, lock, read_rows, write_json

OUT = ROOT / "outputs/kimi-ifeval-1024-neutral-replay-fit254"
SCRIPT = Path(__file__).resolve()
# Aggregate checksums over the historical neutral files, indexed by prompt ID.
WAV = "0c4c90201757559f5752a2a35df1517e4291fb6b8bb95e2761595858ef9c9f2c"
FIT = "79ea662243201cd88ab6be27ced891ea345c0973f75b3fa41e3b9854bf4d54b6"
DELIVERY = "9981cd98aa82b6b9dc5199e929c497c6f94143e4ccb1c81ca398712cfcf3e6fa"


def checksum(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def text_digest(texts):
    return checksum({q: hashlib.sha256(v.encode()).hexdigest() for q, v in texts.items()})


def validate(spec, records, split):
    ids = spec["fit"]
    if (len(ids) != 254 or len(spec["test"]) != 254
            or len(set(ids + spec["test"])) != 508
            or set(ids) != set(split["collection_ids"])
            or set(spec["test"]) != set(split["test_ids"])
            or [q for q, _, _, _ in records] != ids
            or len({key for _, _, _, key in records}) != 254):
        raise ValueError("Expected only the original 254 fitting IDs")
    if (spec["model"].get("input_order") or spec["budget"] != 1024
            or spec["model"]["decoding"]["max_new_tokens"] != 1024 or spec["seed"] != 42):
        raise ValueError("Expected text-first, seed 42, 1024-token generation")
    hashes = {}
    for q, order, base, _ in records:
        r = base["record"]
        if (order or r["question_id"] != q or r["style"] != "neutral"
                or r["order"] or r["prompt"] != ifeval.INSTRUCTION):
            raise ValueError(f"Wrong neutral input for {q}")
        hashes[q] = base["audio_sha256"]
    if checksum(hashes) != WAV:
        raise ValueError("Recordings do not match the original delivery run")


def prepare():
    if not (refit.OUT / "protocol.json").is_file():
        raise FileNotFoundError("Expected the completed Kimi 254 refit")
    spec, inputs, stamp = refit.prepare()
    records = list(old.records(spec, inputs, "fit"))
    validate(spec, records, read(sweep.fit.SPLIT))
    freeze(OUT / "protocol.json", dict(version=1, source=stamp, split="fit",
           ids=spec["fit"], wav=WAV, prompt=ifeval.INSTRUCTION, order="text-first",
           model=spec["model"], seed=spec["seed"], steering=False))
    return spec, records, digest(OUT / "protocol.json")


def cached(q, key, stamp):
    path = OUT / "answers/neutral" / f"{key}.json"
    if not path.exists():
        return None
    row = read(path)
    if row["q"] != q or row["order"]:
        raise ValueError(f"Wrong replay ID for {q}")
    return spoken.answer(OUT, "neutral", key, stamp)


def generate():
    spec, records, stamp = prepare()
    model = None
    for i, (q, _, base, key) in enumerate(records, 1):
        if cached(q, key, stamp) is not None:
            continue
        clip = old.checked_input(spoken.RUNS / "ifeval", base)
        if model is None:
            model = sweep.fit.Kimi(1024)
            if model.settings != spec["model"] or model.audio_first or len(model.layers) != 28:
                raise ValueError("Kimi checkpoint, decoder or input order changed")
        result = model.generate(*clip)
        write_json(OUT / "answers/neutral" / f"{key}.json",
                   dict(q=q, key=key, order="", arm="neutral", protocol=stamp,
                        audio_sha256=base["audio_sha256"], **result))
        print(f"Neutral replay {i}/254 {q}", flush=True)


def score():
    spec, records, stamp = prepare()
    texts = {q: cached(q, key, stamp) for q, _, _, key in records}
    if None in texts.values():
        raise ValueError("Incomplete fitting-half replay")
    src = spoken.RUNS / "ifeval"
    inputs = [dict(base["record"], response=texts[q]) for q, _, base, _ in records]
    scores = ifeval.score(src / "release", read(src / "plan.json")["bank"], inputs)
    mapped = dict(zip(spec["fit"], scores, strict=True))
    fingerprint = text_digest(texts)
    write_json(OUT / "comparison.json", dict(protocol=stamp, scores=mapped,
               matches_fit=fingerprint == FIT, matches_delivery=fingerprint == DELIVERY,
               text_digest=fingerprint))
    archive = ROOT.parent / "kimi-neutral-fit254.tar.gz"
    tmp = OUT / "export.tar.gz"
    with tarfile.open(tmp, "w:gz") as z:
        for name in ("protocol.json", "comparison.json", "environment.json"):
            z.add(OUT / name, arcname=name)
        for _, _, _, key in records:
            name = f"answers/neutral/{key}.json"
            z.add(OUT / name, arcname=name)
    tmp.replace(archive)
    print("Download", archive)


def saved_references(ids):
    # The refit reused the first 190 traces and captured the remaining 64 itself.
    reference = {}
    for q in ids:
        key = row_id(dict(question_id=q, order="", style="neutral"))
        path = refit.OUT / "ifeval/angry/fit" / f"{key}.json"
        if not path.exists():
            path = sweep.OUT / "fit" / f"{q}.json"
        if not path.exists():
            break
        row = read(path)
        if row["q"] != q:
            raise ValueError(f"Wrong saved fitting trace for {q}")
        reference[q] = row["neutral"]
    if len(reference) == len(ids) and text_digest(reference) == FIT:
        yield "saved fit", reference
    else:
        print("Complete verified fitting traces unavailable. Showing fresh scores only for this comparison.")
    # The original 1024-token delivery run may only exist in the local archive.
    for folder in ("kimi-spoken-ifeval508-sad-terrified", "kimi-spoken-ifeval508-happy",
                   "kimi-spoken-ifeval508"):
        path = ROOT / "outputs" / folder / "official-scored.jsonl"
        if path.is_file():
            texts = {r["question_id"]: r["response"] for r in read_rows(path)
                     if r["condition"] == "neutral" and r["question_id"] in ids}
            if set(texts) == set(ids) and text_digest(texts) == DELIVERY:
                yield "original delivery", texts
                break


def report_rates(scores, before=None):
    for mode in ("strict", "loose"):
        for unit in ("prompt", "instructions"):
            key = f"{mode}_{unit}"

            def flags(rows):
                if unit == "prompt":
                    return [r[key] for r in rows]
                return [flag for r in rows for flag in r[key]]

            now = flags(scores)
            rate = sum(now) / len(now)
            line = f"{key} {sum(now)}/{len(now)} ({rate:.2%})"
            if before is not None:
                old_flags = flags(before)
                old_rate = sum(old_flags) / len(old_flags)
                changes = sum(a != b for a, b in zip(old_flags, now, strict=True))
                line += f" vs {sum(old_flags)}/{len(old_flags)} ({old_rate:.2%}), "
                line += f"{100*(rate-old_rate):+.2f} pp, {changes} flipped"
            print(line)


def live():
    """Read an atomic snapshot of completed answers. Never write a partial score file."""
    protocol = OUT / "protocol.json"
    if not protocol.is_file():
        print("Replay has not initialized yet.")
        return
    stamp = digest(protocol)
    spec = read(protocol)
    ids = spec["ids"]
    if (len(ids) != 254 or set(ids) != set(read(sweep.fit.SPLIT)["collection_ids"])
            or spec["split"] != "fit" or spec["steering"] or spec["wav"] != WAV):
        raise ValueError("Expected the 254-prompt neutral fitting replay")
    fresh = {}
    for q in ids:
        key = row_id(dict(question_id=q, order="", style="neutral"))
        text = cached(q, key, stamp)
        if text is not None:
            fresh[q] = text
    n = len(fresh)
    print(f"{n}/{len(ids)} ({n/len(ids):.1%}) completed. Scores below use completed prompts only.")
    if not n:
        return
    src = spoken.RUNS / "ifeval"
    bank = read(src / "plan.json")["bank"]

    def grade(texts):
        rows = [dict(question_id=q, response=texts[q]) for q in fresh]
        result = ifeval.score(src / "release", bank, rows)
        if len(result) != n:
            raise ValueError("Incomplete scoring")
        return result

    scores = grade(fresh)
    compared = False
    for label, texts in saved_references(ids):
        changed = sum(fresh[q] != texts[q] for q in fresh)
        print(f"Fresh vs {label} on matched IDs. Text changed {changed}/{n} ({changed/n:.1%}).")
        report_rates(scores, grade(texts) if changed else scores)
        compared = True
    if not compared:
        report_rates(scores)


def summary():
    path = OUT / "comparison.json"
    if not path.exists():
        n = len(list((OUT / "answers/neutral").glob("*.json")))
        print(f"{n}/254 ({n/254:.1%}) fresh neutral answers")
        if (OUT / "run.log").exists():
            print(*read_tail(), sep="\n")
        return
    result = read(path)
    if (result["protocol"] != digest(OUT / "protocol.json")
            or set(result["scores"]) != set(read(OUT / "protocol.json")["ids"])):
        raise ValueError("Incompatible summary")
    print("Other 254 only, no steering. All texts match saved fit:", result["matches_fit"])
    print("All texts match original delivery:", result["matches_delivery"])
    for mode in ("strict", "loose"):
        rr = list(result["scores"].values())
        n = sum(r[mode+"_prompt"] for r in rr)
        ins = [flag for r in rr for flag in r[mode+"_instructions"]]
        print(f"{mode} prompts {n}/{len(rr)} ({n/len(rr):.2%}), instructions {sum(ins)/len(ins):.2%}")
    print(ROOT.parent / "kimi-neutral-fit254.tar.gz")


def read_tail():
    from collections import deque
    with (OUT / "run.log").open(errors="replace") as stream:
        return [line.strip() for line in deque(stream, maxlen=3)]


def start():
    for exe in (refit.KIMI_PYTHON, refit.SCORER):
        if not exe.is_file():
            raise FileNotFoundError(exe)
    prepare()
    env = dict(os.environ, HF_HOME=str(sweep.HUB.parent), HF_HUB_DISABLE_XET="1")
    env.pop("TRANSFORMERS_CACHE", None)
    with (OUT / "worker.lock").open("a") as lease, (OUT / "run.log").open("a") as log:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        child = subprocess.Popen([refit.KIMI_PYTHON, "-u", SCRIPT, "worker"], cwd=ROOT,
            env=env, start_new_session=True, pass_fds=(lease.fileno(),),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f"Queued neutral fitting-half replay, PID {child.pid}. Log at {log.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "summary", "worker", "score", "live"))
    args = parser.parse_args()
    if args.action == "start":
        try:
            start()
        except BlockingIOError:
            print("Replay already queued or running")
    elif args.action == "live":
        live()
    elif args.action == "summary":
        summary()
    elif args.action == "score":
        score()
        summary()
    else:
        import torch
        from importlib.metadata import version
        print("Waiting for a free GPU.")
        with lock(refit.TRANSFER, wait=True), gpu(), torch.inference_mode():
            freeze(OUT / "environment.json", dict(torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                transformers=version("transformers"), backend=digest(ROOT/"v2/kimi.py")))
            generate()
        subprocess.run([refit.SCORER, "-u", SCRIPT, "score"], cwd=ROOT, check=True)
