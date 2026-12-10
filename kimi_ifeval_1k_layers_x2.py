"""1,024-token spoken Kimi IFEval. Screen one answer layer at a time at +2."""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

import kimi_ifeval_aligned_fit as aligned
from v2.benchmarks import ifeval
from v2.experiment import save_tensor
from v2.kimi import Kimi
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/kimi-spoken-ifeval-1k-layers-x2"
ARCHIVE = ROOT / "data/kimi-spoken-ifeval-1k-layer-pilot.json.gz"
AUDIO_SOURCE = ROOT / "data/kimi-spoken-if-source.json.gz"
LAYERS = aligned.ALL_LAYERS
BUDGET = 1024
STRENGTH = 2


def archived(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def plan_inputs(source, out):
    history = archived(ARCHIVE)
    counts = history["strict_passes"]
    target = max((s for s in counts if s != "neutral"), key=counts.get)
    splits = aligned.partition(aligned.read(aligned.SPLIT))
    if set(history["dev"]) != set(splits["dev"]):
        raise ValueError("Archived controls do not cover the same 64 development IDs")
    source_plan = aligned.read(source / "plan.json")
    if (source_plan["benchmark"], source_plan["model"], source_plan["placement"]) != ("ifeval", "kimi", "spoken") or source_plan.get("kimi_audio_first"):
        raise ValueError("Expected original-order spoken Kimi IFEval inputs")
    original = archived(AUDIO_SOURCE)["ifeval"]
    hashes = {(q, s): h for q, order, s, h, size in original["clips"] if not order}
    records = {(r["question_id"], r["style"]): r for r in source_plan["records"]}
    inputs = {}
    for q in splits["fit"] + splits["dev"]:
        for s in ("neutral", target):
            r = records[q, s]
            if r["prompt"] != ifeval.INSTRUCTION or source_plan["bank"][q] != original["bank"][q]:
                raise ValueError(f"Spoken prompt differs for {q}/{s}")
            row = dict(record=r, audio_sha256=hashes[q,s])
            inputs[q,s] = aligned.checked_input(source, row)
    plan = dict(fit=splits["fit"], dev=splits["dev"], target=target, budget=BUDGET, strength=STRENGTH,
                layers=list(LAYERS), positions=list(aligned.POSITIONS), source_plan=digest(source / "plan.json"),
                archive=digest(ARCHIVE), audio_manifest=digest(AUDIO_SOURCE), model=aligned.read(source / "model.json"))
    plan["model"]["decoding"]["max_new_tokens"] = BUDGET
    freeze(out / "protocol.json", plan)
    return plan, inputs


def directions(model, sampler, out, plan, inputs):
    import torch
    total = None
    for index, q in enumerate(plan["fit"], 1):
        path = out / "pairs" / f"{q}.pt"
        if not path.exists():
            neutral = aligned.trace(model, sampler, inputs[q, "neutral"], layers=LAYERS, short=True)
            donor = aligned.trace(model, sampler, inputs[q, plan["target"]], layers=LAYERS, forced=neutral["ids"])
            delta, _ = aligned.aligned_difference(neutral, donor, LAYERS)
            save_tensor(path, dict(q=q, delta=delta.cpu()))
            print(f"Fit {index}/{len(plan['fit'])}: {q}", flush=True)
        pair = torch.load(path, map_location="cpu", weights_only=True)
        delta = pair["delta"]
        if pair["q"] != q or delta.shape != (len(LAYERS), 3584) or not delta.isfinite().all():
            raise ValueError(f"Incompatible fit pair {path}")
        total = delta.double() if total is None else total + delta
    vectors = (total / len(plan["fit"])).float()
    path = out / "vectors.pt"
    if path.is_file():
        if not torch.equal(vectors, torch.load(path, map_location="cpu", weights_only=True)):
            raise ValueError("Saved vectors differ from the fitted pairs")
    else:
        save_tensor(path, vectors)
    return vectors


def run(source, out):
    import torch
    plan, inputs = plan_inputs(source, out)
    controls = archived(ARCHIVE)["dev"]
    with gpu(), torch.inference_mode():
        model = Kimi(BUDGET)
        if model.settings != plan["model"]:
            raise ValueError("Kimi decoder settings differ from the reference")
        from kimia_infer.utils.sampler import KimiASampler
        vectors = directions(model, KimiASampler, out, plan, inputs)
        for q in plan["dev"]:
            base = inputs[q, "neutral"]
            replay = out / "replay" / f"{q}.json"
            if not replay.exists():
                response = model.generate(*base)["response"]
                checksum = hashlib.sha256(response.encode()).hexdigest()
                if checksum != controls[q]["neutral"][2]:
                    print(f"{q}: neutral replay differs from archive; scoring the saved replay as baseline.", flush=True)
                write_json(replay, dict(q=q, sha256=checksum, response=response))
            for layer in LAYERS:
                path = out / "answers" / f"L{layer:02}" / f"{q}.json"
                if path.exists():
                    continue
                with aligned.edit(model, layer, vectors[layer], STRENGTH):
                    response = model.generate(*base)["response"]
                write_json(path, dict(q=q, layer=layer, response=response))
            print(f"{q}: all {len(LAYERS)} layers saved", flush=True)


def summary(source, out):
    history = archived(ARCHIVE)
    ids = aligned.partition(aligned.read(aligned.SPLIT))["dev"]
    files = {layer: {p.stem: p for p in (out / "answers" / f"L{layer:02}").glob("*.json")} for layer in LAYERS}
    common = [q for q in ids if all(q in paths for paths in files.values())]
    print(f"{sum(len(paths) for paths in files.values())}/{len(ids)*len(LAYERS)} edited answers; "
          f"{len(common)}/{len(ids)} prompts with every layer saved.", flush=True)
    if not common:
        return
    plan = aligned.read(out / "protocol.json")
    if plan["dev"] != ids or plan["archive"] != digest(ARCHIVE):
        raise ValueError("Saved pilot differs from the archived cohort")
    target = plan["target"]
    controls = history["dev"]
    bank = archived(AUDIO_SOURCE)["ifeval"]["bank"]
    neutral = {}
    changed = []
    for q in common:
        replay = aligned.read(out / "replay" / f"{q}.json")
        strict, loose, expected = controls[q]["neutral"]
        if replay["q"] != q:
            raise ValueError(f"Wrong neutral replay for {q}")
        if "response" in replay and hashlib.sha256(replay["response"].encode()).hexdigest() != replay["sha256"]:
            raise ValueError(f"Corrupt neutral replay for {q}")
        if replay["sha256"] == expected:
            neutral[q] = dict(strict_prompt=strict, loose_prompt=loose)
        else:
            changed.append(dict(question_id=q, response=replay["response"]))
    if changed:
        scores = ifeval.score(source / "release", bank, changed)
        neutral.update((row["question_id"], metrics) for row, metrics in zip(changed, scores, strict=True))
    print(f"Neutral replay: {sum(m['strict_prompt'] for m in neutral.values())} strict, "
          f"{sum(m['loose_prompt'] for m in neutral.values())} loose passes of {len(common)}. "
          f"{len(changed)} replay texts differ from archive.")
    print(f"Archived natural {target}: {sum(controls[q][target][0] for q in common)} strict, "
          f"{sum(controls[q][target][1] for q in common)} loose passes of {len(common)}.")
    cache = {}
    print("Layer   Strict   Loose   Strict rescued / broken vs neutral   Strict gain (pp)")
    for layer, paths in files.items():
        rows = [aligned.read(paths[q]) for q in common]
        if any(row["q"] != q or row["layer"] != layer for q,row in zip(common, rows)):
            raise ValueError("Saved answer identity mismatch")
        keys = [(r["q"],r["response"]) for r in rows]
        missing = [k for k in keys if k not in cache]
        if missing:
            batch = [dict(question_id=q,response=text) for q,text in missing]
            cache.update(zip(missing, ifeval.score(source / "release", bank, batch), strict=True))
        strict = [cache[k]["strict_prompt"] for k in keys]
        wins = sum(p and not neutral[q]["strict_prompt"] for q,p in zip(common, strict))
        lost = sum(not p and neutral[q]["strict_prompt"] for q,p in zip(common, strict))
        print(f"L{layer:02} {sum(strict):9} {sum(cache[k]['loose_prompt'] for k in keys):7} "
              f"{wins:16} / {lost:<10} {(wins-lost)*100/len(common):+8.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    parser.add_argument("--source", type=Path, default=aligned.SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.action == "summary":
        summary(args.source, args.out)
        return
    if (ROOT.parent / ".hf_home").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    with lock(args.out / "worker.lock"):
        if args.action == "prepare":
            plan, _ = plan_inputs(args.source, args.out)
            print(f"Verified {len(plan['fit'])} fitting pairs and {len(plan['dev'])} development prompts. "
                  f"Target {plan['target']}; {len(LAYERS)} separate layers at +2, {BUDGET} answer tokens.")
        else:
            run(args.source, args.out)
            subprocess.run([ROOT / ".venv-diffa/bin/python", __file__, "summary",
                            "--source", args.source, "--out", args.out], check=True)


if __name__ == "__main__":
    main()
