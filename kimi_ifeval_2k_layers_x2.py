"""Positive double-strength screen using the frozen 2k Kimi aligned answer vectors."""
import argparse

import kimi_ifeval_aligned_fit as aligned
from v2.benchmarks import ifeval
from v2.utils import digest, freeze, gpu, lock

BASE = aligned.OUT.with_name(aligned.OUT.name + "-all-layers")
OUT = aligned.OUT.with_name("kimi-spoken-ifeval-2k-layers-x2")
ARMS = [("aligned", layer, 2) for layer in aligned.ALL_LAYERS]


def prepare():
    # A missing archive must never silently create a new fit protocol.
    receipt = digest(BASE / "protocol.json")
    splits, controls = aligned.prepare(aligned.SOURCE, BASE, aligned.ALL_LAYERS)
    ids = splits["dev"]
    for q in ids:
        aligned.checked_input(aligned.SOURCE, controls[q, "neutral"])
    for _, layer, _ in ARMS:
        answers(BASE / "dev", ("aligned", layer, 1), ids)
    freeze(OUT / "protocol.json", dict(base_protocol=receipt, vectors=digest(BASE / "vectors.pt"),
           budget=2048, target="angry", start="neutral", dev=ids, arms=[list(arm) for arm in ARMS],
           positions=list(aligned.POSITIONS)))
    return ids, controls


def run():
    import torch
    ids, controls = prepare()
    with gpu(), torch.inference_mode():
        vectors = torch.load(BASE / "vectors.pt", map_location="cpu", weights_only=True)
        h = vectors["aligned"]
        if h.shape != (len(ARMS), 3584) or not h.isfinite().all():
            raise ValueError("Invalid frozen aligned vectors")
        model = aligned.Kimi(2048)
        if model.settings != aligned.read(aligned.SOURCE / "model.json"):
            raise ValueError("Kimi settings differ from the 2k natural controls")
        aligned.sweep(model, None, aligned.SOURCE, OUT, controls, ids, "screen", ARMS, vectors, aligned.ALL_LAYERS)


def answers(folder, arm, ids):
    name = aligned.arm_name(arm)
    keys = []
    for q in ids:
        row = aligned.read(folder / name / f"{q}.json")
        if (row["q"], row["arm"]) != (q, name):
            raise ValueError(f"Wrong answer in {folder}/{name}/{q}.json")
        keys.append((q, row["response"]))
    return keys


def summary():
    ids = aligned.partition(aligned.read(aligned.SPLIT))["dev"]
    dirs = [OUT / "screen" / aligned.arm_name(arm) for arm in ARMS]
    common = [q for q in ids if all((folder / f"{q}.json").is_file() for folder in dirs)]
    print(f"2k +2x: {sum((p/f'{q}.json').is_file() for p in dirs for q in ids)}/{len(ids)*len(ARMS)} answers; "
          f"{len(common)} common prompts.", flush=True)
    if not common:
        return
    splits, controls = aligned.prepare(aligned.SOURCE, BASE, aligned.ALL_LAYERS)
    plan = aligned.read(OUT / "protocol.json")
    if (plan["dev"] != splits["dev"] or plan["base_protocol"] != digest(BASE / "protocol.json")
            or plan["vectors"] != digest(BASE / "vectors.pt")):
        raise ValueError("Saved 2k screen differs from the frozen fit")
    bank = aligned.read(aligned.SOURCE / "plan.json")["bank"]
    scores = {(q, row["response"]): row["metrics"] for (q, _), row in controls.items()}
    neutral = [controls[q, "neutral"]["metrics"]["strict_prompt"] for q in common]
    angry = [controls[q, "angry"]["metrics"]["strict_prompt"] for q in common]
    print(f"Natural strict: neutral {sum(neutral)}, angry {sum(angry)}. "
          "Layer | strict +1 / +2 | loose +1 / +2 | +2 rescued / broken vs neutral | angry-only recovered")
    for arm in ARMS:
        method, layer, _ = arm
        one = answers(BASE / "dev", (method, layer, 1), common)
        two = answers(OUT / "screen", arm, common)
        missing = list(dict.fromkeys(k for k in one + two if k not in scores))
        if missing:
            rows = [dict(question_id=q, response=text) for q, text in missing]
            scores.update(zip(missing, ifeval.score(aligned.SOURCE / "release", bank, rows), strict=True))
        edited = [scores[k]["strict_prompt"] for k in two]
        rescued = sum(e and not n for e, n in zip(edited, neutral))
        broken = sum(n and not e for e, n in zip(edited, neutral))
        donor_only = [a and not n for a, n in zip(angry, neutral)]
        recovered = sum(d and e for d, e in zip(donor_only, edited))
        counts = [sum(scores[k][m] for k in group) for m in ("strict_prompt", "loose_prompt") for group in (one, two)]
        print(f"L{layer:02}   {counts[0]:2} / {counts[1]:2}      {counts[2]:2} / {counts[3]:2}       "
              f"{rescued:2} / {broken:<2}       {recovered}/{sum(donor_only)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    action = parser.parse_args().action
    if action == "summary":
        summary()
    elif action == "prepare":
        prepare()
    else:
        with lock(OUT / "worker.lock"):
            run()
