"""Probe identification, followed by a fixed MultiArith steering test on Phi."""
import argparse
from contextlib import nullcontext
import json
import os
import random

import torch

import diffa_angry_style_probe as probe
from v2.benchmarks import multiarith
from v2.diffa import Diffa
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = probe.OUT / "steering"
BANK = ROOT / "data/diffa_style_probe/multiarith-steering30.json"
METHOD = "paired-ridge"
STYLES = ("neutral", "sad", "happy", "terrified", "angry")


def select_vector(train, layers):
    # Select only on source questions. Seeded split and shallowest tie break.
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(42))
    split = 4 * len(order) // 5
    fit_ids, valid_ids = order[:split], order[split:]
    axes = probe.fit_axes(train[fit_ids])
    rates = []
    for index in range(len(layers)):
        scores = train[valid_ids, :, index].double() @ axes[index, 2]
        rates.append(probe.metrics(scores)["top1"])
    index = max(range(len(layers)), key=rates.__getitem__)
    return index, rates, valid_ids.tolist()


def freeze_intervention(plan, ids, train, axes):
    index, rates, validation = select_vector(train, probe.LAYERS)
    axis = axes[index, 2]
    # One training-set angry-minus-rest gap along the selected unit axis.
    delta = (train[:, 0, index].double() - train[:, 1:, index].double().mean(1)).mean(0)
    gap = float(delta @ axis)
    if not 0 < gap < float("inf"):
        raise ValueError("Invalid source angry-minus-rest gap.")
    vector = (gap * axis).float()
    spec = dict(protocol="diffa-style-probe-steering-v1", method=METHOD,
                layer=probe.LAYERS[index], validation_top1=rates,
                validation_ids=[ids[i] for i in validation], source_ids=ids,
                scale=gap, group="semantic", schedule="all", bank=digest(BANK),
                prompt=multiarith.INSTRUCTION, budget=multiarith.BUDGET, plan=digest(probe.PLAN),
                checkpoint=plan["checkpoint"], strengths={s: (-1 if s == "angry" else 1) for s in STYLES})
    freeze(OUT / "settings.json", spec)
    probe.save_tensor(OUT / "direction.pt", vector)
    return spec, vector


def report():
    rows = [json.loads(f.read_text()) for f in sorted((OUT / "scores").glob("*.json"))]
    print(f"Steering: {len(rows)}/150 matched recordings scored.", flush=True)
    for style in STYLES:
        group = [r for r in rows if r["style"] == style]
        if not group:
            continue
        for metric in ("flexible-numeric", "strict-match"):
            a = [r["unsteered"][metric] for r in group]
            b = [r["intervention"][metric] for r in group]
            print(f"{style} {metric} (N={len(group)}): {sum(a)} -> {sum(b)}; "
                  f"{sum(not x and y for x,y in zip(a,b))} rescued, "
                  f"{sum(x and not y for x,y in zip(a,b))} broken.", flush=True)
    report_natural_angry(rows)


def report_natural_angry(rows):
    angry = {r["question_id"]: r["unsteered"] for r in rows if r["style"] == "angry"}
    print("Natural angry comparison on matched questions (counts of passes)")
    for style in ("neutral", "sad"):
        matched = [r for r in rows if r["style"] == style and r["question_id"] in angry]
        if not matched:
            print(f"{style}: awaiting matched angry scores.")
            continue
        for metric in ("flexible-numeric", "strict-match"):
            baseline = {r["question_id"] for r in matched if r["unsteered"][metric]}
            steered = {r["question_id"] for r in matched if r["intervention"][metric]}
            natural = {r["question_id"] for r in matched if angry[r["question_id"]][metric]}
            wins = natural - baseline
            print(f"{style} {metric} (N={len(matched)}): baseline {len(baseline)}, "
                  f"steered {len(steered)}, natural angry {len(natural)}; "
                  f"angry wins/losses vs baseline {len(wins)}/{len(baseline - natural)}; "
                  f"angry wins recovered {len(wins & steered)}/{len(wins)}; "
                  f"steered only {len(steered - natural)}, angry only {len(natural - steered)}.")


def score_case(q, style, bank, texts):
    rows = [dict(question_id=q, response=texts[k]) for k in ("unsteered", "intervention")]
    base, edited = multiarith.score(OUT / "harness", bank, rows)
    write_json(OUT / "scores" / f"{q}-{style}.json",
               dict(question_id=q, style=style, unsteered=base, intervention=edited))


def steer(plan, bank, spec, vector):
    pending = [(q,s) for q in bank for s in STYLES if not (OUT/"scores"/f"{q}-{s}.json").is_file()]
    if not pending:
        return
    print(f"Steering {len(pending)} recordings at L{spec['layer']}.", flush=True)
    with gpu(), torch.inference_mode():
        model = Diffa(multiarith.BUDGET, group="semantic")
        if model.checkpoint != plan["checkpoint"]:
            raise ValueError("Steering checkpoint differs from capture.")
        for q,s in pending:
            audio = probe.OUT / "audio" / "multiarith" / f"{q}-{s}.wav"
            texts = {}
            for arm in ("unsteered", "intervention"):
                path = OUT / "answers" / q / s / f"{arm}.json"
                if not path.is_file():
                    hook = (model.steer(spec["layer"], vector, spec["strengths"][s])
                            if arm == "intervention" else nullcontext())
                    with hook:
                        result = model.generate(audio, spec["prompt"])
                    write_json(path, result)
                texts[arm] = json.loads(path.read_text())["response"]
            score_case(q, s, bank, texts)
            print(f"{q} {s} scored.", flush=True)


def main(action):
    plan = json.loads(probe.PLAN.read_text())
    if action == "summary":
        probe.summary(plan)
        report()
        return
    bank = json.loads(BANK.read_text())
    if list(bank) != random.Random(42).sample(sorted(plan["tasks"]["multiarith"]), 30):
        raise ValueError("Incorrect independent random cohort.")
    with lock(probe.OUT / ".lock"):
        probe.prepare(plan)
        test = multiarith.score(OUT/"harness", {"test":dict(question="One plus one?", answer="2")},
                                [dict(question_id="test", response="#### 2")])[0]
        if not test["flexible-numeric"] or not test["strict-match"]:
            raise ValueError("MultiArith scorer failed the preflight.")
        if action == "prepare":
            return
        torch.set_num_threads(min(4, torch.get_num_threads()))
        probe.capture(plan)
        # Freeze layer, axis and intervention scale before computing target metrics.
        ids, train, axes = probe.fit_source(plan)
        spec, vec = freeze_intervention(plan, ids, train, axes)
        del train
        probe.evaluate_target(plan, axes)
        probe.summary(plan)
        steer(plan, bank, spec, vec)
        report()
        if len(list((OUT/"scores").glob("*.json"))) != 150:
            raise ValueError("Incomplete steering results.")
        write_json(OUT / "complete.json", dict(cases=150))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "summary"])
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    main(parser.parse_args().action)
