"""Preservation of natural strict passes under Kimi prefill audio steering."""
import argparse
import json
from pathlib import Path

import kimi_ifeval_audio_heldout as held
from phi4_sweep import job_lock
from run_diffa_spoken_prompt import saved
from winning_diffa_sweeps import digest, freeze

OUT = Path("outputs/kimi-spoken-ifeval-audio-regressions")
CONFIG = OUT / "run_config.json"
LAYERS = range(28)


def evaluator():
    held.spoken.official.setup_official()
    return held.spoken.official.official_scorer()


def prepare():
    base, previous = held.prepare_plan()
    if json.loads((held.OUT/"run_config.json").read_text()) != previous:
        raise ValueError("L6 held-out plan changed")
    natural = saved(held.spoken.OUTPUT, base)
    l6 = saved(held.OUT, previous)
    bank = previous["bank"]
    if len(l6) != len(bank):
        raise ValueError("Expected the completed L6 evaluation")
    scorer = evaluator()

    def passes(q, response):
        return held.spoken.official.score(bank[q], response, scorer)["strict"]["prompt"]

    preserve, recover = [], []
    l6_broken = 0
    for q in bank:
        if passes(q, natural[q,"angry"]["response"]):
            if passes(q, natural[q,"neutral"]["response"]):
                preserve.append(q)
                l6_broken += not passes(q, l6[q,held.LABEL]["response"])
            else:
                recover.append(q)
    if set(recover) != set(previous["selection_ids"]) or not preserve:
        raise ValueError("Natural scores do not reproduce the recovery and preservation cohorts")
    gains = {}
    for layer in LAYERS:
        rescued = 0
        for q in recover:
            path = held.audio.OUT/"steered"/f"{q}-L{layer}.json"
            row = json.loads(path.read_text())
            if (row["layer"], row["question_id"]) != (layer, q):
                raise ValueError(f"Incompatible recovery record: {path}")
            rescued += passes(q, row["response"])
        gains[str(layer)] = rescued
    if sum(passes(q, l6[q,held.LABEL]["response"]) for q in recover) != gains[str(held.LAYER)]:
        raise ValueError("L6 sweep and held-out recovery counts disagree")
    neutral = {r["question_id"]:r for r in previous["records"]}
    plan = dict(previous, protocol="kimi-ifeval-audio-preservation-v1", layers=list(LAYERS),
                preserved_ids=preserve, recovery_ids=recover, strict_recovered=gains,
                l6_broken=l6_broken, bank={q:bank[q] for q in preserve},
                heldout_sha256=digest(held.OUT/"deliveries.jsonl"),
                records=[dict(neutral[q], condition=f"neutral-L{i}-audio-x1", steering=f"neutral-L{i}-audio-x1",
                              audio_steering_layer=i) for q in preserve for i in LAYERS if i != held.LAYER])
    del plan["layer"]
    freeze(CONFIG, plan)
    print(f"{len(preserve)} both-pass prompts, {len(recover)} recovery prompts, "
          f"{len(plan['records'])} new generations. L6 reused: {l6_broken} strict passes broken.", flush=True)


def summary(plan):
    rows = saved(OUT, plan)
    scorer = evaluator() if rows else None
    counts = {i:[0,0] for i in LAYERS}
    counts[held.LAYER] = [len(plan["preserved_ids"]), plan["l6_broken"]]
    for (q,_), row in rows.items():
        i = row["audio_steering_layer"]
        ok = held.spoken.official.score(plan["bank"][q], row["response"], scorer)["strict"]["prompt"]
        counts[i][0] += 1
        counts[i][1] += not ok
    print_summary(plan, len(rows), counts, "L6")


def print_summary(plan, generated, counts, reused):
    total = len(plan["preserved_ids"])
    print(f"{generated}/{len(plan['records'])} new generations; {reused} reused. Strict prompt scoring.")
    print(f"Layer  Rescued/{len(plan['recovery_ids'])}   Checked/{total}   Kept   Broken   Net on angry passes")
    for i, (checked, broken) in counts.items():
        rescued = plan["strict_recovered"][str(i)]
        net = f"{rescued-broken:+d}" if checked == total else "pending"
        print(f"L{i:02}    {rescued:7}    {checked:8}   {checked-broken:4}   {broken:6}   {net}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","run","summary"))
    action = parser.parse_args().action
    if action == "summary":
        if CONFIG.exists():
            summary(json.loads(CONFIG.read_text()))
        else:
            print("Awaiting Kimi audio regression preparation.")
        return
    with job_lock(OUT):
        if action == "prepare":
            prepare()
        else:
            plan = json.loads(CONFIG.read_text())
            if digest(held.audio.OUT/"style-vectors.pt") != plan["vector_sha256"]:
                raise ValueError("Audio vectors changed after preparation.")
            vector = held.audio_vectors(plan)
            held.spoken.generate(plan, OUT, response_guard=held.audio_guard(vector, None))


if __name__ == "__main__":
    main()
