"""Strict-pass recovery and preservation under Kimi answer-token steering."""
import argparse
import json
from pathlib import Path

import kimi_ifeval_answer_heldout as held
import kimi_ifeval_layer_sweep as sweep
from kimi_ifeval_audio_regressions import print_summary
from phi4_sweep import job_lock
from run_diffa_spoken_prompt import saved
from winning_diffa_sweeps import digest, freeze

OUT = Path("outputs/kimi-spoken-ifeval-answer-regressions")
CONFIG = OUT / "run_config.json"
LAYERS = range(28)


def strict_scorer(bank):
    held.spoken.official.setup_official()
    evaluator = held.spoken.official.official_scorer()

    def passes(q, response):
        return held.spoken.official.score(bank[q], response, evaluator)["strict"]["prompt"]

    return passes


def prepare():
    import torch

    source = held.spoken.OUTPUT / "run_config.json"
    base = json.loads(source.read_text())
    source_hash = digest(source)
    _, vector_hash = held.fit.source_vector(base)
    config = sweep.OUT / "run_config.json"
    recovery = json.loads(config.read_text())
    receipt = digest(config)
    vector_receipt = json.loads((sweep.OUT / "vector.json").read_text())
    if (recovery["source_sha256"] != source_hash or vector_receipt["sha256"] != vector_hash
            or recovery["layers"] != list(LAYERS) or recovery["strength"] != 1.):
        raise ValueError("Answer recovery sweep and fitted vectors differ")

    ids = json.loads(held.spoken.SPLIT.read_text())["test_ids"]
    natural = saved(held.spoken.OUTPUT, base)
    passes = strict_scorer(base["bank"])
    preserve, rescue = [], []
    for q in ids:
        if passes(q, natural[q, "angry"]["response"]):
            cohort = preserve if passes(q, natural[q, "neutral"]["response"]) else rescue
            cohort.append(q)
    if set(rescue) != set(recovery["ids"]) or not preserve:
        raise ValueError("Saved answer recovery prompts differ from the natural strict scores")

    rescued = {}
    reused_broken = {}
    for layer in LAYERS:
        recovered = {}
        for q in rescue:
            path = sweep.OUT / "steered" / f"{q}-L{layer}.pt"
            row = torch.load(path, map_location="cpu", weights_only=True)
            if (row["question_id"], row["layer"], row["config_sha256"]) != (q, layer, receipt):
                raise ValueError(f"Incompatible answer recovery record: {path}")
            recovered[q] = passes(q, row["response"])
        rescued[str(layer)] = sum(recovered.values())
        if layer in held.LAYERS:
            folder = held.OUT / f"L{layer}"
            plan = held.layer_plan(base, ids, layer, source_hash, vector_hash)
            if json.loads((folder / "run_config.json").read_text()) != plan:
                raise ValueError(f"Incompatible held-out run at {folder}")
            rows = saved(folder, plan)
            label = plan["records"][0]["condition"]
            if len(rows) != len(ids):
                raise ValueError(f"Incomplete held-out run at {folder}")
            if any(passes(q, rows[q, label]["response"]) != recovered[q] for q in rescue):
                raise ValueError(f"L{layer} recovery and held-out strict scores disagree")
            reused_broken[str(layer)] = sum(not passes(q, rows[q, label]["response"]) for q in preserve)

    neutral = {r["question_id"]: r for r in base["records"] if r["condition"] == "neutral"}
    records = []
    for q in preserve:
        for layer in LAYERS:
            if layer not in held.LAYERS:
                label = f"neutral-L{layer}-answer-x1"
                records.append(dict(neutral[q], condition=label, steering=label, answer_steering_layer=layer))
    plan = dict(base, protocol="kimi-ifeval-answer-preservation-v1", group="answer", strength=1.,
                layers=list(LAYERS), bank={q: base["bank"][q] for q in preserve}, records=records,
                source_sha256=source_hash, vector_sha256=vector_hash, split_sha256=digest(held.spoken.SPLIT),
                recovery_config_sha256=receipt, recovery_ids=rescue, preserved_ids=preserve,
                strict_recovered=rescued, reused_broken=reused_broken)
    freeze(CONFIG, plan)
    print(f"{len(preserve)} both-pass prompts, {len(rescue)} recovery prompts, "
          f"{len(records)} new answer-steered generations. L15 and L27 reused.", flush=True)


def summary(plan):
    rows = saved(OUT, plan)
    counts = {layer: [0, 0] for layer in LAYERS}
    for layer, broken in plan["reused_broken"].items():
        counts[int(layer)] = [len(plan["preserved_ids"]), broken]
    if rows:
        passes = strict_scorer(plan["bank"])
        for (q, _), row in rows.items():
            count = counts[row["answer_steering_layer"]]
            count[0] += 1
            count[1] += not passes(q, row["response"])
    print_summary(plan, len(rows), counts, "L15 and L27")


def run(plan):
    vector, vector_hash = held.fit.source_vector(plan)
    if vector_hash != plan["vector_sha256"]:
        raise ValueError("Answer vectors changed after preparation")

    def guard(model, record):
        layer = record["answer_steering_layer"]
        return held.fit.kimi.steer_layer(held.fit.kimi.decoder_layers(model)[layer], vector[layer],
                                         strength=plan["strength"], group="answer")

    held.spoken.generate(plan, OUT, response_guard=guard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    action = parser.parse_args().action
    if action == "summary":
        if CONFIG.is_file():
            summary(json.loads(CONFIG.read_text()))
        else:
            print("Awaiting Kimi answer regression preparation.")
        return
    with job_lock(OUT):
        if action == "prepare":
            prepare()
        else:
            run(json.loads(CONFIG.read_text()))


if __name__ == "__main__":
    main()
