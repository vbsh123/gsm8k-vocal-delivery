"""Evaluate frozen L15 and L27 answer steering on the full Kimi spoken IFEval held-out half."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import kimi_ifeval_collect as fit
from phi4_sweep import job_lock
from run_diffa_spoken_prompt import saved
from winning_diffa_sweeps import digest, freeze

LAYERS = (15, 27)
spoken = fit.spoken
OUT = Path("outputs/kimi-spoken-ifeval-answer-heldout-x1")


def layer_plan(base, ids, layer, source_hash, vector_hash, *, group="answer"):
    records = {r["question_id"]:r for r in base["records"] if r["condition"] == "neutral"}
    label = f"neutral-L{layer}-{group}-x1"
    return dict(base, protocol=f"kimi-spoken-ifeval-heldout-{group}-x1-v1",
                bank={q:base["bank"][q] for q in ids},
                records=[dict(records[q], condition=label, steering=label) for q in ids],
                source_sha256=source_hash, split_sha256=digest(spoken.SPLIT),
                vector_sha256=vector_hash, layer=layer, group=group, strength=1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run","summary"))
    parser.add_argument("--layer", type=int, choices=LAYERS, help="Run a single layer in this worker.")
    args = parser.parse_args()
    if args.action == "run" and args.layer is None:
        fit.run_layer_workers(__file__, LAYERS)
        return
    if args.action == "summary" and args.layer is not None:
        parser.error("--layer applies only to run")
    run = args.action == "run"
    if not run and not any((OUT/f"L{l}"/"run_config.json").is_file() for l in LAYERS):
        print("Awaiting preparation. L15 and L27 each have 254 held-out spoken IFEval prompts.")
        return
    source = spoken.OUTPUT/"run_config.json"
    base = json.loads(source.read_text())
    source_hash = digest(source)
    split = json.loads(spoken.SPLIT.read_text())
    ids = split["test_ids"]
    if (len(ids) != 254 or len(split["collection_ids"]) != 254
            or len(set(ids + split["collection_ids"])) != 508
            or set(ids + split["collection_ids"]) != set(base["bank"])
            or split["official_revision"] != base["official_revision"]):
        raise ValueError("Expected the original spoken IFEval split")
    controls = saved(spoken.OUTPUT, base)
    controls = {(q,s):controls[q,s] for q in ids for s in fit.STYLES}

    with job_lock(OUT) if run else nullcontext():
        if run:
            fitted = json.loads((fit.OUTPUT/"run_config.json").read_text())
            if fitted["source_sha256"] != source_hash:
                raise ValueError("Answer vectors were fitted using a different natural run")
            vector, vector_hash = fit.source_vector(base)
        else:
            spoken.official.setup_official()
            scorer = spoken.official.official_scorer()
            vector_hash = digest(fit.OUTPUT/"style-vectors.pt")
        for layer in ((args.layer,) if run else LAYERS):
            folder = OUT/f"L{layer}"
            config = folder/"run_config.json"
            plan = layer_plan(base, ids, layer, source_hash, vector_hash)
            if run:
                freeze(config, plan)
                def guard(model, settings):
                    return fit.kimi.steer_layer(fit.kimi.decoder_layers(model)[settings["layer"]],
                                                vector[settings["layer"]])
                spoken.generate(plan, folder, input_guard=guard)
            elif config.is_file():
                if json.loads(config.read_text()) != plan:
                    raise ValueError(f"Incompatible L{layer} held-out configuration")
                rows = saved(folder, plan)
                print(f"L{layer}: {len(rows)}/254 steered neutral responses.")
                if rows:
                    spoken.report(plan, scorer, folder, styles=("neutral",plan["records"][0]["condition"],"angry"),
                                  label=f"Kimi spoken IFEval L{layer} held-out", controls=controls)
            else:
                print(f"L{layer}: awaiting preparation")


if __name__ == "__main__":
    main()
