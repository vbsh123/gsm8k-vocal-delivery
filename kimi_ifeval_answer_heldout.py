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


def layer_plan(base, ids, layer, source_hash, vector_hash, *, group="answer", strength=1., schedule="all"):
    records = {r["question_id"]:r for r in base["records"] if r["condition"] == "neutral"}
    label = f"neutral-L{layer}-{group}-x{strength:g}"
    suffix = "" if schedule == "all" else f"-{schedule}"
    label += suffix
    plan = dict(base, protocol=f"kimi-spoken-ifeval-heldout-{group}-x{strength:g}{suffix}-v1",
                bank={q:base["bank"][q] for q in ids},
                records=[dict(records[q], condition=label, steering=label) for q in ids],
                source_sha256=source_hash, split_sha256=digest(spoken.SPLIT),
                vector_sha256=vector_hash, layer=layer, group=group, strength=strength)
    if schedule != "all":
        plan["prediction_schedule"] = schedule
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run","summary"))
    parser.add_argument("--layer", type=int, choices=LAYERS, help="Run a single layer in this worker.")
    parser.add_argument("--strength", type=float, choices=(.5, 1., 1.5), default=1.)
    parser.add_argument("--brief", action="store_true", help="Print only strict and loose prompt changes versus neutral.")
    parser.add_argument("--schedule", choices=("all", "first", "every-third"), default="all",
                        help="Answer predictions to edit, counting prefill as prediction 1.")
    args = parser.parse_args()
    if args.schedule != "all" and args.layer is None:
        parser.error("Scheduled steering requires an explicit --layer")
    if args.strength != 1. and args.layer is None:
        parser.error("--strength requires an explicit --layer")
    if args.brief and args.action != "summary":
        parser.error("--brief applies only to summary")
    if args.action == "run" and args.layer is None:
        fit.run_layer_workers(__file__, LAYERS)
        return
    run = args.action == "run"
    layers = (args.layer,) if args.layer is not None else LAYERS
    root = OUT if args.strength == 1. else OUT.with_name(f"kimi-spoken-ifeval-answer-heldout-x{args.strength:g}")
    suffix = "" if args.schedule == "all" else f"-{args.schedule}"
    root = root.with_name(root.name + suffix)
    if not run and not any((root/f"L{layer}"/"run_config.json").is_file() for layer in layers):
        print(f"Awaiting answer steering ×{args.strength:g} ({args.schedule}) for layers {layers}.")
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

    with job_lock(root) if run else nullcontext():
        if run:
            fitted = json.loads((fit.OUTPUT/"run_config.json").read_text())
            if fitted["source_sha256"] != source_hash:
                raise ValueError("Answer vectors were fitted using a different natural run")
            vector, vector_hash = fit.source_vector(base)
        else:
            spoken.official.setup_official()
            scorer = spoken.official.official_scorer()
            vector_hash = digest(fit.OUTPUT/"style-vectors.pt")
        for layer in layers:
            folder = root/f"L{layer}"
            config = folder/"run_config.json"
            plan = layer_plan(base, ids, layer, source_hash, vector_hash, strength=args.strength, schedule=args.schedule)
            if run:
                freeze(config, plan)
                def guard(model, record):
                    return fit.kimi.steer_layer(fit.kimi.decoder_layers(model)[layer], vector[layer],
                                                strength=plan["strength"], schedule=args.schedule)
                # Each response starts at prediction 1, including after resuming a partial run.
                spoken.generate(plan, folder, response_guard=guard)
            elif config.is_file():
                if json.loads(config.read_text()) != plan:
                    raise ValueError(f"Incompatible L{layer} held-out configuration")
                rows = saved(folder, plan)
                print(f"L{layer} ×{args.strength:g} ({args.schedule}): {len(rows)}/254 steered neutral responses.")
                if rows and args.brief:
                    from rescore_audio_steering import paired
                    pairs = {"strict": [], "loose": []}
                    for (q, _), row in rows.items():
                        neutral = spoken.official.score(plan["bank"][q], controls[q, "neutral"]["response"], scorer)
                        steered = spoken.official.score(plan["bank"][q], row["response"], scorer)
                        for mode in pairs:
                            pairs[mode].append((neutral[mode]["prompt"], steered[mode]["prompt"]))
                    for mode, values in pairs.items():
                        result = paired(values)
                        print(f"  {mode}: {result['baseline_correct']} → {result['steered_correct']}, "
                              f"{result['wins']} rescued / {result['losses']} broken, "
                              f"{result['gain_pp']:+.2f} pp, exact p={result['mcnemar_exact_p']:.4g}")
                elif rows:
                    spoken.report(plan, scorer, folder, styles=("neutral",plan["records"][0]["condition"],"angry"),
                                  label=f"Kimi spoken IFEval L{layer} ×{args.strength:g} ({args.schedule}) held-out", controls=controls)
            else:
                print(f"L{layer}: awaiting preparation")


if __name__ == "__main__":
    main()
