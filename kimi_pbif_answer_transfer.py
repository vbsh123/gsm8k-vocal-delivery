"""Transfer the two frozen Kimi IFEval answer directions to neutral spoken PBIF."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import kimi_ifeval_collect as fit
import kimi_pbif_spoken as spoken
from phi4_sweep import job_lock
from run_diffa_spoken_prompt import saved
from winning_diffa_sweeps import digest, freeze

LAYERS = (15, 27)
OUT = Path("outputs/kimi-pbif-spoken-ifeval-answer-x1")


def run_layer(base, layer, direction, vector_hash, folder, *, protocol="kimi-ifeval-to-spoken-pbif-answer-x1-v1"):
    label = f"neutral-L{layer}-answer-x1"
    records = [dict(r, condition=f"{r['order']}/{label}", steering=label)
               for r in base["records"] if r["style"] == "neutral"]
    plan = dict(base, protocol=protocol, records=records,
                baseline_sha256=digest(spoken.OUTPUT/"run_config.json"), vector_sha256=vector_hash,
                layer=layer, strength=1.0)
    freeze(folder/"run_config.json", plan)

    @contextmanager
    def guard(model, plan):
        with spoken.long_audio_guard(model, plan), fit.kimi.steer_layer(
                fit.kimi.decoder_layers(model)[layer], direction):
            yield

    fit.spoken.generate(plan, folder, input_guard=guard)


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
    action = args.action
    base = json.loads((spoken.OUTPUT/"run_config.json").read_text())
    controls = saved(spoken.OUTPUT, base)
    expected = {(q, f"{o}/{s}") for q in base["bank"] for o in spoken.pbif.ORDERS for s in fit.STYLES}
    if len(base["bank"]) != 198 or controls.keys() != expected:
        raise ValueError("Expected complete spoken PBIF neutral/angry controls for 198 requests.")
    if action == "run":
        vector, checksum = fit.source_vector(base)
        folder = OUT/f"L{args.layer}"
        with job_lock(folder):
            run_layer(base, args.layer, vector[args.layer], checksum, folder)
        return
    verifier = spoken.pbif.registry(spoken.source_cache())
    for layer in LAYERS:
        folder = OUT/f"L{layer}"
        cfg = folder/"run_config.json"
        if not cfg.is_file():
            print(f"L{layer}: awaiting preparation")
            continue
        plan = json.loads(cfg.read_text())
        if plan["baseline_sha256"] != digest(spoken.OUTPUT/"run_config.json"):
            raise ValueError("Spoken PBIF baseline has changed.")
        responses = saved(folder, plan)
        combined = dict(responses)
        for q, key in responses:
            order = responses[q,key]["order"]
            for style in fit.STYLES:
                condition = f"{order}/{style}"
                combined[q,condition] = controls[q,condition]
        print(f"L{layer}: {len(responses)}/{len(plan['records'])} transfer responses", flush=True)
        spoken.pbif.report(folder, dict(base, records=base["records"]+plan["records"]),
                           combined, verifier, (*fit.STYLES, f"neutral-L{layer}-answer-x1"))


if __name__ == "__main__":
    main()
