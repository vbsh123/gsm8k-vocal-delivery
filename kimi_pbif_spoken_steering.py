"""Fit angry-minus-neutral answer vectors on spoken PBIF and steer held-out neutral requests."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

import kimi_pbif_answer_transfer as transfer
from kimi_pbif_answer_transfer import fit, spoken
from pbif_steering import split_requests
from phi4_sweep import job_lock
from run_diffa_spoken_prompt import saved
from winning_diffa_sweeps import digest, freeze

OUT = Path("outputs/kimi-pbif-spoken-angry-answer-x1")
PROTOCOL = "kimi-spoken-pbif-within-task-answer-x1-v1"


def inputs():
    from evaluate_kimi_audio import MODEL, REVISION, SOURCE_REVISION, TOKENIZER_MODEL, TOKENIZER_REVISION

    config = spoken.OUTPUT/"run_config.json"
    base = json.loads(config.read_text())
    expected = dict(protocol="kimi-pbif-spoken-v1", model=MODEL, revision=REVISION,
                    source_revision=SOURCE_REVISION, tokenizer_model=TOKENIZER_MODEL,
                    tokenizer_revision=TOKENIZER_REVISION, data_revision=spoken.pbif.HF_REV,
                    scorer_revision=spoken.pbif.CODE_REV, seed=42, prompt=fit.spoken.official.PROMPT,
                    params=dict(fit.kimi.PARAMS, max_new_tokens=1024))
    if any(base.get(k) != v for k,v in expected.items()):
        raise ValueError("Unexpected spoken PBIF model, prompt, verifier or generation settings")
    collection, held = split_requests(base["bank"])
    controls = saved(spoken.OUTPUT, base)
    keys = {(q, f"{order}/{style}") for q in base["bank"] for order in spoken.pbif.ORDERS for style in fit.STYLES}
    if controls.keys() != keys or len(base["records"]) != len(keys):
        raise ValueError("Expected 792 completed natural neutral/angry controls")
    for r in base["records"]:
        if (r["condition"] != f"{r['order']}/{r['style']}" or r["voice"] != "en-US-JennyNeural"
                or r["spoken_prompt"] != base["bank"][r["question_id"]]["prompts"][r["order"]]):
            raise ValueError("Incompatible spoken PBIF recording labels or content")
    plan = dict(protocol=PROTOCOL, source_sha256=digest(config), collection_ids=collection, test_ids=held,
                layers=list(fit.kimi.LAYERS), evaluation_layers=list(transfer.LAYERS), group="answer",
                sign="angry minus neutral", strength=1., pooling="Mean last-position activation over all native "
                "prediction forwards per response, equal weight per order and request.")
    return base, controls, plan


def capture_path(r):
    return OUT/"captures"/f"{r['question_id']}-{r['order']}-{r['style']}.pt"


def training_rows(base, plan):
    ids = set(plan["collection_ids"])
    return [r for r in base["records"] if r["question_id"] in ids]


def vector_file():
    return OUT/"style-vectors.pt"


def read_tensor(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def collect(base, plan):
    records = training_rows(base, plan)
    (OUT/"captures").mkdir(exist_ok=True)
    pending = [r for r in records if not capture_path(r).exists()]
    receipt = digest(OUT/"run_config.json")
    if pending:
        with fit.gpu_queue(), torch.inference_mode():
            model = fit.kimi.load_model(Path("external/Kimi-Audio"))
            layers = fit.kimi.decoder_layers(model)
            capture_plan = dict(base, records=records, layers=plan["layers"])
            with spoken.long_audio_guard(model, capture_plan):
                for i,r in enumerate(pending, len(records)-len(pending)+1):
                    if digest(r["audio_file"]) != r["audio_sha256"]:
                        raise ValueError(f"Changed recording: {r['audio_file']}")
                    result = fit.capture(model, layers, r, capture_plan)
                    fit.kimi.atomic_save(capture_path(r), dict(result, config_sha256=receipt,
                                         question_id=r["question_id"], condition=r["condition"]))
                    print(f"Fit capture {i}/{len(records)} {r['question_id']} {r['condition']}", flush=True)
    total = torch.zeros((len(plan["layers"]), 3584), dtype=torch.float64)
    for r in records:
        obj = read_tensor(capture_path(r))
        means = obj["answer_means"]
        if ((obj["question_id"], obj["condition"], obj["config_sha256"]) !=
                (r["question_id"], r["condition"], receipt) or means.shape != total.shape or not means.isfinite().all()):
            raise ValueError(f"Invalid cached capture: {capture_path(r)}")
        total.add_(means, alpha=1 if r["style"] == "angry" else -1)
    vector = (total / (len(records)//2)).float()
    if vector_file().is_file():
        previous = read_tensor(vector_file())
        if previous["config_sha256"] != receipt or not torch.equal(previous["vector"], vector):
            raise ValueError("Saved vector differs from PBIF fit")
    else:
        fit.kimi.atomic_save(vector_file(), dict(plan, vector=vector, config_sha256=receipt))


def evaluate(base, plan, layer):
    obj = read_tensor(vector_file())
    if obj["config_sha256"] != digest(OUT/"run_config.json"):
        raise ValueError("Vector and PBIF fit receipts differ")
    ids = set(plan["test_ids"])
    held = dict(base, bank={q:base["bank"][q] for q in plan["test_ids"]},
                records=[r for r in base["records"] if r["question_id"] in ids],
                collection_ids=plan["collection_ids"], test_ids=plan["test_ids"])
    transfer.run_layer(held, layer, obj["vector"][layer], digest(vector_file()), OUT/f"L{layer}", protocol=PROTOCOL)


def summary(base, controls, plan):
    records = training_rows(base, plan)
    print(f"Spoken PBIF fit: {sum(capture_path(r).is_file() for r in records)}/{len(records)} natural captures.")
    held_bank = {q:base["bank"][q] for q in plan["test_ids"]}
    for layer in plan["evaluation_layers"]:
        folder = OUT/f"L{layer}"
        config = folder/"run_config.json"
        if not config.exists():
            print(f"L{layer}: awaiting 198 held-out neutral generations.")
            continue
        evaluation = json.loads(config.read_text())
        if evaluation["baseline_sha256"] != plan["source_sha256"] or evaluation["vector_sha256"] != digest(vector_file()):
            raise ValueError("Evaluation and PBIF fit inputs differ")
        rows = saved(folder, evaluation)
        combined = dict(rows)
        for (q,_), row in rows.items():
            for style in fit.STYLES:
                key = q, f"{row['order']}/{style}"
                combined[key] = controls[key]
        label = f"neutral-L{layer}-answer-x1"
        print(f"L{layer}: {len(rows)}/{len(evaluation['records'])} steered neutral responses.", flush=True)
        if rows:
            report_plan = dict(bank=held_bank, records=[None]*(len(held_bank)*6))
            spoken.pbif.report(folder, report_plan, combined, spoken.pbif.registry(spoken.source_cache()), (*fit.STYLES,label))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "collect", "summary"))
    parser.add_argument("--layer", type=int, choices=transfer.LAYERS)
    args = parser.parse_args()
    if args.action == "run" and args.layer is None:
        # The capture process must release its GPU context before the evaluation workers queue.
        with job_lock(OUT/"queue"):
            subprocess.run([sys.executable, "-u", __file__, "collect"], check=True)
            fit.run_layer_workers(__file__, transfer.LAYERS)
        return
    base, controls, plan = inputs()
    config = OUT/"run_config.json"
    if args.action == "summary":
        if config.exists() and json.loads(config.read_text()) != plan:
            raise ValueError("Summary and fit configurations differ")
        summary(base, controls, plan)
        return
    with job_lock(OUT):
        freeze(config, plan)
        if args.action == "collect":
            collect(base, plan)
        elif args.action == "run":
            evaluate(base, plan, args.layer)
        else:
            print(f"Ready: {len(plan['collection_ids'])} fitting and {len(plan['test_ids'])} held-out requests.")


if __name__ == "__main__":
    main()
