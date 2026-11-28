"""Prefill-only audio-position ×1 steering on the original Kimi IFEval recovery split."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import kimi_ifeval_layer_sweep as sweep
from evaluate_kimi_audio import messages
from phi4_queued_workers import gpu_queue
from phi4_sweep import job_lock
from winning_diffa_sweeps import atomic_text, digest, freeze

fit = sweep.fit
kimi = sweep.kimi
OUT = Path("outputs/kimi-spoken-ifeval-audio-recovery-layers")


@contextmanager
def audio_mask(model):
    state = {}
    original = model.alm.forward

    def forward(*args, **kwargs):
        mask = kwargs["is_continuous_mask"]
        if not state:
            if mask is None or not mask.any() or mask[:, -1].any():
                raise ValueError("Expected native audio slots before the answer prediction position.")
        elif mask is not None:
            raise ValueError("Unexpected audio mask during cached decoding.")
        state["mask"] = mask
        return original(*args, **kwargs)

    with patch.object(model.alm, "forward", forward):
        yield state
        if not state:
            raise ValueError("No native prompt forward observed.")


def direction(model, layers, plan):
    import torch
    captures = OUT/"fit"
    captures.mkdir(exist_ok=True)
    total = torch.zeros(len(layers), model.alm.config.hidden_size, dtype=torch.float64)
    records = {(r["question_id"], r["condition"]): r for r in plan["records"]}
    for i, q in enumerate(plan["collection_ids"], 1):
        path = captures/f"{q}.pt"
        if not path.is_file():
            values = {}
            for style in fit.STYLES:
                r = records[q,style]
                if digest(r["audio_file"]) != r["audio_sha256"]:
                    raise ValueError(f"Fitting recording changed for {q}/{style}")
                kimi.seed()
                with audio_mask(model) as state, kimi.capture_audio_means(layers, state) as means:
                    model.generate(messages(Path(r["audio_file"]), plan["prompt"]),
                                   **dict(plan["params"], max_new_tokens=1))
                values[style] = kimi.finish_audio(means, len(layers))
            kimi.atomic_save(path, values["angry"] - values["neutral"])
            print(f"Audio fit {i}/{len(plan['collection_ids'])}: {q}", flush=True)
        delta = torch.load(path, weights_only=True, map_location="cpu")
        if delta.shape != total.shape or not delta.isfinite().all():
            raise ValueError(f"Invalid audio fit at {path}")
        total += delta
    vector = (total / len(plan["collection_ids"])).float()
    kimi.atomic_save(OUT/"style-vectors.pt", dict(mean_differences={"angry": vector},
                     collection_ids=plan["collection_ids"], layers=plan["layers"], group="audio",
                     config_sha256=digest(OUT/"run_config.json")))
    return vector


def run():
    import torch
    source = sweep.OUT/"run_config.json"
    plan_hash = digest(source)
    fit_config = fit.OUTPUT/"run_config.json"
    plan = json.loads(source.read_text())
    fitting = json.loads(fit_config.read_text())
    if (digest(fit_config) != plan["fit_config_sha256"]
            or set(plan["ids"]).intersection(fitting["collection_ids"])
            or plan["layers"] != fitting["layers"]):
        raise ValueError("Recovery cohort or fitting split differs from the answer sweep.")
    freeze(OUT/"run_config.json", dict(protocol="kimi-ifeval-prefill-audio-x1-v1",
           fitting_sha256=digest(fit_config), recovery_sha256=digest(source),
           ids=plan["ids"], layers=plan["layers"], collection_ids=fitting["collection_ids"]))
    outputs = OUT/"steered"
    outputs.mkdir(exist_ok=True)
    records = {r["question_id"]: r for r in plan["records"] if r["condition"] == "neutral"}
    pending = [(q,l) for q in plan["ids"] for l in plan["layers"] if not (outputs/f"{q}-L{l}.json").exists()]
    if not pending:
        return
    with gpu_queue(), torch.inference_mode():
        model = kimi.load_model(Path("external/Kimi-Audio"))
        layers = kimi.decoder_layers(model)
        vector = direction(model, layers, fitting)
        for q in plan["ids"]:
            trials = [layer for question, layer in pending if question == q]
            if not trials:
                continue
            r = records[q]
            if digest(r["audio_file"]) != r["audio_sha256"]:
                raise ValueError(f"Neutral recording changed for {q}")
            baseline = {}
            for style in fit.STYLES:
                replay = torch.load(sweep.OUT/"natural"/f"{q}-{style}.pt", weights_only=True, map_location="cpu")
                if (replay["config_sha256"], replay["question_id"], replay["style"]) != (plan_hash, q, style):
                    raise ValueError(f"Invalid saved natural replay for {q}/{style}")
                baseline[style] = replay
            for layer in trials:
                with audio_mask(model) as state, kimi.steer_layer(layers[layer], vector[layer],
                                                                 group="audio", audio_state=state):
                    trial = fit.capture(model, layers, r, plan)
                old = baseline["angry"]["answer_means"][-1] - baseline["neutral"]["answer_means"][-1]
                moved = trial["answer_means"][-1] - baseline["neutral"]["answer_means"][-1]
                record = dict(question_id=q, layer=layer, response=trial["response"],
                              matches_neutral=trial["response"] == baseline["neutral"]["response"],
                              original_gap=old.norm().item(), remaining_gap=(old-moved).norm().item())
                atomic_text(outputs/f"{q}-L{layer}.json", json.dumps(record)+"\n")
                print(f"{q} audio L{layer:02} ×1: {trial['forwards']} forwards", flush=True)


def summary():
    from statistics import mean
    config = OUT/"run_config.json"
    if not config.is_file():
        print("Awaiting audio sweep preparation.")
        return
    plan = json.loads(config.read_text())
    base = sweep.OUT/"run_config.json"
    if digest(base) != plan["recovery_sha256"]:
        raise ValueError("Recovery config changed.")
    bank = json.loads(base.read_text())["bank"]
    print(f"Audio fit: {len(list((OUT/'fit').glob('*.pt')))}/{len(plan['collection_ids'])} pairs.")
    if not any((OUT/"steered").glob("*.json")):
        return
    sweep.spoken.official.setup_official()
    scorer = sweep.spoken.official.official_scorer()
    print("Layer  Trials  Strict  Loose  Text changed vs neutral  Mean L27 gap before / after")
    for layer in plan["layers"]:
        paths = [OUT/"steered"/f"{q}-L{layer}.json" for q in plan["ids"]]
        rows = [json.loads(path.read_text()) for path in paths if path.is_file()]
        if rows:
            scores = [sweep.spoken.official.score(bank[r["question_id"]],r["response"],scorer) for r in rows]
            print(f"L{layer:02} {len(rows):8} {sum(s['strict']['prompt'] for s in scores):7} "
                  f"{sum(s['loose']['prompt'] for s in scores):6} "
                  f"{sum(not r['matches_neutral'] for r in rows):23} "
                  f"{mean(r['original_gap'] for r in rows):11.2f} / {mean(r['remaining_gap'] for r in rows):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run","summary"))
    if parser.parse_args().action == "summary":
        summary()
    else:
        with job_lock(OUT):
            run()
