"""Apply the frozen Kimi L6 angry audio vector to neutral spoken IFEval prompts."""
import argparse
from contextlib import contextmanager, nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path

import kimi_ifeval_audio_sweep as audio
from kimi_ifeval_answer_heldout import layer_plan
from phi4_sweep import job_lock
from rescore_audio_steering import paired
from run_diffa_spoken_prompt import saved
from winning_diffa_sweeps import atomic_text, digest, freeze

OUT = Path("outputs/kimi-spoken-ifeval-audio-heldout-L6-x1")
LAYER = 6
LABEL = "neutral-L6-audio-x1"
spoken = audio.sweep.spoken


def prepare_plan():
    source = spoken.OUTPUT / "run_config.json"
    base = json.loads(source.read_text())
    split = json.loads(spoken.SPLIT.read_text())
    train, test = split["collection_ids"], split["test_ids"]
    fit_path = audio.fit.OUTPUT / "run_config.json"
    fit = json.loads(fit_path.read_text())
    config = audio.OUT / "run_config.json"
    sweep = json.loads(config.read_text())
    selection = set(sweep["ids"])
    if (len(train) != 254 or len(test) != 254 or len(set(train + test)) != 508
            or set(base["bank"]) != set(train + test) or fit["source_sha256"] != digest(source)
            or fit["split_sha256"] != digest(spoken.SPLIT) or fit["test_ids"] != test
            or sweep["collection_ids"] != train or fit["collection_ids"] != train
            or sweep["fitting_sha256"] != digest(fit_path)
            or sweep["recovery_sha256"] != digest(audio.sweep.OUT / "run_config.json")
            or not selection <= set(test) or not selection):
        raise ValueError("The audio fit, recovery sweep and held-out split must match the original run.")
    vector_path = audio.OUT / "style-vectors.pt"
    plan = layer_plan(base, test, LAYER, digest(source), digest(vector_path), group="audio")
    plan.update(audio_config_sha256=digest(config), selection_ids=sorted(selection))
    return base, plan


def audio_vectors(plan):
    import torch
    artifact = torch.load(audio.OUT / "style-vectors.pt", map_location="cpu", weights_only=True)
    vector = artifact["mean_differences"]["angry"]
    split = json.loads(spoken.SPLIT.read_text())
    if (artifact["group"] != "audio" or artifact["config_sha256"] != plan["audio_config_sha256"]
            or artifact["collection_ids"] != split["collection_ids"] or artifact["layers"] != list(range(28))
            or vector.shape != (28, 3584) or not vector.isfinite().all()):
        raise ValueError("Incompatible prefill audio vector.")

    return vector


def audio_guard(vector, default_layer):
    @contextmanager
    def guard(model, record):
        layer = record.get("audio_steering_layer", default_layer)
        with audio.audio_mask(model) as state, audio.kimi.steer_layer(
            audio.kimi.decoder_layers(model)[layer], vector[layer], group="audio", audio_state=state
        ):
            yield
    return guard


def run(plan):
    vector = audio_vectors(plan)

    freeze(OUT / "run_config.json", plan)
    spoken.generate(plan, OUT, response_guard=audio_guard(vector, LAYER))


def summary(base, plan, *, brief=False):
    if json.loads((OUT / "run_config.json").read_text()) != plan:
        raise ValueError("Held-out configuration differs from the frozen run.")
    controls = {k:r for k,r in saved(spoken.OUTPUT, base).items()
                if k[0] in plan["bank"] and k[1] in ("neutral", "angry")}
    if len(controls) != 2 * len(plan["bank"]):
        raise ValueError("Missing held-out natural controls.")
    spoken.official.setup_official()
    if brief:
        print("Kimi spoken IFEval · L6 audio ×1 vs unsteered neutral")
    with redirect_stdout(StringIO()) if brief else nullcontext():
        scores = spoken.report(plan, spoken.official.official_scorer(), OUT, styles=("neutral", LABEL, "angry"),
                               controls=controls, label="Kimi spoken IFEval L6 audio ×1")
    if not scores:
        if brief:
            print(f"0/{len(plan['bank'])} steered responses.")
        return
    selected = set(plan["selection_ids"])
    results = {}
    for cohort, ids in (("all held-out", set(plan["bank"])),
                        ("outside layer selection", set(plan["bank"]) - selected)):
        matched = sorted(q for q in ids if (q, LABEL) in scores)
        results[cohort] = {}
        for mode in ("strict", "loose"):
            if not matched:
                continue
            stats = paired([(scores[q,"neutral"][mode]["prompt"], scores[q,LABEL][mode]["prompt"])
                            for q in matched])
            results[cohort][mode] = stats
            print(f"{cohort} {mode} ({len(matched)}/{len(ids)}): {stats['baseline_correct']} → {stats['steered_correct']} passes, "
                  f"{stats['wins']} rescued, "
                  f"{stats['losses']} broken, {stats['gain_pp']:+.2f} pp, exact p={stats['mcnemar_exact_p']:.4g}")
    atomic_text(OUT / "paired-cohorts.json", json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary", "brief"))
    action = parser.parse_args().action
    if action == "run":
        with job_lock(OUT):
            _, plan = prepare_plan()
            run(plan)
    elif (OUT / "run_config.json").exists():
        summary(*prepare_plan(), brief=action == "brief")
    else:
        print("Awaiting L6 audio steering on 254 held-out spoken IFEval prompts.")
