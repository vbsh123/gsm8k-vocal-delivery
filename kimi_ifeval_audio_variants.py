"""Compare two fixed prefill audio steering interventions on held-out Kimi spoken IFEval."""
import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path

import kimi_ifeval_audio_heldout as held
from phi4_sweep import job_lock
from rescore_audio_steering import paired
from run_diffa_spoken_prompt import saved
from winning_diffa_sweeps import atomic_text, freeze

OUT = Path("outputs/kimi-spoken-ifeval-audio-variants")
CONFIG = OUT / "run_config.json"
TRIALS = {"L6-x1.5": [(6, 1.5)], "L6+L12-x0.5-each": [(6, .5), (12, .5)]}


def make_plan(reference):
    plan = dict(reference, protocol="kimi-ifeval-prefill-audio-variants-v1",
                records=[dict(record, condition=label, steering=label)
                         for record in reference["records"] for label in TRIALS],
                interventions={label: [dict(layer=i, strength=s) for i, s in edits]
                               for label, edits in TRIALS.items()})
    del plan["layer"], plan["strength"]
    return plan


def audio_guard(vector, interventions):
    @contextmanager
    def guard(model, record):
        layers = held.audio.kimi.decoder_layers(model)
        with ExitStack() as stack:
            state = stack.enter_context(held.audio.audio_mask(model))
            for edit in interventions[record["condition"]]:
                i = edit["layer"]
                stack.enter_context(held.audio.kimi.steer_layer(
                    layers[i], vector[i], strength=edit["strength"], group="audio", audio_state=state))
            yield
    return guard


def recovery_overlap(plan, evaluator):
    selected = plan["selection_ids"]
    recovered = {}
    for layer in (6, 12):
        passed = set()
        for q in selected:
            path = held.audio.OUT / "steered" / f"{q}-L{layer}.json"
            row = json.loads(path.read_text())
            if (row["question_id"], row["layer"]) != (q, layer):
                raise ValueError(f"Incompatible saved response at {path}")
            score = held.spoken.official.score(plan["bank"][q], row["response"], evaluator)
            if score["strict"]["prompt"]:
                passed.add(q)
        recovered[layer] = passed
    print(f"Prior audio ×1 rescues on {len(selected)} selected prompts: "
          f"both {len(recovered[6] & recovered[12])}, L6 only {len(recovered[6] - recovered[12])}, "
          f"L12 only {len(recovered[12] - recovered[6])}, "
          f"neither {len(set(selected) - recovered[6] - recovered[12])}.", flush=True)


def summary(base, reference, plan):
    rows = saved(OUT, plan) if CONFIG.exists() else {}
    print(f"{len(rows)}/{len(plan['records'])} new responses. Reported gains are paired.")
    natural = saved(held.spoken.OUTPUT, base)
    if json.loads((held.OUT / "run_config.json").read_text()) != reference:
        raise ValueError("L6 ×1 control uses a different configuration")
    prior = saved(held.OUT, reference)
    held.spoken.official.setup_official()
    evaluator = held.spoken.official.official_scorer()

    def score(q, row):
        return held.spoken.official.score(plan["bank"][q], row["response"], evaluator)

    selected = set(plan["selection_ids"])
    results = {}
    neutral = {q: score(q, natural[q, "neutral"]) for q in plan["bank"]}
    l6 = {q: score(q, prior[q, held.LABEL]) for q in plan["bank"]}
    for label in TRIALS:
        trial = {q: score(q, row) for (q, condition), row in rows.items() if condition == label}
        print(f"{label}: {len(trial)}/{len(neutral)} prompts.")
        results[label] = {}
        comparisons = (("all vs neutral", neutral, set(neutral)),
                       ("selected vs neutral", neutral, selected),
                       ("outside selection vs neutral", neutral, set(neutral) - selected),
                       ("all vs L6 ×1", l6, set(neutral)))
        for name, control, cohort in comparisons:
            ids = sorted(trial.keys() & cohort)
            if not ids:
                continue
            results[label][name] = {}
            for mode in ("strict", "loose"):
                result = paired([(control[q][mode]["prompt"], trial[q][mode]["prompt"]) for q in ids])
                results[label][name][mode] = result
                print(f"  {name}, {mode} ({len(ids)}/{len(cohort)}): "
                      f"{result['baseline_correct']} → {result['steered_correct']}, "
                      f"{result['wins']} rescued / {result['losses']} broken, "
                      f"{result['gain_pp']:+.2f} pp, exact p={result['mcnemar_exact_p']:.4g}")
    if rows:
        atomic_text(OUT / "paired-cohorts.json", json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary", "overlap"))
    action = parser.parse_args().action
    if action == "summary" and not CONFIG.exists():
        print("Awaiting Kimi prefill audio trials: 254 neutral prompts per condition.")
        return
    base, reference = held.prepare_plan()
    plan = make_plan(reference)
    if action == "overlap":
        held.spoken.official.setup_official()
        recovery_overlap(plan, held.spoken.official.official_scorer())
    elif action == "summary":
        if json.loads(CONFIG.read_text()) != plan:
            raise ValueError("Audio trial plan changed")
        summary(base, reference, plan)
    else:
        with job_lock(OUT):
            freeze(CONFIG, plan)
            vector = held.audio_vectors(plan)
            held.spoken.generate(plan, OUT, response_guard=audio_guard(vector, plan["interventions"]))


if __name__ == "__main__":
    main()
