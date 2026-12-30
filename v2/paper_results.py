"""Recompute paired results and strict corrections from audited per-question score maps."""

import argparse
import csv
import json
from pathlib import Path

from .benchmarks.written import half_split
from .cohort import matched
from .evaluation import paired_instructions
from .strict_corrections import compare

STYLES = ("angry", "happy", "sad", "terrified")
TASKS = {"gsm8k": 1319, "multistep": 250, "tracking": 250, "temporal": 250, "math500": 500}
METRICS = ("strict_prompt", "loose_prompt", "strict_instructions", "loose_instructions")


def read(path):
    return json.loads(path.read_text())


def paired_result(task, label, baseline, metric, before, after):
    if not before or before.keys() != after.keys():
        raise ValueError(f"Unmatched {task} questions for {label} vs {baseline}")

    def flags(item):
        v = item[metric]
        checks = v if isinstance(v, list) else [v]
        if not checks or any(x not in (0, 1) for x in checks):
            raise ValueError(f"Expected binary decisions for {metric}")
        return checks

    # Singleton groups give the same exact two-sided test as McNemar.
    pairs = [(flags(before[q]), flags(after[q])) for q in sorted(before)]
    result = paired_instructions(pairs)
    n = result["instructions"]
    return dict(task=task, group=label, baseline=baseline, metric=metric, N=len(pairs), units=n,
                base_pct=100 * result["baseline_correct"] / n, score=100 * result["steered_correct"] / n,
                pp=result["gain_pp"], p=result["paired_swap_p"])


def ifeval_results(groups):
    for kind, count in (("composition", 34), ("strength", 28), ("transfer", 8)):
        if sum(k.startswith(f"diffa/{kind}/") for k in groups) != count:
            raise ValueError(f"Expected {count} DIFFA IFEval {kind} conditions")
    for model in ("diffa", "kimi"):
        for mode in ("delivery", "steering"):
            prefix = f"{model}/{mode}/"
            delivery = mode == "delivery"
            base = prefix + "neutral"
            # Kimi has a separate neutral replay for steering. Never pool its two runs.
            source = "diffa/delivery/neutral" if base == "diffa/steering/neutral" else base
            neutral = matched(groups[source], delivery=delivery)
            for metric in METRICS:
                singles = []
                for emotion in STYLES:
                    label = prefix + emotion
                    row = paired_result("ifeval", label, base, metric, neutral,
                                        matched(groups[label], delivery=delivery))
                    yield row
                    singles.append(row)
                if model != "diffa" or delivery:
                    continue
                # Ties use the declared order, with Angry first.
                best = max(singles, key=lambda r: r["score"])["group"]
                for label, values in groups.items():
                    if not label.startswith(("diffa/transfer/", "diffa/strength/", "diffa/composition/")):
                        continue
                    reference, control = base, neutral
                    if label.startswith("diffa/composition/audio-"):
                        style = label.split("audio-")[1].split("+")[0]
                        reference = "diffa/heldout/" + style
                        control = matched(groups["diffa/delivery/" + style])
                    edited = matched(values)
                    yield paired_result("ifeval", label, reference, metric, control, edited)
                    if label.startswith("diffa/composition/"):
                        yield paired_result("ifeval", label, best, metric, matched(groups[best]), edited)


def reasoning_groups(task, size, original, followup, full):
    for label in original.keys() & followup.keys():
        if original[label] != followup[label]:
            raise ValueError(f"Conflicting {task} exports for {label}")
    held = {**original, **followup}
    baseline = full["neutral"]
    test = set(half_split(baseline)[1])
    if len(baseline) != size or test != held["neutral"].keys():
        raise ValueError(f"Unexpected {task} delivery or steering IDs")
    if any(baseline[q] != held["neutral"][q] for q in test):
        raise ValueError(f"Changed {task} neutral decisions")
    for emotion in STYLES:
        yield "full/" + emotion, "full/neutral", baseline, full[emotion]
        label = "steering/" + emotion
        yield label, "neutral", held["neutral"], held[label]
        if task == "gsm8k":
            for source in ("ifeval", "mathif", "pbif"):
                label = f"transfer/from-{source}-{emotion}"
                yield label, "neutral", held["neutral"], held[label]


def records(group):
    for q, metrics in group.items():
        yield dict(record=dict(question_id=q), metrics=metrics)


def collect(audit, followup, delivery):
    results = list(ifeval_results(read(audit / "ifeval-scores.json")))
    corrections = []
    for task, size in TASKS.items():
        path = task + "-scores.json"
        groups = reasoning_groups(task, size, read(audit / path),
                                  read(followup / (task + "-fresh.json")), read(delivery / path))
        for label, base, before, after in groups:
            metrics = ("math_verify",) if task == "math500" else ("strict-match", "flexible-extract")
            for metric in metrics:
                results.append(paired_result(task, label, base, metric, before, after))
            if task != "math500":
                corrections.append(dict(task=task, group=label, baseline=base,
                                        **compare(records(before), records(after))))
    return results, corrections


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "followup", "delivery", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results, corrections = collect(args.audit, args.followup, args.delivery)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("paired", results), ("strict-corrections", corrections)):
        with (args.output / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: {len(rows)} comparisons")
