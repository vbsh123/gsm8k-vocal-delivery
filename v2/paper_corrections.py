"""Historical held-out corrections from partial archives. For full delivery use v2.paper_results."""

import argparse
import csv
import json
import tarfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

from .cohort import matched
from .strict_corrections import compare
from .complete_reasoning import TRACK, verify, jobs

EMOTIONS = ("angry", "happy", "sad", "terrified")


def reasoning(paper, downloads):
    root = paper / "rescore-20261228/host-exports"
    with ExitStack() as stack:
        def archive(parent, pattern):
            path, = parent.glob(pattern)
            return stack.enter_context(zipfile.ZipFile(path))

        def tar(name):
            return stack.enter_context(tarfile.open(downloads / name))

        def rows(source, name):
            stream = source.extractfile(name) if isinstance(source, tarfile.TarFile) else source.open(name)
            with stream:
                return list(map(json.loads, stream))

        old = archive(paper, "paper-answers-diffa-*.zip")
        gsm = "outputs/diffa-reasoning-written-512-divergence/gsm8k-full-659-660/"
        base = rows(old, gsm + "neutral/scores.jsonl")
        yield "gsm8k", "delivery", "angry", base, rows(tar("gsm-audio.tar.gz"), "audio-angry/scores.jsonl")
        for emotion in EMOTIONS:
            yield "gsm8k", "steering", emotion, base, rows(old, gsm + emotion + "/scores.jsonl")
        for host in ("vox", "kimi"):
            source = archive(root, f"rescore-{host}-*.zip")
            for name in sorted(source.namelist()):
                if name.startswith("six-task/transfer/gsm8k/from-") and name.endswith("/answers.jsonl"):
                    _, benchmark, emotion = name.split("/")[-2].split("-")
                    yield "gsm8k", "from-" + benchmark, emotion, base, rows(source, name)

        tasks = [
            ("bbh_multistep", old, "outputs/diffa-reasoning-extra-512/bbh_multistep/", "scores.jsonl"),
            ("temporal_sequences", archive(root, "rescore-diffa-*.zip"),
             "diffa-bbh-mmlu-written-512/temporal_sequences/", "answers.jsonl"),
            (TRACK, tar("tracking3.tar.gz"), "", "scores.jsonl"),
        ]
        controls = {"gsm8k": base}
        for task, source, prefix, file in tasks:
            base = controls[task] = rows(source, prefix + "neutral/" + file)
            for arm, kind in (("natural", "delivery"), ("steered", "steering")):
                yield task, kind, "angry", base, rows(source, prefix + arm + "-angry/" + file)
        included = set()
        if (downloads / "reasoning-followup.tar.gz").exists():
            followup = tar("reasoning-followup.tar.gz")
            names = set(followup.getnames())
            for task, control in controls.items():
                for arm in jobs(task):
                    path = f"{task}/{arm}/rows.jsonl"
                    if path not in names:
                        continue
                    verify(task, json.load(followup.extractfile(f"{task}/plan.json")))
                    kind, emotion = arm.split("-")
                    included.add((task, arm))
                    yield task, "delivery" if kind == "natural" else "steering", emotion, control, rows(followup, path)
        if (downloads / "tracking-extra.tar.gz").exists():
            extra = tar("tracking-extra.tar.gz")
            for emotion in EMOTIONS[1:]:
                for arm, kind in (("natural", "delivery"), ("steered", "steering")):
                    path = f"{emotion}/{TRACK}/{arm}-{emotion}/scores.jsonl"
                    if path in extra.getnames() and (TRACK, arm + "-" + emotion) not in included:
                        yield TRACK, kind, emotion, controls[TRACK], rows(extra, path)


def ifeval(paper):
    decisions = json.loads((paper / "rescore-20261228/pooled-ifeval/decisions.json").read_text())

    def rows(name):
        for qid, checks in matched(decisions[name], delivery="/delivery/" in name).items():
            metrics = {}
            for mode in ("strict", "loose"):
                metrics[mode + "_instructions"] = checks[mode]
                metrics[mode + "_prompt"] = all(checks[mode])
            yield dict(record=dict(question_id=qid), metrics=metrics)

    for label in sorted(decisions):
        model, kind, name = label.split("/", 2)
        if name == "neutral" or kind == "heldout":
            continue
        control = model + "/heldout/neutral"
        if kind in ("delivery", "refit"):
            control = f"{model}/{kind}/neutral"
        elif kind == "composition" and name.startswith("audio-"):
            control = model + "/heldout/" + name.split("+")[0][6:]
        elif kind not in ("transfer", "strength", "composition", "steering"):
            raise ValueError(label)
        for unit in ("prompt", "instruction"):
            result = compare(rows(control), rows(label), unit)
            if result["prompts"] != (508 if kind == "delivery" else 254):
                raise ValueError(f"Incomplete IFEval cohort for {label}")
            yield dict(model=model, task="ifeval", condition="steering" if kind == "refit" else kind,
                       variant=name, control=control, **result)


def collect(paper, downloads):
    results = []
    for task, kind, name, before, after in reasoning(paper, downloads):
        result = compare(before, after)
        if result["prompts"] != (660 if task == "gsm8k" else 125):
            raise ValueError(f"Incomplete {task} cohort for {kind} {name}")
        results.append(dict(model="diffa", task=task, condition=kind, variant=name,
                            control="neutral", **result))
    results.extend(ifeval(paper))
    keys = {(r["model"], r["task"], r["condition"], r["variant"], r["unit"]) for r in results}
    if len(keys) != len(results):
        raise ValueError("Duplicate paper condition")
    for source in ("ifeval", "mathif", "pbif"):
        for name in EMOTIONS:
            if ("diffa", "gsm8k", "from-" + source, name, "reasoning") not in keys:
                raise ValueError(f"Missing GSM8K transfer from {source} {name}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_answers", type=Path)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = collect(args.paper_answers, args.downloads)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {len(results)} comparisons to {args.output}")
