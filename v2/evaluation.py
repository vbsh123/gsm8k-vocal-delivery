"""Score each response and summarize paired changes within each prompt/order."""

import json
from collections import defaultdict
from statistics import mean

from .cohort import ifeval_ids, natural_records
from .experiment import row_id
from .recordings import clip_path
from .scoring import paired, paired_mean
from .transfer_means import signed_sums
from .utils import atomic_bytes, digest, write_json


def instruction_totals(groups):
    """Google IFEval counts every instruction once, including multi-instruction prompts."""
    passed = total = 0
    for flags in groups:
        if not flags:
            raise ValueError("Missing IFEval instruction decisions")
        passed += sum(flags)
        total += len(flags)
    if not total:
        raise ValueError("Empty IFEval cohort")
    return dict(passed=passed, total=total, rate=passed / total)


def paired_instructions(pairs):
    """Compare pooled accuracy by swapping whole responses within matched prompts."""
    differences = []
    before = after = total = 0
    for reference, edited in pairs:
        if not reference or len(reference) != len(edited):
            raise ValueError("Expected matching IFEval instruction counts per prompt")
        a, b = sum(reference), sum(edited)
        differences.append(b - a)
        before += a
        after += b
        total += len(reference)
    if not total:
        raise ValueError("Empty IFEval comparison")
    counts = signed_sums(differences)
    observed = abs(after - before)
    tail = sum(count for change, count in counts.items() if abs(change) >= observed)
    return dict(pairs=len(differences), instructions=total, baseline_correct=before,
                steered_correct=after, gain_pp=100 * (after - before) / total,
                paired_swap_p=tail / sum(counts.values()))


def load_answers(files, records, checksum, *, run=None, intervention=None, complete=False):
    expected = {row_id(r): r for r in records}
    if len(expected) != len(records):
        raise ValueError("Duplicate planned answer")
    if complete and (not expected or set(expected) != {f.stem for f in files}):
        raise ValueError("Incomplete or out-of-split answers. Use natural_summary for progress.")
    clips = {}
    answers = []
    for file in files:
        answer = json.loads(file.read_text())
        if answer["plan_sha256"] != checksum or expected.get(file.stem) != answer["record"]:
            raise ValueError(f"Saved answer and run plan differ: {file}")
        if answer.get("intervention_sha256") != intervention:
            raise ValueError(f"Missing or mismatched intervention receipt: {file}")
        if run is not None:
            clip = answer["record"]["clip"]
            if clip not in clips:
                clips[clip] = digest(clip_path(run, clip))
            if answer.get("audio_sha256") != clips[clip]:
                raise ValueError(f"Saved answer and recording differ: {file}")
        answers.append(answer)
    return answers


def intervention_records(plan, spec):
    ids = spec["target_ids"]
    test = set(ids)
    style = spec.get("audio_style", "neutral")
    records = [r for r in natural_records(plan)
               if r["question_id"] in test and r["style"] == style]
    if not test or len(ids) != len(test) or {r["question_id"] for r in records} != test:
        raise ValueError("Invalid intervention targets")
    if "reasoning_split" in plan and not test <= set(plan["reasoning_split"]["test_ids"]):
        raise ValueError("Intervention contains reasoning fitting questions")
    return records


def select_matched(answers, delivery):
    ids = ifeval_ids(delivery=delivery)
    selected = [a for a in answers if a["record"]["question_id"] in ids]
    if {a["record"]["question_id"] for a in selected} != ids:
        raise ValueError("Incomplete matched IFEval cohort")
    return selected


def evaluate(run, plan, benchmark, *, scorer=None, matched=False):
    if matched and plan["benchmark"] != "ifeval":
        raise ValueError("Matched reporting is specific to IFEval")
    if scorer is None:
        scorer = benchmark.score
    folders = [run / "natural", *sorted((run / "steered").glob("*"))]
    reference = {}
    checksum = digest(run / "plan.json")
    for folder in folders:
        if not folder.is_dir():
            continue
        files = sorted((folder / "answers").glob("*.json"))
        delivery = folder == run / "natural"
        receipt = None
        if delivery:
            records = natural_records(plan)
        else:
            path = folder / "intervention.json"
            intervention = json.loads(path.read_text())
            receipt = digest(path)
            records = intervention_records(plan, intervention)
        answers = load_answers(files, records, checksum, run=run, intervention=receipt, complete=True)
        if matched:
            answers = select_matched(answers, delivery)
        rows = [dict(a["record"], response=a["response"]) for a in answers]
        values = scorer(run / "release", plan["bank"], rows)
        by_order = defaultdict(lambda: defaultdict(dict))
        scored = []
        for answer, row, metrics in zip(answers, rows, values, strict=True):
            qid, order, style = row["question_id"], row["order"], row["style"]
            by_order[order][style][qid] = metrics
            scored.append(dict(answer, metrics=metrics))
            if folder == run / "natural":
                reference[style, order, qid] = metrics
        summaries = []
        for order, groups in by_order.items():
            for style, group in groups.items():
                controls = []
                if style != "neutral" or folder != run / "natural":
                    controls.append(("neutral", "matched", "vs_neutral"))
                if style != "neutral" and folder != run / "natural":
                    controls.append((style, "matched_audio", "vs_unsteered_audio"))
                for metric, example in next(iter(group.values())).items():
                    entry = dict(order=order, style=style, metric=metric)
                    if isinstance(example, list):
                        if plan["benchmark"] != "ifeval":
                            flags = [x for scores in group.values() for x in scores[metric]]
                            summaries.append(dict(entry, passed=sum(flags), total=len(flags)))
                            continue
                        entry.update(instruction_totals(scores[metric] for scores in group.values()))
                    else:
                        entry["rate"] = mean(scores[metric] for scores in group.values())
                    entry["n"] = len(group)
                    for baseline, count_key, test_key in controls:
                        comparisons = [
                            (reference[baseline, order, q][metric], scores[metric])
                            for q, scores in group.items() if (baseline, order, q) in reference
                        ]
                        if not comparisons and delivery and baseline not in plan["styles"]:
                            continue
                        if len(comparisons) != len(group):
                            raise ValueError(f"Incomplete {baseline} control for {folder}")
                        entry[count_key] = len(comparisons)
                        if isinstance(example, list):
                            entry[test_key] = paired_instructions(comparisons)
                        elif isinstance(example, bool):
                            entry[test_key] = paired(comparisons)
                        else:
                            entry[test_key] = paired_mean([b - a for a, b in comparisons])
                    summaries.append(entry)
        output = folder / "matched" if matched else folder
        atomic_bytes(output / "scores.jsonl", "".join(json.dumps(s) + "\n" for s in scored).encode())
        if folder != run / "natural":
            for summary in summaries:
                summary["intervention"] = intervention
        write_json(output / "summary.json", summaries)
        print(f"{len(rows)} answers scored: {output}/summary.json")
    if not any((f / "answers").is_dir() for f in folders):
        print("No saved answers yet.")
