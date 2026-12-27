"""Score each response and summarize paired changes within each prompt/order."""

import json
from collections import defaultdict
from statistics import mean

from .experiment import row_id
from .scoring import paired, paired_mean
from .utils import atomic_bytes, digest, write_json


def load_answers(files, records, checksum):
    expected = {row_id(r): r for r in records}
    answers = []
    for file in files:
        answer = json.loads(file.read_text())
        if answer["plan_sha256"] != checksum or expected.get(file.stem) != answer["record"]:
            raise ValueError(f"Saved answer and run plan differ: {file}")
        answers.append(answer)
    return answers


def evaluate(run, plan, benchmark, *, scorer=None):
    if scorer is None:
        scorer = benchmark.score
    folders = [run / "natural", *sorted((run / "steered").glob("*"))]
    reference = {}
    checksum = digest(run / "plan.json")
    for folder in folders:
        files = sorted((folder / "answers").glob("*.json"))
        if not files:
            continue
        answers = load_answers(files, plan["records"], checksum)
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
                    if isinstance(example, list):
                        flags = [x for scores in group.values() for x in scores[metric]]
                        summaries.append(
                            dict(
                                order=order,
                                style=style,
                                metric=metric,
                                passed=sum(flags),
                                total=len(flags),
                            )
                        )
                        if plan["benchmark"] != "ifeval":
                            continue
                    # IFEval reports both pooled totals and an equal-weight mean over prompts.
                    per_prompt = isinstance(example, list)
                    def value(scores, key=metric, average=per_prompt):
                        return mean(scores[key]) if average else scores[key]

                    entry = dict(
                        order=order,
                        style=style,
                        metric=metric + "_mean_per_prompt" if per_prompt else metric,
                        n=len(group),
                        rate=mean(map(value, group.values())),
                    )
                    for baseline, count_key, test_key in controls:
                        comparisons = [
                            (value(reference[baseline, order, q]), value(scores))
                            for q, scores in group.items() if (baseline, order, q) in reference
                        ]
                        if not comparisons:
                            continue
                        entry[count_key] = len(comparisons)
                        if isinstance(example, bool):
                            entry[test_key] = paired(comparisons)
                        else:
                            entry[test_key] = paired_mean([b - a for a, b in comparisons])
                    summaries.append(entry)
        atomic_bytes(folder / "scores.jsonl", "".join(json.dumps(s) + "\n" for s in scored).encode())
        if folder != run / "natural":
            intervention = json.loads((folder / "intervention.json").read_text())
            for summary in summaries:
                summary["intervention"] = intervention
        write_json(folder / "summary.json", summaries)
        print(f"{len(rows)} answers scored: {folder}/summary.json")
    if not any((f / "answers").is_dir() for f in folders):
        print("No saved answers yet.")
