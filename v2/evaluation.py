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
            if folder == run / "natural" and style == "neutral":
                reference[order, qid] = metrics
        summaries = []
        for order, groups in by_order.items():
            for style, group in groups.items():
                ids = [q for q in group if (order, q) in reference]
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
                        continue
                    entry = dict(
                        order=order,
                        style=style,
                        metric=metric,
                        n=len(group),
                        rate=mean(scores[metric] for scores in group.values()),
                    )
                    if ids and (style != "neutral" or folder != run / "natural"):
                        comparisons = [(reference[order, q][metric], group[q][metric]) for q in ids]
                        if isinstance(example, bool):
                            delta = paired(comparisons)
                        else:
                            delta = paired_mean([b - a for a, b in comparisons])
                        entry.update(matched=len(ids), vs_neutral=delta)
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
