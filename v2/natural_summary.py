"""Show completion and natural-delivery scores on prompts shared by every style."""

import argparse
import json
import shutil
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from .evaluation import load_answers
from .experiment import row_id
from .utils import digest, read_rows


def snapshot_scores(run, plan, files):
    checksum = digest(run / "plan.json")
    answers = load_answers(files, plan["records"], checksum)
    scores_path = run / "natural/scores.jsonl"
    saved = {row_id(row["record"]): row for row in read_rows(scores_path)} if scores_path.exists() else {}
    scores, pending = {}, []
    for answer in answers:
        rec = answer["record"]
        previous = saved.get(row_id(rec))
        if previous and all(previous.get(k) == answer[k] for k in ("record", "response", "plan_sha256", "audio_sha256")):
            scores[rec["order"], rec["style"], rec["question_id"]] = previous["metrics"]
        else:
            pending.append(dict(rec, response=answer["response"]))
    if pending:
        benchmark = import_module(f".benchmarks.{plan['benchmark']}", package=__package__)
        # An interim score must not write to the official scorer cache used by the queue.
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "release"
            if (run / "release").is_dir():
                shutil.copytree(run / "release", cache)
            metrics = benchmark.score(cache, plan["bank"], pending)
        for rec, result in zip(pending, metrics, strict=True):
            scores[rec["order"], rec["style"], rec["question_id"]] = result
    return scores


def report(run, total, reference=None):
    files = sorted((run / "natural/answers").glob("*.json"))
    print(f"{run.name}: {len(files)}/{total} responses ({len(files) / total:.1%} complete)", flush=True)
    if not files:
        return
    plan = json.loads((run / "plan.json").read_text())
    if len(plan["records"]) != total:
        raise ValueError("Summary denominator differs from the frozen plan")
    by_order = defaultdict(lambda: defaultdict(dict))
    for (order, style, q), metrics in snapshot_scores(run, plan, files).items():
        by_order[order][style][q] = metrics
    styles = plan["styles"]
    if reference:
        ref = json.loads(reference.read_text())[plan["benchmark"]]
        if set(ref["ids"]) != set(plan["bank"]) or plan["budget"] != ref["recipe"]["max_new_tokens"]:
            raise ValueError("Historical neutral reference differs from this cohort or budget")
        for q in ref["ids"]:
            row = ref["neutral"][q]
            if plan["benchmark"] == "ifbench":
                row = {f"{mode}_{key}": value for mode, checks in row.items() for key, value in checks.items()}
            by_order[""]["neutral"][q] = row
        styles = ["neutral", *styles]
    for order, groups in sorted(by_order.items()):
        ids = sorted(set.intersection(*(set(groups[s]) for s in styles)))
        print(f"  {order + ' · ' if order else ''}{len(ids)} matched prompts across all styles")
        if not ids:
            continue
        print("  Metric | " + " | ".join(styles) + "   (score %, change vs neutral in pp)")
        for metric in groups["neutral"][ids[0]]:
            rates = []
            for style in styles:
                values = [groups[style][q][metric] for q in ids]
                if isinstance(values[0], list):
                    values = [v for flags in values for v in flags]
                rates.append(100 * mean(values))
            cells = [f"{rates[0]:.1f}%"]
            cells.extend(f"{rate:.1f}% ({rate - rates[0]:+.2f})" for rate in rates[1:])
            print(f"  {metric} | " + " | ".join(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("total", type=int)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    report(args.run, args.total, args.reference)
