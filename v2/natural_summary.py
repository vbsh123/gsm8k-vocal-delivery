"""Show completion and natural-delivery scores on prompts shared by every style."""

import argparse
import json
import shutil
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from .cohort import natural_records
from .evaluation import load_answers
from .experiment import row_id
from .utils import digest, read_rows


def snapshot_scores(run, plan, files):
    checksum = digest(run / "plan.json")
    answers = load_answers(files, natural_records(plan), checksum, run=run)
    scores_path = run / "natural/scores.jsonl"
    saved = {row_id(row["record"]): row for row in read_rows(scores_path)} if scores_path.exists() else {}
    scores, pending = {}, []
    for answer in answers:
        rec = answer["record"]
        previous = saved.get(row_id(rec))
        if previous and plan["benchmark"] != "math500" and all(previous.get(k) == answer[k] for k in ("record", "response", "plan_sha256", "audio_sha256")):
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
    plan = json.loads((run / "plan.json").read_text())
    if len(natural_records(plan)) != total:
        raise ValueError("Summary denominator differs from the frozen evaluation cohort")
    print(f"{run.name}: {len(files)}/{total} responses ({len(files) / total:.1%} complete)", flush=True)
    if not files:
        return
    by_order = defaultdict(lambda: defaultdict(dict))
    for (order, style, q), metrics in snapshot_scores(run, plan, files).items():
        by_order[order][style][q] = metrics
    styles = list(plan["styles"])
    if reference:
        ref = json.loads(reference.read_text())[plan["benchmark"]]
        if set(ref["ids"]) != set(plan["bank"]) or plan["budget"] != ref["recipe"]["max_new_tokens"]:
            raise ValueError("Historical neutral reference differs from this cohort or budget")
        for q in ref["ids"]:
            row = ref["neutral"][q]
            if plan["benchmark"] == "ifbench":
                row = {f"{mode}_{key}": value for mode, checks in row.items() for key, value in checks.items()}
            by_order[""]["neutral"][q] = row
        if "neutral" in styles:
            raise ValueError("Use either recorded or historical neutral responses")
        styles.append("neutral")
    paired = "neutral" in styles
    if paired:
        styles.remove("neutral")
        styles.insert(0, "neutral")
    for order, groups in sorted(by_order.items()):
        ids = sorted(set.intersection(*(set(groups[s]) for s in styles)))
        print(f"  {order + ' · ' if order else ''}{len(ids)} matched prompts across all styles")
        if not ids:
            continue
        label = "score %, change vs neutral in pp" if paired else "score %"
        print("  Metric | " + " | ".join(styles) + f"   ({label})")
        for metric in groups[styles[0]][ids[0]]:
            rates = []
            for style in styles:
                values = [groups[style][q][metric] for q in ids]
                if isinstance(values[0], list):
                    values = [v for flags in values for v in flags]
                rates.append(100 * mean(values))
            cells = [f"{rate:.1f}%" for rate in rates]
            if paired:
                cells[1:] = (f"{rate:.1f}% ({rate - rates[0]:+.2f})" for rate in rates[1:])
            print(f"  {metric} | " + " | ".join(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("total", type=int)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    report(args.run, args.total, args.reference)
