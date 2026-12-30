"""Recompute matched transfer means and exact paired sign-flip tests from a DIFFA IF transfer ZIP."""
import json
from collections import Counter
from itertools import product
from math import lcm
from zipfile import ZipFile

from .cohort import matched

METRICS = {"ifeval": "strict_prompt", "mathif": "hard", "pbif": "constraints"}


def signed_sums(values):
    """Counts of attainable signed sums. Zero changes cancel out of both tails."""
    counts = Counter({0: 1})
    for x in values:
        if x:
            nxt = Counter()
            for total, count in counts.items():
                nxt[total + x] += count
                nxt[total - x] += count
            counts = nxt
    return counts


def paired_mean_test(targets):
    """Two equally weighted targets. Each tuple holds integer changes and points per request."""
    if len(targets) != 2 or any(not values or units <= 0 for values, units in targets):
        raise ValueError("Expected two nonempty target cohorts.")
    denominators = [len(values)*units for values, units in targets]
    scale = lcm(*denominators)
    groups = [[x*(scale//d) for x in values] for (values, _), d in zip(targets, denominators)]
    observed = sum(map(sum, groups))
    left, right = map(signed_sums, groups)
    tail = sum(ca*cb for (a, ca), (b, cb) in product(left.items(), right.items())
               if abs(a+b) >= abs(observed))
    return 100*observed/(2*scale), tail/(sum(left.values())*sum(right.values()))


def changes(task, data, answers, *, paper=False):
    if [row["record"] for row in answers] != data["rows"]:
        raise ValueError("Transfer and baseline records are misaligned.")
    changes = Counter()
    orders = set()
    for a, base in zip(answers, data["controls"]["neutral"], strict=True):
        q, order = a["record"]["question_id"], a["record"]["order"]
        if (q, order) in orders:
            raise ValueError("Duplicate request and order.")
        orders.add((q, order))
        if task == "pbif":
            # Swap both orders together. A base request contributes 14 binary checks.
            if len(a["metrics"]["instructions"]) != 7 or len(base["instructions"]) != 7:
                raise ValueError("Expected seven PBIF constraints per order.")
            changes[q] += sum(a["metrics"]["instructions"]) - sum(base["instructions"])
        else:
            metric = METRICS[task]
            changes[q] += int(a["metrics"][metric]) - int(base[metric])
    expected = ("tau+1", "tau-1") if task == "pbif" else ("",)
    if orders != set(product(changes, expected)):
        raise ValueError("Incomplete request orders.")
    if paper and task == "ifeval":
        changes = matched(changes)
    if paper and task in ("mathif", "pbif") and len(changes) != {"mathif": 210, "pbif": 99}[task]:
        raise ValueError(f"Incomplete paper cohort for {task}")
    return list(changes.values()), 14 if task == "pbif" else 1


def results(archive):
    root = "outputs/diffa-mix-1024"
    with ZipFile(archive) as z:
        tasks = json.loads(z.read(root+"/inputs.json"))["tasks"]
        for source in METRICS:
            for style in ("angry", "happy", "sad", "terrified"):
                targets = []
                for task in METRICS:
                    if task == source:
                        continue
                    path = f"{root}/transfer/{task}/from-{source}-{style}/scores.jsonl"
                    targets.append(changes(task, tasks[task], list(map(json.loads, z.read(path).splitlines())), paper=True))
                yield source, style, *paired_mean_test(targets)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    for source, style, gain, p in results(parser.parse_args().archive):
        print(f"{source} {style} {gain:+.2f} pp, p={p:.6g}")
