"""Describe strict corrections using paired decisions from existing scorers."""

import argparse
import json
from collections import Counter
from pathlib import Path


METRICS = {
    "reasoning": ("strict-match", "flexible-extract"),
    "prompt": ("strict_prompt", "loose_prompt"),
    "instruction": ("strict_instructions", "loose_instructions"),
}


def _index(rows, style):
    result = {}
    for row in rows:
        record = row["record"]
        if style is not None and record["style"] != style:
            continue
        key = record["question_id"], record.get("order", "")
        if key in result:
            raise ValueError(f"Duplicate record {key}. Select one audio style per condition.")
        result[key] = row
    if not result:
        raise ValueError(f"No records for style {style!r}")
    return result


def _decisions(row, unit):
    strict, relaxed = METRICS[unit]
    metrics = row["metrics"]
    if strict not in metrics or relaxed not in metrics:
        raise ValueError(f"Expected saved {strict} and {relaxed} decisions")
    a, b = metrics[strict], metrics[relaxed]
    if unit == "instruction":
        if not isinstance(a, list) or not isinstance(b, list) or not a or len(a) != len(b):
            raise ValueError("Expected equal, nonempty strict and loose instruction lists")
        pairs = list(zip(a, b))
    else:
        pairs = [(a, b)]
    for pair in pairs:
        if any(type(x) not in (bool, int) or x not in (0, 1) for x in pair):
            raise ValueError(f"Expected binary decisions, got {pair!r}")
    return pairs


def compare(before, after, unit="reasoning", *, baseline_style=None, style=None, allow_subset=False):
    """Pair by question/order and, on IFEval, optionally count each instruction once."""
    base = _index(before, baseline_style)
    edit = _index(after, style)
    if edit.keys() - base.keys() or (not allow_subset and base.keys() != edit.keys()):
        raise ValueError(f"Unmatched records: {len(base.keys() - edit.keys())} baseline only, "
                         f"{len(edit.keys() - base.keys())} intervention only")
    counts = Counter()
    for key, row in edit.items():
        other = base[key]
        if other["record"].get("prompt") != row["record"].get("prompt"):
            raise ValueError(f"Different prompts for {key}")
        old, new = _decisions(other, unit), _decisions(row, unit)
        if len(old) != len(new):
            raise ValueError(f"Different instruction counts for {key}")
        for (s0, f0), (s1, f1) in zip(old, new):
            counts[s0, f0, s1, f1] += 1

    def total(index):
        return sum(n for flags, n in counts.items() if flags[index])

    # Do not assume that passing the strict extractor implies passing the other one.
    both = counts[0, 1, 1, 1]
    before_only = counts[0, 1, 1, 0]
    after_only = counts[0, 0, 1, 1]
    neither = counts[0, 0, 1, 0]
    fixes = both + before_only + after_only + neither
    return dict(
        unit=unit, relaxed_metric=METRICS[unit][1], prompts=len(edit), units=sum(counts.values()),
        strict_before=total(0), strict_after=total(2), relaxed_before=total(1), relaxed_after=total(3),
        strict_fixes=fixes, strict_losses=total(0) + fixes - total(2),
        fixes_relaxed_both=both, fixes_relaxed_before_only=before_only,
        fixes_relaxed_after_only=after_only, fixes_relaxed_neither=neither,
        share_percent=100 * both / fixes if fixes else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("intervention", type=Path)
    parser.add_argument("--unit", choices=METRICS, default="reasoning")
    parser.add_argument("--baseline-style", default="neutral")
    parser.add_argument("--style", help="Audio style in intervention file, e.g. neutral for steering")
    parser.add_argument("--allow-subset", action="store_true",
                        help="Allow extra controls when all intervention records have matches")
    args = parser.parse_args()
    with args.baseline.open() as before, args.intervention.open() as after:
        result = compare(map(json.loads, before), map(json.loads, after), args.unit,
                         baseline_style=args.baseline_style, style=args.style,
                         allow_subset=args.allow_subset)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
