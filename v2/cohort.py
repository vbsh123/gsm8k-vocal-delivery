"""Question sets used for paper reporting, independent of vector fitting."""

import json
from functools import lru_cache

from .utils import ROOT


@lru_cache
def ifeval_ids(*, delivery=False):
    split = json.loads((ROOT / "configs/ifeval-spoken508-split.json").read_text())
    fit = frozenset(split["collection_ids"])
    test = frozenset(split["test_ids"])
    if len(fit) != 254 or len(test) != 254 or fit & test:
        raise ValueError("Invalid matched IFEval split")
    return fit | test if delivery else test


def matched(mapping, *, delivery=False):
    """Restrict by ID, never by row order or the intersection of available answers."""
    ids = ifeval_ids(delivery=delivery)
    missing = ids - mapping.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} matched IFEval prompts")
    return {q: mapping[q] for q in sorted(ids)}


def natural_records(plan):
    records = plan["records"]
    if "reasoning_split" in plan and not plan.get("full_delivery"):
        test = set(plan["reasoning_split"]["test_ids"])
        return [r for r in records if r["question_id"] in test]
    return records
