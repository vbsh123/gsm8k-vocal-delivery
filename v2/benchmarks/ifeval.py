"""Collect and verify the released ifeval test prompts."""

import sys
from urllib.request import urlopen

from ..scoring import instruction_score
from ..utils import read_rows, unique

REVISION = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
INSTRUCTION = "Follow the instructions in the audio."
BUDGET = 1024


def release(cache):
    package = cache / "instruction_following_eval"
    for name in [
        "evaluation_lib.py",
        "instructions.py",
        "instructions_registry.py",
        "instructions_util.py",
        "requirements.txt",
        "data/input_data.jsonl",
    ]:
        target = package / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/google-research/google-research/{REVISION}/instruction_following_eval/{name}"
            with urlopen(url, timeout=120) as response:
                data = response.read()
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(data)
            temporary.replace(target)
    return package


def official_scorer(cache):
    sys.path.insert(0, str(cache.absolute()))
    from instruction_following_eval import evaluation_lib
    from langdetect import DetectorFactory

    DetectorFactory.seed = 42
    return evaluation_lib


def examples(cache):
    rows = read_rows(release(cache) / "data/input_data.jsonl")
    bank = unique(rows, lambda row: f"ifeval_{row['key']}")
    if len(bank) != 541:
        raise ValueError("Unexpected ifeval test size.")
    return bank


def prompts(item):
    return {"": item["prompt"]}


def score(cache, bank, rows):
    release(cache)
    evaluator = official_scorer(cache)
    metrics = []
    for row in rows:
        result = instruction_score(bank[row["question_id"]], row["response"], evaluator)
        metrics.append(
            {f"{mode}_{kind}": value for mode, checks in result.items() for kind, value in checks.items()}
        )
    return metrics


if __name__ == "__main__":
    from ..workflow import main

    main("ifeval")
