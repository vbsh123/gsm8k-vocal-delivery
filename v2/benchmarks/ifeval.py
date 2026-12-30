"""Collect and verify the released ifeval test prompts."""

import sys
from pathlib import Path

from ..scoring import instruction_score
from ..utils import read_rows, release_file, unique

REVISION = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
INSTRUCTION = "Follow the instructions in the audio."
BUDGET = 1024


CHECKSUMS = {
    "data/input_data.jsonl": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
    "evaluation_lib.py": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "requirements.txt": "1b1716c9ac21b9cc2bd0d7354ed8f7b6982ccf35598529601a7c08508acec94a",
}


def release(cache):
    package = cache / "instruction_following_eval"
    for name, checksum in CHECKSUMS.items():
        url = f"https://raw.githubusercontent.com/google-research/google-research/{REVISION}/instruction_following_eval/{name}"
        release_file(package / name, url, checksum)
    return package


def official_scorer(cache):
    from langdetect import DetectorFactory

    package = release(cache).resolve()
    # The upstream evaluator uses absolute package imports. Refuse a conflicting
    # preloaded module instead of silently grading with another checkout.
    for name in CHECKSUMS:
        if name.endswith(".py"):
            module = sys.modules.get("instruction_following_eval." + Path(name).stem)
            if module is not None and Path(getattr(module, "__file__", "") or "").resolve() != package / name:
                raise RuntimeError("Another IFEval release is loaded. Score in a fresh process.")
    sys.path.insert(0, str(package.parent))
    try:
        from instruction_following_eval import evaluation_lib
    finally:
        sys.path.pop(0)
    for name in CHECKSUMS:
        if name.endswith(".py"):
            module = sys.modules.get("instruction_following_eval." + Path(name).stem)
            if module is None or Path(module.__file__).resolve() != package / name:
                raise RuntimeError(f"Unexpected IFEval import for {name}")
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
