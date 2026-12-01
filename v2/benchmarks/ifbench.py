"""Collect and verify the released ifbench test prompts."""

import hashlib
import importlib.util
import json
import sys
from urllib.request import urlopen

from ..scoring import instruction_score
from ..utils import unique

REVISION = "488918665d53f867fa908a293769ec6e71e74aec"
FILES = [
    "evaluation_lib.py",
    "ifbench/__init__.py",
    "ifbench/classic_instructions.py",
    "ifbench/instructions.py",
    "ifbench/instructions_registry.py",
    "ifbench/instructions_util.py",
    "ifbench/data/IFBench_test.jsonl",
    "LICENSE",
]
DATA_SHA256 = "a2bf7b8e7ed11d39c65b4ec781da8b99663ed0121f97033d70fcecb61f8a9d85"
INSTRUCTION = "Follow the instructions in the audio."
BUDGET = 1024


def release(cache):
    for name in FILES:
        path = cache / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(
                f"https://raw.githubusercontent.com/allenai/IFBench/{REVISION}/{name}", timeout=120
            ) as response:
                data = response.read()
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(data)
            temporary.replace(path)
    data = (cache / "ifbench/data/IFBench_test.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != DATA_SHA256:
        raise ValueError("Official IFBench test data checksum differs.")
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def official_scorer(cache):
    sys.path.insert(0, str(cache.absolute()))
    from langdetect import DetectorFactory

    DetectorFactory.seed = 42
    spec = importlib.util.spec_from_file_location(
        "ifbench_official_evaluation", cache / "evaluation_lib.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def examples(cache):
    rows = release(cache)
    bank = unique(rows, lambda row: f"ifbench_{row['key']}")
    if len(bank) != 300:
        raise ValueError("Unexpected ifbench test size.")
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

    main("ifbench")
