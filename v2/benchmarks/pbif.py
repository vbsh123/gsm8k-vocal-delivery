"""One frozen seven-constraint assignment per base request, in both released orders."""

import json
import random
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from ..scoring import checks
from ..utils import digest

ORDERS = ("tau+1", "tau-1")
HF_REV = "da7734bb9a940e89d30d8dd93e62209710f9893b"
CODE_REV = "dd4149e5a1bb6b084d870f403066d02ff18bf2b0"
HF = f"https://huggingface.co/datasets/donadona/PBIF/resolve/{HF_REV}/single_round/llama3_8b/"
CODE = f"https://raw.githubusercontent.com/meowpass/PBIF/{CODE_REV}/code/evaluation/"
SOURCES = {
    "positive.jsonl": (
        HF + "llama3_8b_tau1.0.jsonl",
        "53cf1d6b1dedc58f89ae3930481e4c1ebe12c8f43bdda7f3b8013e67f986218a",
    ),
    "negative.jsonl": (
        HF + "llama3_8b_tau-1.0.jsonl",
        "54d5962f5b73ff82ec32bd42b63b632baacfd5bbe82f2ca7709eb61b7c6e47df",
    ),
    "instructions.py": (
        CODE + "instructions.py",
        "26a925e9c2e7b3791b4b2a8508be687201c280dc0d8bc90e0fa798b56c836a4e",
    ),
    "instructions_registry.py": (
        CODE + "instructions_registry.py",
        "1510429c4832811059de2cfb24ef20991d8252cdd55fcb54c7f11ab4683bd83c",
    ),
    "instructions_util.py": (
        CODE + "instructions_util.py",
        "82bb3339329bd4c5e9f173ceb3889619129c9f7e8ec7261d97c8bbf90b2f31c4",
    ),
}
INSTRUCTION = "Follow the instructions in the audio."
BUDGET = 1024


def sources(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (url, checksum) in SOURCES.items():
        path = cache / name
        if not path.exists():
            with urlopen(url, timeout=90) as stream:
                data = stream.read()
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"Download checksum mismatch for {url}")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
        elif digest(path) != checksum:
            raise ValueError(f"Changed PBIF source: {path}")


def request_groups(cache):
    by_request = defaultdict(list)
    with (cache / "positive.jsonl").open() as pos, (cache / "negative.jsonl").open() as neg:
        for index, lines in enumerate(zip(pos, neg, strict=True)):
            a, b = map(json.loads, lines)
            fields = ("instruction_id_list", "kwargs", "constraints")
            if any(a[key] != b[key] or len(a[key]) != 7 for key in fields):
                raise ValueError(f"Unmatched constraints at row {index}")
            prefixes = []
            for row, ranking in ((a, list(range(7))), (b, list(reversed(range(7))))):
                suffix = ". ".join(row["constraints"][i] for i in ranking) + "."
                if row["ranking"] != ranking or not row["prompt"].endswith(suffix):
                    raise ValueError(f"Unexpected written order at row {index}")
                prefixes.append(row["prompt"].removesuffix(suffix))
            if prefixes[0] != prefixes[1]:
                raise ValueError(f"Unmatched request at row {index}")
            by_request[prefixes[0].strip()].append((index, a, b))
    if len(by_request) != 198 or sum(map(len, by_request.values())) != 2000:
        raise ValueError("Unexpected PBIF release size")
    return by_request


def question_bank(cache, *, full=False):
    by_request = request_groups(cache)
    rng = random.Random(42)
    if full:
        cohort = [row for rows in by_request.values() for row in rows]
    else:
        cohort = [rng.choice(by_request[q]) for q in sorted(by_request)]
    rng.shuffle(cohort)
    return {
        f"pbif_{index:04d}": dict(
            prompts=dict(zip(ORDERS, [a["prompt"], b["prompt"]])),
            instruction_id_list=a["instruction_id_list"],
            kwargs=a["kwargs"],
            constraints=a["constraints"],
        )
        for index, a, b in cohort
    }


def registry(cache, prepare=False):
    import nltk
    from langdetect import DetectorFactory

    try:
        nltk.word_tokenize("Test.")
    except LookupError:
        if not prepare:
            raise
        for resource in ("punkt_tab", "punkt"):
            nltk.download(resource, raise_on_error=True)
        nltk.word_tokenize("Test.")
    DetectorFactory.seed = 0
    sys.path.insert(0, str(cache.resolve()))
    import instructions_registry

    for name in ("instructions", "instructions_registry", "instructions_util"):
        if Path(sys.modules[name].__file__).resolve() != (cache / (name + ".py")).resolve():
            raise ValueError(f"Expected the pinned PBIF implementation of {name}")
    return instructions_registry.INSTRUCTION_DICT


def examples(cache):
    sources(cache)
    return question_bank(cache)


def prompts(item):
    return item["prompts"]


def score(cache, bank, rows):
    sources(cache)
    verifier = registry(cache, prepare=True)
    metrics = []
    for row in rows:
        flags = checks(bank[row["question_id"]], verifier, row["response"])
        metrics.append(
            dict(all_seven=all(flags), constraints=sum(flags) / len(flags), instructions=flags)
        )
    return metrics


if __name__ == "__main__":
    from ..workflow import main

    main("pbif")
