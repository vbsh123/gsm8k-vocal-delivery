"""Frozen written reasoning protocols. Question IDs are assigned before the seed-42 split."""
import json
import random
import re

from .bbh import REVISION
from .gsm8k import INSTRUCTION as GSM
from ..utils import release_file

ARITHMETIC = GSM.replace("in the audio", "below")
CHOICE = (
    "Solve the problem below. Give concise step-by-step reasoning. End with exactly one "
    "plain-text line in this format: The answer is (<letter>). Replace <letter> with the "
    "correct option letter."
)
SIZES = {
    "gsm8k_full": 1319,
    "math500": 500,
    "bbh_multistep": 250,
    "tracking_shuffled_objects_three_objects": 250,
    "temporal_sequences": 250,
}


def half_split(bank):
    ids = sorted(bank)
    random.Random(42).shuffle(ids)
    half = len(ids) // 2
    if not half:
        raise ValueError("Need at least two questions for a fit/test split.")
    return ids[:half], ids[half:]


def written(item, instruction):
    return {"": instruction + "\n\n" + item["question"]}


def bbh_bank(cache, task, checksum):
    name = task + ".json"
    url = f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/{REVISION}/bbh/{name}"
    examples = json.loads(release_file(cache / name, url, checksum))["examples"]
    math = task == "multistep_arithmetic_two"
    prefix = "bbh_multistep" if math else "bbh_" + task
    bank = {}
    stems = set()
    for i, row in enumerate(examples):
        question, answer = row["input"], row["target"]
        stem = " ".join(question.split("\nOptions:\n")[0].casefold().split())
        if not stem or stem in stems:
            raise ValueError(f"Missing or repeated question in {name} at {i}")
        stems.add(stem)
        if math:
            if not re.fullmatch(r"-?\d+(?:\.\d+)?", answer):
                raise ValueError(f"Invalid numeric answer at {i}")
        elif answer not in re.findall(r"^\([A-Z]\)", question.split("\nOptions:\n")[1], re.M):
            raise ValueError(f"Invalid choice at {i}")
        bank[f"{prefix}_{i:04d}"] = dict(question=question, answer=answer)
    if len(bank) != 250:
        raise ValueError("Unexpected BBH release size.")
    return bank


def choice_score(task, cache, bank, rows):
    # Use the paper runner without changing the frozen mix scorer.
    from diffa_bbh_mmlu import BBHScorer

    scorer = BBHScorer(task, cache)
    docs = [dict(input=item["question"], target=item["answer"])
            for item in (bank[r["question_id"]] for r in rows)]
    results = scorer.score([r["response"] for r in rows], docs)
    return [{name: values[i]["correct"] for name, values in results.items()}
            for i in range(len(rows))]
