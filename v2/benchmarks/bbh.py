"""BBH task and prompt come from the saved experiment bank, including the original answer choices."""

import json
import random
import re

from ..scoring import math_scores
from ..utils import release_file

REVISION = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
CHECKSUMS = {
    "three": "e590fae72e3a6041fbd23bd8ff6b74baf44ca563f6ba40a041c55e7b867c1681",
    "five": "d2df31394b903b7f0e085d42a69572a092987856eac076799017d70ef266fa8f",
    "seven": "2896c7e3482eea318dd37bcc370d24ec3cc91e8374c1784287b5dbd38a529e33",
}


INSTRUCTION = None  # The written instruction varies by BBH task and prompt experiment.
BUDGET = 512


def instruction(objects):
    letters = {"three": "ABC", "five": "ABCDE", "seven": "ABCDEFG"}[objects]
    return (
        f"A logical deduction task which requires deducing the order of a sequence of objects. "
        f"Solve the problem in the audio, including its {objects} choices {', '.join(letters)}. "
        "Let's think step by step. End with exactly one plain-text line in this format: "
        f"The answer is (<letter>). Replace <letter> with the correct option {', '.join(letters[:-1])}, or {letters[-1]}."
    )


def examples(cache, objects):
    task = f"logical_deduction_{objects}_objects"
    name = task + ".json"
    url = f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/{REVISION}/bbh/{name}"
    released = json.loads(release_file(cache / name, url, CHECKSUMS[objects]))["examples"]
    rows = []
    for i, item in enumerate(released):
        stem, options = item["input"].rsplit("\nOptions:\n", 1)
        choices = [re.fullmatch(r"\(([A-G])\) (.+)", line).groups() for line in options.splitlines()]
        question = stem + "\nOptions:\n" + "\n".join(f"Option {label}: {text}" for label, text in choices)
        rows.append(
            dict(
                question_id=f"bbh_logical_{objects}_{i:03d}",
                question=question,
                original_input=item["input"],
                original_target=item["target"],
                answer=item["target"][1],
                source_task=task,
            )
        )
    if len(rows) != 250:
        raise ValueError("Unexpected BBH release size.")
    if objects == "three":
        random.Random(42).shuffle(rows)
        rows = rows[:200]
    return {r["question_id"]: r for r in rows}


def prompts(item):
    return {"": item["question"]}


def score(cache, bank, rows):
    tasks = {bank[row["question_id"]]["source_task"] for row in rows}
    if len(tasks) != 1:
        raise ValueError("Expected a single BBH task in this run.")
    return math_scores("bbh_cot_zeroshot_" + tasks.pop(), cache, bank, rows)


if __name__ == "__main__":
    from ..workflow import main

    main("bbh")
