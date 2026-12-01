"""Seeded 500-question SVAMP selection and numerical scoring."""

import json
import random
from decimal import Decimal

from ..scoring import math_scores

BUDGET = 512
INSTRUCTION = """Solve the math problem in the audio. Give concise step-by-step reasoning with only the necessary calculations. If the question asks for a total, compute that total. End with one plain-text line in exactly this format: #### <number>. Put a single numeric answer on that line, without Markdown, units, or separate component counts."""

SOURCE_REVISION = "7827fb803c3f6b017086f75024515b15bf31900f"
SOURCE_URL = f"https://raw.githubusercontent.com/arkilpatel/SVAMP/{SOURCE_REVISION}/SVAMP.json"
SOURCE_SHA256 = "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"


def select_questions(data, count=500):
    rows = json.loads(data)
    random.Random(42).shuffle(rows)
    if not 1 <= count <= len(rows):
        raise ValueError("Question count outside the SVAMP dataset size.")
    return [
        dict(
            question_id="svamp_" + r["ID"],
            source_id=r["ID"],
            question=r["Body"].strip() + " " + r["Question"].strip(),
            answer=format(Decimal(str(r["Answer"])).normalize(), "f"),
            original_answer=r["Answer"],
            equation=r["Equation"],
            problem_type=r["Type"],
        )
        for r in rows[:count]
    ]


def examples(cache):
    from ..utils import release_file

    data = release_file(cache / "SVAMP.json", SOURCE_URL, SOURCE_SHA256)
    return {r["question_id"]: r for r in select_questions(data)}


def prompts(item):
    return {"": item["question"]}


def score(cache, bank, rows):
    return math_scores("gsm8k", cache, bank, rows, tolerance=True)


if __name__ == "__main__":
    from ..workflow import main

    main("svamp")
