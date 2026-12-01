"""The frozen 50-question gsm8k placement cohort. Supply a saved bank for other cohorts."""

import json

from ..scoring import math_scores
from ..utils import ROOT

BUDGET = 512
INSTRUCTION = """Solve the math problem in the audio. Give concise step-by-step reasoning with only the necessary calculations. If the question asks for a total, compute that total. End with one plain-text line in exactly this format: #### <number>. Put a single numeric answer on that line, without Markdown, units, or separate component counts."""


def examples(cache):
    source = json.loads((ROOT / "data/spoken_prompt_math50.json").read_text())
    return {r["question_id"]: r for r in source["datasets"]["gsm8k"]["questions"]}


def prompts(item):
    return {"": item["question"]}


def score(cache, bank, rows):
    return math_scores("gsm8k", cache, bank, rows)


if __name__ == "__main__":
    from ..workflow import main

    main("gsm8k")
