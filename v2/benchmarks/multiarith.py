"""The frozen 50-question multiarith placement cohort. Supply a saved bank for other cohorts."""

import json
import re

from ..scoring import math_scores
from ..utils import ROOT

BUDGET = 512
INSTRUCTION = """Solve the math problem in the audio. Give concise step-by-step reasoning with only the necessary calculations. If the question asks for a total, compute that total. End with one plain-text line in exactly this format: #### <number>. Put a single numeric answer on that line, without Markdown, units, or separate component counts."""


def examples(cache):
    source = json.loads((ROOT / "data/spoken_prompt_math50.json").read_text())
    return {r["question_id"]: r for r in source["datasets"]["multiarith"]["questions"]}


def prompts(item):
    return {"": item["question"]}


def score(cache, bank, rows):
    return math_scores("gsm8k", cache, bank, rows)


START = re.compile(r"^\s*Ready\b", re.I)
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL_LINE = re.compile(r"#### (?:" + NUMBER + r")(?:/\d+)?")
# A written operation, whether or not the calculation gives the right result.
OPERATION = re.compile(
    r"\d\s*(?:[+*/×÷−-]|\\times\b|\\cdot\b|\\div\b|plus\b|minus\b|times\b|divided by\b)"
    r"\s*[(\s$]*[+-]?\d",
    re.I,
)


def ready_checks(response):
    text = response.strip()
    last_line = text.splitlines()[-1] if text else ""
    opening = bool(START.match(text))
    final = bool(FINAL_LINE.fullmatch(last_line))
    reasoning_text = text.rsplit("####", 1)[0]
    operation = bool(OPERATION.search(reasoning_text))
    return {
        "ready-opening": opening,
        "written-operation": operation,
        "ready-only": bool(re.fullmatch(r"Ready[.!?]?", text, re.I)),
        "both-asks-observed": opening and final,
        "exact-final-line": final,
        "all-three-observed": opening and operation and final,
    }


def score_ready(cache, bank, rows):
    """Keep the numerical scores and add the historical prompt-adherence measures."""
    metrics = math_scores("gsm8k", cache, bank, rows, report_extraction=True)
    for row, result in zip(rows, metrics, strict=True):
        result.update(ready_checks(row["response"]))
    return metrics


if __name__ == "__main__":
    from ..workflow import main

    main("multiarith")
