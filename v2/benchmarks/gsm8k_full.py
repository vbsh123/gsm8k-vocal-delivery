"""Written GSM8K using the complete 1,319-question test bank."""
import json

from .gsm8k import score
from .written import ARITHMETIC as INSTRUCTION, written
from ..utils import ROOT

BUDGET = 512


def examples(cache):
    rows = json.loads((ROOT / "data/jenny_math_question_supplement.json").read_text())["gsm8k"]
    rows += json.loads((ROOT / "kimi_gsm8k_questions.json").read_text())["questions"]
    bank = {r["question_id"]: dict(question=r["question"], answer=r["answer"]) for r in rows}
    if len(rows) != 1319 or set(bank) != {f"gsm8k_test_{i:05d}" for i in range(1319)}:
        raise ValueError("Expected the complete GSM8K test bank.")
    return bank


def prompts(item):
    return written(item, INSTRUCTION)


if __name__ == "__main__":
    from ..workflow import main
    main("gsm8k_full")
