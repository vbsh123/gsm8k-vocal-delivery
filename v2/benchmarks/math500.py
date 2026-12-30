"""Written MATH-500 with the released minerva_math500 math_verify metric."""
import json
from importlib.metadata import version

from .written import written
from ..utils import release_file

BUDGET = 512
REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
CHECKSUM = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
INSTRUCTION = (
    "Solve the math problem below. Give concise step-by-step reasoning with only the necessary "
    "calculations. If the question asks for a total, compute that total. End with one plain-text "
    "line in exactly this format: #### <answer>. Put a single final answer on that line, using "
    "LaTeX for mathematical expressions, without Markdown or explanation."
)


def _release(cache):
    url = f"https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/{REVISION}/test.jsonl"
    data = release_file(cache / "test.jsonl", url, CHECKSUM)
    return [json.loads(row) for row in data.splitlines()]


def examples(cache):
    bank = {f"math500_{i:04d}": dict(question=row["problem"], answer=row["answer"].strip())
            for i, row in enumerate(_release(cache))}
    if len(bank) != 500 or not all(r["answer"] for r in bank.values()):
        raise ValueError("Expected all 500 MATH-500 problems and references.")
    return bank


def prompts(item):
    return written(item, INSTRUCTION)


def score(cache, bank, rows):
    """Pass the full saved text and original solution to EleutherAI without local extraction."""
    if not rows:
        return []
    from datasets import Dataset
    from lm_eval.tasks.minerva_math import utils

    if version("math-verify") != "0.8.0":
        raise ValueError("Use the MATH-500 scoring environment from v2/requirements-math500.txt.")
    source = {f"math500_{i:04d}": doc for i, doc in enumerate(_release(cache))}
    refs = []
    for row in rows:
        qid = row["question_id"]
        if (qid not in source or qid not in bank
                or bank[qid]["question"] != source[qid]["problem"]
                or ("answer" in bank[qid] and bank[qid]["answer"] != source[qid]["answer"].strip())):
            raise ValueError(f"MATH-500 reference mismatch for {qid}")
        refs.append(source[qid])
    docs = utils.process_docs(Dataset.from_list(refs))
    results = []
    for doc, row in zip(docs, rows, strict=True):
        decision = utils.process_results(doc, [row["response"]])["math_verify"]
        if decision not in (0, 1):
            raise ValueError("Expected a binary math_verify decision")
        results.append({"math_verify": bool(decision)})
    return results


if __name__ == "__main__":
    from ..workflow import main
    main("math500")
