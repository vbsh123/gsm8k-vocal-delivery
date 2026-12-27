"""All written MATH-500 problems, with the original isolated Math-Verify grader."""
import json
import subprocess
import sys

from .written import written
from ..utils import ROOT, digest, freeze, lock, release_file

BUDGET = 512
REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
CHECKSUM = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
INSTRUCTION = (
    "Solve the math problem below. Give concise step-by-step reasoning with only the necessary "
    "calculations. If the question asks for a total, compute that total. End with one plain-text "
    "line in exactly this format: #### <answer>. Put a single final answer on that line, using "
    "LaTeX for mathematical expressions, without Markdown or explanation."
)


def examples(cache):
    url = f"https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/{REVISION}/test.jsonl"
    data = release_file(cache / "test.jsonl", url, CHECKSUM)
    bank = {f"math500_{i:04d}": dict(question=row["problem"], answer=row["answer"].strip())
            for i, row in enumerate(map(json.loads, data.splitlines()))}
    if len(bank) != 500 or not all(r["answer"] for r in bank.values()):
        raise ValueError("Expected all 500 MATH-500 problems and references.")
    return bank


def prompts(item):
    return written(item, INSTRUCTION)


def score(cache, bank, rows):
    # Share the frozen grading program with the historical queue. Never import
    # Math-Verify in the MathIF process, which needs a different ANTLR runtime.
    from diffa_math500_grade import REQUIREMENTS

    grader = ROOT / "diffa_math500_grade.py"
    deps = cache / "grader-0.8.0"
    with lock(cache / "grader.lock", wait=True):
        freeze(cache / "grader.json", dict(sha256=digest(grader), requirements=list(REQUIREMENTS)))
        ready = deps / "ready.json"
        if not ready.exists():
            subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(deps),
                            "--upgrade", *REQUIREMENTS], check=True, stdout=sys.stderr)
        freeze(ready, list(REQUIREMENTS))
    pairs = [(bank[r["question_id"]]["answer"], r["response"]) for r in rows]
    result = subprocess.run([sys.executable, "-I", str(grader), str(deps.resolve())],
                            input=json.dumps(pairs), stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(result.stdout)


if __name__ == "__main__":
    from ..workflow import main
    main("math500")
