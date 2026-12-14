"""Original LiveBench v1 article tasks. Keep June and November separate."""
from pathlib import Path
import random
from statistics import mean
import sys

from ..utils import release_file, unique

DATA_REV = "0868379c4b5cf62aeacaf8be4f08fced815c81bb"
CODE_REV = "8f14b5f504170703b78a468f95c0e27feaa39c1c"
DATA_HASH = "a9bb97bbaf8788142c310bcb33d50e2f6f5df8cbd8b8c3db677816b06f0f4f25"
CODE = {
    "evaluation_main.py": "26b995e7e893104f14faafd50e437e0c52e80874c8eebb41f58eae3470890462",
    "instructions.py": "15b2af7facc741f6976d25213b0627b58bc7415f911627e35436cd31f26e2576",
    "instructions_registry.py": "9c7df9a2602c6585b5109299380aa95a38602c94db8e404187562267213bf6a7",
    "instructions_util.py": "3c99e463ab63f73429efb75e333cbff6deb017e41658566e4c4bc4ecf39085db",
}
NOVEMBER = "2024-11-25"
JUNE = "2024-06-24"
TASKS = ("summarize", "paraphrase", "simplify", "story_generation")
INSTRUCTION = "Follow the instructions in the audio."
BUDGET = 1024


def cohort(rows, date):
    """Interleave the tasks so partial snapshots stay balanced."""
    groups = {t: [] for t in TASKS}
    for r in rows:
        if str(r["livebench_release_date"])[:10] != date:
            continue
        if (len(r["turns"]) != 1 or not r["turns"][0].strip()
                or not r["instruction_id_list"] or len(r["instruction_id_list"]) != len(r["kwargs"])):
            raise ValueError("Invalid LiveBench prompt")
        groups[r["task"]].append(dict(
            question_id=r["question_id"], task=r["task"], date=date, prompt=r["turns"][0],
            instruction_id_list=r["instruction_id_list"],
            kwargs=[{k: v for k, v in kw.items() if v is not None} for kw in r["kwargs"]],
        ))
    if any(len(group) != 50 for group in groups.values()):
        raise ValueError("Expected 50 prompts per LiveBench task")
    items = [item for batch in zip(*groups.values(), strict=True) for item in batch]
    if len({r["prompt"] for r in items}) != len(items):
        raise ValueError("Duplicate LiveBench prompt")
    return unique(items, lambda r: r["question_id"])


def examples(cache, date=NOVEMBER):
    from pyarrow.parquet import read_table

    path = cache / "test.parquet"
    url = f"https://huggingface.co/datasets/livebench/instruction_following/resolve/{DATA_REV}/data/test-00000-of-00001.parquet"
    release_file(path, url, DATA_HASH)
    return cohort(read_table(path).to_pylist(), date)


def split(bank):
    groups = [sorted(q for q, r in bank.items() if r['task'] == t) for t in TASKS]
    if len(bank) != 200 or any(len(g) != 50 for g in groups):
        raise ValueError('Expected 50 questions in each of the four tasks')
    articles = {}
    for q, r in bank.items():
        parts = r['prompt'].split('-------')
        if len(parts) != 3 or not parts[1].strip():
            raise ValueError(f'Cannot identify source article for {q}')
        articles[q] = ' '.join(parts[1].split())
    rng = random.Random(42)
    for _ in range(100):
        for group in groups:
            rng.shuffle(group)
        ids = [q for batch in zip(*groups, strict=True) for q in batch]
        fit, test = ids[:100], ids[100:]
        if {articles[q] for q in fit}.isdisjoint(articles[q] for q in test):
            return dict(fit=fit, test=test)
    raise ValueError('Could not separate source articles across the two halves')


def prompts(item):
    return {"": item["prompt"]}


def official_scorer(cache):
    base = f"https://raw.githubusercontent.com/LiveBench/LiveBench/{CODE_REV}/v1/livebench/if_runner/instruction_following_eval"
    package = cache / "instruction_following_eval"
    for name, checksum in CODE.items():
        release_file(package / name, f"{base}/{name}", checksum)
    # IFEval also imports this package by its bare name.
    if str(cache.resolve()) not in sys.path:
        sys.path.insert(0, str(cache.resolve()))
    from instruction_following_eval import evaluation_main, instructions, instructions_registry, instructions_util

    for module in (evaluation_main, instructions_registry, instructions, instructions_util):
        if Path(module.__file__).resolve().parent != package.resolve():
            raise RuntimeError("Run LiveBench scoring separately from IFEval.")
    return evaluation_main


def score(cache, bank, rows):
    evaluator = official_scorer(cache)
    results = []
    for row in rows:
        q = bank[row["question_id"]]
        inp = evaluator.InputExample(q["question_id"], q["instruction_id_list"], q["prompt"], q["kwargs"])
        random.seed(42)
        result = evaluator.test_instruction_following_strict(inp, {inp.prompt: row["response"]})
        checks = [bool(x) for x in result.follow_instruction_list]
        # LiveBench v1 score_results averages strict prompt success and within-prompt compliance.
        results.append(dict(livebench=(all(checks) + mean(checks)) / 2,
                            strict_prompt=all(checks), strict_instructions=checks))
    return results


if __name__ == "__main__":
    from ..workflow import main

    main("livebench")
