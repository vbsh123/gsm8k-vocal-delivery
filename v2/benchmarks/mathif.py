"""Keep the released MathIF prompt concatenation and author scoring script."""

import io
import json
import runpy
import sys
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch
from urllib.request import urlopen

from ..utils import ROOT, digest, read_rows

CODE_REV = "0f92ee5c9435f7329e3e508b8c8ec56e890eaa70"
DATA_REV = "66acb2bca9a7a9318f8790eea951e2c18a97148f"
COT = r"Let's think step by step and output the final answer within \boxed{}."
INSTRUCTION = "Follow the instructions in the audio."
BUDGET = 1024

HASHES = json.loads((ROOT / "data/mathif_release_hashes.json").read_text())


def prompt(item):
    return item["question"] + COT + " ".join(item["constraint_desc"])


def examples(cache):
    bank = {}
    for name, checksum in HASHES.items():
        path = cache / name
        if not path.exists():
            if name.startswith("data/"):
                url = f"https://huggingface.co/datasets/TingchenFu/MathIF/resolve/{DATA_REV}/{path.name}"
            else:
                url = f"https://raw.githubusercontent.com/TingchenFu/MathIF/{CODE_REV}/{name}"
            with urlopen(url, timeout=120) as response:
                data = response.read()
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"Downloaded release file differs: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
        if digest(path) != checksum:
            raise ValueError(f"Local MathIF release file differs: {path}")
        if name.startswith("data/"):
            for row in read_rows(path):
                # Some official IDs recur in different files.
                key = f"{path.stem}/{row['id']}"
                if key in bank:
                    raise ValueError(f"Duplicate MathIF item: {key}")
                bank[key] = row
    if len(bank) != 420 or Counter(len(r["constraint_desc"]) for r in bank.values()) != {
        1: 140,
        2: 140,
        3: 140,
    }:
        raise ValueError("Incomplete MathIF release")
    return bank


def official_scores(cache, items, responses):
    """Execute the pinned author script and retain its per-example score lists."""
    from langdetect import DetectorFactory

    DetectorFactory.seed = 42
    with TemporaryDirectory() as tmp:
        answers = Path(tmp) / "responses.jsonl"
        data = Path(tmp) / "items.jsonl"
        answers.write_text("".join(json.dumps({"response": r}) + "\n" for r in responses))
        data.write_text("".join(json.dumps(r) + "\n" for r in items))
        script = cache / "code/eval_if.py"
        argv = [str(script), "--hypothesis_path", str(answers), "--data_path", str(data)]
        with (
            patch.object(sys, "argv", argv),
            patch("pdb.set_trace", side_effect=ValueError("Upstream MathIF verifier failed")),
            patch.object(sys, "path", [str(script.parent.resolve()), *sys.path]),
            redirect_stdout(io.StringIO()),
        ):
            result = runpy.run_path(str(script), run_name="__main__")
    metrics = dict(hard=result["strict"], soft=result["loose"], correct=result["correct"])
    if any(len(v) != len(items) for v in metrics.values()):
        raise ValueError("MathIF scorer skipped items")
    return metrics


def prompts(item):
    return {"": prompt(item)}


def score(cache, bank, rows):
    examples(cache)
    metrics = official_scores(
        cache, [bank[r["question_id"]] for r in rows], [r["response"] for r in rows]
    )
    return [
        dict(hard=bool(h), soft=float(s), correct=bool(c))
        for h, s, c in zip(metrics["hard"], metrics["soft"], metrics["correct"], strict=True)
    ]


if __name__ == "__main__":
    from ..workflow import main

    main("mathif")
