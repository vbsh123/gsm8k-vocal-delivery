"""Compare L0 semantic ×1 with the existing acoustic ×1 and natural controls on Phi."""
import argparse
import json
import os
from pathlib import Path

from v2.scoring import paired
from v2.utils import ROOT, read_rows
from v2.workflow import main as stage

PILOT = ROOT / "outputs/v2/ifeval-spoken-acoustic-pilot"
VECTOR = ROOT / "data/ifeval_spoken_steering/angry-L0-semantic/direction.pt"
SEMANTIC = PILOT / "steered/angry-L0-semantic-all-x1"
ACOUSTIC = PILOT / "steered/angry-L0-acoustic-all-x1"


def summary():
    files = list((SEMANTIC / "answers").glob("*.json"))
    print(f"L0 semantic ×1: {len(files)}/64 responses.")
    if not (SEMANTIC / "scores.jsonl").exists():
        return
    plan = json.loads((PILOT / "plan.json").read_text())
    ids = [r["question_id"] for r in plan["records"]]
    def scores(folder):
        return {r["record"]["question_id"]: r["metrics"] for r in read_rows(folder / "scores.jsonl")}
    edited = scores(SEMANTIC)
    for name, folder in (("neutral", PILOT / "natural"), ("L0 acoustic ×1", ACOUSTIC)):
        control = scores(folder)
        shared = [q for q in ids if q in edited and q in control]
        if not shared:
            continue
        for m in ("strict_prompt", "loose_prompt"):
            effect = paired([(control[q][m], edited[q][m]) for q in shared])
            print(f"semantic vs {name}, {m} (N={len(shared)}): "
                  f"{effect['baseline_correct']} → {effect['steered_correct']}, "
                  f"{effect['wins']} rescued / {effect['losses']} broken, "
                  f"{effect['gain_pp']:+.2f} pp, exact p={effect['mcnemar_exact_p']:.4g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary"))
    if parser.parse_args().action == "run":
        if Path("/workspace/.hf_home/hub").is_dir():
            os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
        stage("ifeval", ["steer", "--run", str(PILOT), "--vector", str(VECTOR),
                         "--strength", "1", "--schedule", "all"])
        stage("ifeval", ["score", "--run", str(PILOT)])
    summary()
