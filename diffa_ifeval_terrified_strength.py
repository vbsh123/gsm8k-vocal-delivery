"""Compare strengths of the frozen active-block terrified vector on flipped IFEval."""
import argparse
import os
import random

from run_queues import if_overnight as standard
from v2.benchmarks import ifeval
from v2.evaluation import load_answers
from v2.experiment import generate, row_id
from v2.utils import ROOT, digest, freeze, lock, read_rows

RUN = standard.RUNS["diffa"] / "ifeval"
OUT = ROOT / "outputs/diffa-ifeval-2k-terrified-strength64"
VECTOR = RUN / "vectors/terrified-L31-active/direction.pt"
STRENGTHS = (0.5, 1.0, 1.5, 2.0)


def cohort():
    plan = standard.read(RUN / "plan.json")
    split = standard.read(RUN / "split.json")
    test = set(split["test_ids"])
    if (plan["model"], plan["budget"], plan["placement"]) != ("diffa", 2048, "flipped"):
        raise ValueError("Expected the 2k flipped DIFFA plan.")
    if len(test) != 271 or test.intersection(split["collection_ids"]):
        raise ValueError("Unexpected IFEval holdout.")
    ids = random.Random(42).sample(sorted(test), 64)
    neutral = {r["question_id"]: r for r in plan["records"] if r["style"] == "neutral"}
    return plan, [neutral[q] for q in ids]


def arm(strength):
    return RUN / "steered" / f"{VECTOR.parent.name}-all-x{strength:g}"


def report():
    plan, records = cohort()
    checksum = digest(RUN / "plan.json")
    by_strength = {}
    for strength in STRENGTHS:
        folder = arm(strength)
        paths = [folder / "answers" / (row_id(r) + ".json") for r in records]
        answers = load_answers([p for p in paths if p.is_file()], records, checksum)
        if answers and standard.read(folder / "intervention.json")["vector_sha256"] != digest(VECTOR):
            raise ValueError(f"Vector mismatch at ×{strength:g}")
        if any(a["audio_sha256"] != standard.natural.WAV_HASHES["neutral"] for a in answers):
            raise ValueError("Expected the neutral carrier.")
        by_strength[strength] = {a["record"]["question_id"]: a for a in answers}
        print(f"×{strength:g}: {len(answers)}/64 answers", flush=True)
    matched = [r for r in records if all(r["question_id"] in a for a in by_strength.values())]
    if not matched:
        return
    ids = [r["question_id"] for r in matched]
    scores = {}
    natural = read_rows(standard.natural.RUNS / "ifeval/natural/scores.jsonl")
    for style in ("neutral", "terrified"):
        lookup = {row_id(r["record"]): r for r in natural if r["record"]["style"] == style}
        controls = [lookup[row_id(dict(r, style=style))] for r in matched]
        if any(c["audio_sha256"] != standard.natural.WAV_HASHES[style] or
               c["record"]["prompt"] != r["prompt"] for c, r in zip(controls, matched)):
            raise ValueError(f"Unmatched natural {style} control.")
        scores[style] = [c["metrics"] for c in controls]
    for strength, answers in by_strength.items():
        rows = [dict(r, response=answers[r["question_id"]]["response"]) for r in matched]
        scores[strength] = ifeval.score(RUN / "release", plan["bank"], rows)
    for metric in ("strict_prompt", "loose_prompt"):
        passes = {label: [m[metric] for m in metrics] for label, metrics in scores.items()}
        print(f"{metric}, {len(ids)} matched: natural neutral {sum(passes['neutral'])}, "
              f"natural terrified {sum(passes['terrified'])} passes")
        for strength in STRENGTHS:
            edited = passes[strength]
            wins = sum(e and not b for b, e in zip(passes["neutral"], edited))
            losses = sum(b and not e for b, e in zip(passes["neutral"], edited))
            vs_one = sum(edited) - sum(passes[1.0])
            print(f"  ×{strength:g}: {sum(edited)}/{len(ids)} ({100*sum(edited)/len(ids):.1f}%), "
                  f"{wins} rescued / {losses} broken vs neutral "
                  f"({100*(wins-losses)/len(ids):+.2f} pp); vs ×1 {100*vs_one/len(ids):+.2f} pp")
        switches = list(zip(passes[1.5], passes[2.0]))
        gained = sum(new and not old for old, new in switches)
        lost = sum(old and not new for old, new in switches)
        print(f"  ×2 vs ×1.5: {gained} gained / {lost} lost "
              f"({100*(gained-lost)/len(switches):+.2f} pp)")


def run():
    plan, records = cohort()
    with lock(OUT / "worker.lock"), lock(RUN / ".lock", wait=True):
        freeze(OUT / "cohort.json", dict(plan_sha256=digest(RUN / "plan.json"),
               vector_sha256=digest(VECTOR), ids=[r["question_id"] for r in records]))
        for strength in STRENGTHS:
            print(f"Running ×{strength:g} on the same 64 prompts.", flush=True)
            generate(RUN, dict(plan, records=records), vector=VECTOR, strength=strength)
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "start":
        from diffa_multiarith_angry_gap import start
        start(OUT, __file__, "Terrified IFEval 2k strength pilot")
    elif action == "run":
        run()
    else:
        report()
