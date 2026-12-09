"""Priority ×3 check against neutral and ×2 on the same 271 flipped IFEval prompts."""
import argparse
import os

from diffa_ifeval_active_2k import stop_session
from diffa_ifeval_terrified_strength import RUN, VECTOR, arm, cohort
from diffa_multiarith_angry_gap import start
from run_queues import if_overnight as queue
from v2.benchmarks import ifeval
from v2.evaluation import load_answers
from v2.experiment import generate, row_id
from v2.scoring import paired
from v2.utils import ROOT, digest, lock, read_rows

OUT = ROOT / "outputs/diffa-ifeval-2048-terrified-x3"


def controls():
    plan, _ = cohort()
    ids = set(queue.read(RUN / "split.json")["test_ids"])
    records = {row_id(r): r for r in plan["records"] if r["style"] == "neutral" and r["question_id"] in ids}
    check = queue.read(arm(2) / "intervention.json")
    if (check["vector_sha256"] != digest(VECTOR) or set(check["target_ids"]) != ids
            or (check["emotion"], check["group"], check["layer"], check["strength"], check["schedule"])
               != ("terrified", "active", 31, 2, "all")):
        raise ValueError("Expected the completed terrified ×2 active-block fit")
    scores = read_rows(arm(2) / "scores.jsonl")
    checksum = digest(RUN / "plan.json")
    base = {}
    for a in scores:
        k = row_id(a["record"])
        if (k in base or records.get(k) != a["record"] or a["plan_sha256"] != checksum
                or a["audio_sha256"] != queue.natural.WAV_HASHES["neutral"]):
            raise ValueError("×2 control identity mismatch")
        base[k] = a["metrics"]
    if base.keys() != records.keys() or len(base) != 271:
        raise ValueError("Expected 271 scored ×2 controls")
    return plan, records, base


def summary():
    files = sorted((arm(3) / "answers").glob("*.json"))
    print(f"Terrified ×3: {len(files)}/271 answers saved.", flush=True)
    if not files:
        return
    plan, records, two = controls()
    if queue.read(arm(3) / "intervention.json") != dict(queue.read(arm(2) / "intervention.json"), strength=3):
        raise ValueError("×2 and ×3 intervention settings differ beyond strength")
    answers = load_answers(files, list(records.values()), digest(RUN / "plan.json"))
    if any(a["audio_sha256"] != queue.natural.WAV_HASHES["neutral"] for a in answers):
        raise ValueError("Unexpected ×3 carrier")
    rows = [dict(a["record"], response=a["response"]) for a in answers]
    scores = ifeval.score(RUN / "release", plan["bank"], rows)
    neutral = queue.reference()["tasks"]["ifeval"]["neutral"]
    for metric in ("strict_prompt", "loose_prompt"):
        for label, base in (("neutral", neutral), ("×2", two)):
            s = paired([(base[row_id(a["record"])][metric], m[metric]) for a, m in zip(answers, scores, strict=True)])
            print(f"{metric} vs {label}: {s['baseline_correct']} -> {s['steered_correct']}; "
                  f"{s['wins']} rescued / {s['losses']} broken, {s['gain_pp']:+.2f} pp, "
                  f"95% CI {s['ci95_gain_pp']}, exact p={s['mcnemar_exact_p']:.4g}")


def run():
    plan, records, _ = controls()
    with lock(OUT / "worker.lock"):
        if any(not (arm(3) / "answers" / f"{k}.json").is_file() for k in records):
            # At startup the ×2 worker must pass through this existing gate before any stage.
            from diffa_ifeval_terrified_strength import OUT as pilot
            with lock(pilot / "worker.lock", wait=True):
                stopped = stop_session(queue.queue_folder("diffa", "active", 2),
                                       ["-u", "-m", "run_queues.if_overnight", "diffa", "run",
                                        "--active-block", "--strength", "2"], optional_suffix=("--finish-1k-first",))
                if stopped:
                    queue.start("diffa", "active", 2)
                    print("×2 requeued behind the ×3 check.", flush=True)
                with lock(RUN / ".lock", wait=True):
                    generate(RUN, plan, vector=VECTOR, strength=3)
                queue.score_direction("ifeval", "terrified", "active", strength=3)
        elif not (arm(3) / "paired-summary.json").is_file():
            queue.score_direction("ifeval", "terrified", "active", strength=3)
        summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "start":
        controls()
        start(OUT, __file__, "Terrified IFEval 2k ×3")
    elif action == "run":
        run()
    else:
        summary()
