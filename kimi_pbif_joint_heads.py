"""Replay the 20 spoken PBIF sweep cases with the three winning heads active together."""
import argparse
import json

import kimi_pbif_all_heads as sweep
import kimi_pbif_heads as heads
from winning_diffa_sweeps import atomic_text, digest, freeze

TRIO = ((4, 7), (12, 13), (18, 7))
LABELS = [f"L{layer:02d}-H{head:02d}" for layer, head in TRIO]
OUT = sweep.OUT / "joint-best-three-x1"


def joint_plan(source, ranking):
    if ranking["heads"] != LABELS or source["strength"] != 1.0:
        raise ValueError("Expected the selected L04-H07, L12-H13, L18-H07 trio and the ×1 sweep.")
    controls = source["controls"]
    records = []
    for row in source["records"]:
        if (row["layer"], row["head"]) != TRIO[0]:
            continue
        if row["style"] != "neutral" or row["order"] != controls[row["question_id"]]["order"]:
            raise ValueError("Expected the original neutral recording and selected order.")
        record = {k: v for k, v in row.items() if k not in ("layer", "head")}
        record["condition"] = record["order"] + "/joint-best-three-x1"
        records.append(record)
    if len(records) != 20 or {r["question_id"] for r in records} != set(controls) or len(controls) != 20:
        raise ValueError("Expected exactly the same 20 distinct sweep requests.")
    eligible = {(q, ref["order"], i) for q, ref in controls.items()
                for i, (n, a) in enumerate(zip(ref["neutral"], ref["angry"], strict=True)) if a and not n}
    if eligible != set(map(tuple, ranking["eligible"])):
        raise ValueError("Single-head ranking and sweep controls have different targets.")
    return dict(source, protocol="kimi-pbif-angry-win-joint-three-x1-v1", records=records,
                joint_heads=LABELS, edit="three heads before output projection, last position every prediction",
                single_head_union=ranking["covered"], single_head_breaks=ranking["broken"])


def run():
    with heads.prior.job_lock(OUT):
        source = sweep.OUT / sweep.CONFIG
        ranking = sweep.OUT / "best-three.json"
        vector_file = sweep.OUT / sweep.VECTORS
        plan = joint_plan(json.loads(source.read_text()), json.loads(ranking.read_text()))
        plan["source_config_sha256"] = digest(source)
        if digest(vector_file) != plan["vector_sha256"]:
            raise ValueError("Original sweep vectors changed.")
        freeze(OUT / sweep.CONFIG, plan)
        vectors = heads.prior.read_tensor(vector_file)
        edits = [dict(layer=l, head=h, delta=vectors[l, h]) for l, h in TRIO]

        def guard(model, record):
            return heads.edit_heads(heads.projections(model), edits, plan["strength"], first_only=False)

        print(f"Joint {' + '.join(LABELS)}, ×1 each, every prediction, 20 neutral recordings.", flush=True)
        heads.fit.spoken.generate(plan, OUT, input_guard=heads.spoken.long_audio_guard, response_guard=guard)


def outcomes(plan, scored):
    eligible, rescued, broken = set(), set(), set()
    improved = 0
    for q, checks in scored.items():
        ref = plan["controls"][q]
        improved += sum(checks) > sum(ref["neutral"])
        for i, (baseline, angry, passed) in enumerate(zip(ref["neutral"], ref["angry"], checks, strict=True)):
            key = (q, ref["order"], i)
            if not baseline and angry:
                eligible.add(key)
            if not baseline and passed:
                rescued.add(key)
            if baseline and not passed:
                broken.add(key)
    union = {tuple(key) for key in plan["single_head_union"] if key[0] in scored}
    single_breaks = {tuple(key) for key in plan["single_head_breaks"] if key[0] in scored}
    hits = rescued & eligible
    return dict(requests_scored=len(scored), requests_improved=improved, per_request_checks=scored,
                eligible=sorted(eligible), recovered=sorted(hits), rescued=sorted(rescued), broken=sorted(broken),
                union_retained=sorted(hits & union), union_missed=sorted(union - hits), joint_only=sorted(hits - union),
                single_head_breaks=sorted(single_breaks))


def summary():
    config = OUT / sweep.CONFIG
    if not config.exists():
        print("Awaiting joint steering on 20 neutral recordings.")
        return
    plan = json.loads(config.read_text())
    rows = heads.prior.saved(OUT, plan)
    print(f"Joint ×1: {len(rows)}/20 neutral recordings.")
    if not rows:
        return
    verifier = heads.spoken.pbif.registry(heads.spoken.source_cache())
    scored = {q: heads.bits(plan, q, row, verifier) for (q, _), row in rows.items()}
    r = outcomes(plan, scored)
    # Publish only a complete summary so progress checks cannot overwrite final scores.
    if len(rows) == len(plan["records"]):
        atomic_text(OUT / "summary.json", json.dumps(r, indent=2) + "\n")
    print(f"Recovered {len(r['recovered'])}/{len(r['eligible'])} angry-only constraints. "
          f"{r['requests_improved']}/{len(rows)} requests improved over neutral.")
    print(f"Single-head union on these requests: {len(r['union_retained'])} retained, "
          f"{len(r['union_missed'])} missed. Joint steering added {len(r['joint_only'])} outside the union.")
    print(f"All constraints vs neutral: {len(r['rescued'])} rescued, {len(r['broken'])} broken. "
          f"Separate heads broke {len(r['single_head_breaks'])} distinct constraints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary"))
    {"run": run, "summary": summary}[parser.parse_args().action]()
