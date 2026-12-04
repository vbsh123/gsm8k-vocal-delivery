"""Compare first eight versus every prediction with the saved Kimi L09-H25 ×1 edit."""

import argparse
import json

import kimi_pbif_all_heads as sweep
from kimi_pbif_all_heads import heads, digest, freeze, atomic_text

OUT = sweep.OUT / "L09-H25-window"
LAYER, HEAD = 9, 25


def prepare():
    base, _, split = heads.prior.inputs()
    src = sweep.OUT / sweep.CONFIG
    sweep_plan = json.loads(src.read_text())
    vector = sweep.OUT / sweep.VECTORS
    if sweep_plan["strength"] != 1.0 or digest(vector) != sweep_plan["vector_sha256"]:
        raise ValueError("Expected the original ×1 sweep vectors")
    controls = sweep_plan["controls"]
    original = {
        (r["question_id"], r["order"]): r
        for r in sweep_plan["records"]
        if (r["layer"], r["head"]) == (LAYER, HEAD)
    }
    cached = {}
    receipt = digest(src)
    with (sweep.OUT / "deliveries.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if (row["layer"], row["head"]) != (LAYER, HEAD):
                continue
            q, o = row["question_id"], row["order"]
            if (
                q in cached
                or row["run_config_sha256"] != receipt
                or any(row[k] != v for k, v in original[q, o].items())
            ):
                raise ValueError("Different or duplicate original single-head answer")
            cached[q] = dict(order=o, response=row["response"])
    if len(cached) != 20 or cached.keys() != controls.keys():
        raise ValueError("Expected 20 every-prediction answers")
    neutral = {(r["question_id"], r["order"]): r for r in base["records"] if r["style"] == "neutral"}
    records = []
    # The screen's 20 pairs finish first. The remaining pairs test positives and negatives.
    pairs = [(q, v["order"]) for q, v in cached.items()]
    pairs += [
        (q, o)
        for q in split["test_ids"]
        for o in heads.ORDERS
        if q not in cached or cached[q]["order"] != o
    ]
    for q, o in pairs:
        if (q, o) in original and any(
            original[q, o][k] != v for k, v in neutral[q, o].items() if k != "condition"
        ):
            raise ValueError("Original neutral recordings or prompts changed")
        for arm in ("first8", "every"):
            if arm == "every" and (q, o) in original:
                continue
            records.append(dict(neutral[q, o], condition=f"{o}/{arm}", window=arm))
    if len(records) != 376:
        raise ValueError("Unexpected number of new generations")
    plan = dict(
        base,
        protocol="kimi-PBIF-L09-H25-x1-window-v1",
        test_ids=split["test_ids"],
        records=records,
        original_sha256=receipt,
        vector_sha256=digest(vector),
        reused=cached,
        strength=1.0,
    )
    freeze(OUT / sweep.CONFIG, plan)
    return plan


def run():
    with heads.prior.job_lock(OUT):
        plan = prepare()
        delta = heads.prior.read_tensor(sweep.OUT / sweep.VECTORS)[LAYER, HEAD]

        def guard(model, r):
            return heads.edit_heads(
                heads.projections(model),
                [dict(layer=LAYER, head=HEAD, delta=delta)],
                1.0,
                first_n=8 if r["window"] == "first8" else None,
            )

        heads.fit.spoken.generate(
            plan, OUT, input_guard=heads.spoken.long_audio_guard, response_guard=guard
        )


def summary():
    if not (OUT / sweep.CONFIG).exists():
        print("Awaiting head-window preparation.")
        return
    plan = json.loads((OUT / sweep.CONFIG).read_text())
    rows = heads.prior.saved(OUT, plan)
    print(f"{len(rows)}/376 new neutral generations; 20 every-prediction answers reused.")
    if not rows:
        return
    base, natural, _ = heads.prior.inputs()
    rows.update({(q, f"{r['order']}/every"): r for q, r in plan["reused"].items()})
    verifier = heads.spoken.pbif.registry(heads.spoken.source_cache())
    report = {}
    for label in ("original 20", "other requests", "all"):
        counts = {s: [0, 0, 0] for s in ("first8", "every")}
        targets = n = 0
        for q in plan["test_ids"]:
            for o in heads.ORDERS:
                if label == "original 20" and plan["reused"].get(q, {}).get("order") != o:
                    continue
                if label == "other requests" and q in plan["reused"]:
                    continue
                if not all((q, f"{o}/{arm}") in rows for arm in counts):
                    continue
                neutral, angry = [
                    heads.bits(base, q, natural[q, f"{o}/{s}"], verifier) for s in ("neutral", "angry")
                ]
                targets += sum(a and not b for a, b in zip(angry, neutral))
                n += 1
                for arm, c in counts.items():
                    after = heads.bits(base, q, rows[q, f"{o}/{arm}"], verifier)
                    c[0] += sum(a and not b and e for a, b, e in zip(angry, neutral, after))
                    rescued, broken = heads.changes(q, neutral, after)
                    c[1] += rescued
                    c[2] += broken
        report[label] = dict(pairs=n, targets=targets, arms=counts)
        if n:
            for arm, (hits, good, bad) in counts.items():
                print(
                    f"{label}, {n} request/order pairs, {arm}: {hits}/{targets} angry-only recovered; "
                    f"{good} rescued / {bad} broken vs neutral, {100 * (good - bad) / (7 * n):+.2f} pp."
                )
    if len(rows) == 396:
        atomic_text(OUT / "summary.json", json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary"))
    {"run": run, "summary": summary}[parser.parse_args().action]()
