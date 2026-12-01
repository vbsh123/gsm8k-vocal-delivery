"""Single-head steering on spoken PBIF requests where natural angry beat neutral."""
import argparse
import csv
import fcntl
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import torch

import kimi_pbif_heads as heads
from winning_diffa_sweeps import atomic_text, digest, freeze

OUT = Path("outputs/kimi-pbif-all-heads-recovery")
CONFIG = "run_config.json"
VECTORS = "all-head-vectors.pt"


def choose_requests(ids, scores, limit=20):
    shuffled = list(ids)
    random.Random(42).shuffle(shuffled)
    used = {order: 0 for order in heads.ORDERS}
    chosen = []
    for q in shuffled:
        wins = [o for o in heads.ORDERS if sum(scores[q, o, "angry"]) > sum(scores[q, o, "neutral"])]
        if wins:
            order = min(wins, key=used.get)
            chosen.append((q, order))
            used[order] += 1
        if len(chosen) == limit:
            break
    if not chosen:
        raise ValueError("No held-out request has an angry constraint-count win.")
    return chosen


def load_vectors(plan):
    source = digest(heads.OUT / CONFIG)
    deltas = []
    for q in plan["rank_ids"]:
        capture = heads.prior.read_tensor(heads.OUT / "captures" / f"{q}.pt")
        delta = capture["deltas"]
        if ((capture["q"], capture["config_sha256"]) != (q, source)
                or delta.shape != (2, heads.LAYERS, heads.HEADS, heads.WIDTH)
                or not delta.isfinite().all()):
            raise ValueError(f"Incompatible original head capture: {q}")
        deltas.append(delta)
    # Same reduction and precision as the original single-head selection.
    return torch.stack(deltas).flatten(2, 3).mean((0, 1)).reshape(heads.LAYERS, heads.HEADS, heads.WIDTH)


def prepare():
    base, controls, split = heads.prior.inputs()
    plan = heads.config(base, split)
    if heads.json_file(CONFIG) != plan:
        raise ValueError("Expected the original first-prediction head fit.")
    choice = heads.json_file("strength.json")
    original = heads.OUT / "head-vectors.pt"
    if (choice["validation_config_sha256"] != digest(heads.OUT / "validation" / CONFIG)
            or choice["vectors_sha256"] != digest(original)):
        raise ValueError("Frozen validation strength does not match original head run")
    delta = load_vectors(plan)
    for edit in heads.prior.read_tensor(original)["groups"]["selected"]:
        torch.testing.assert_close(delta[edit["layer"], edit["head"]], edit["delta"])
    OUT.mkdir(parents=True, exist_ok=True)
    vector_path = OUT / VECTORS
    if vector_path.exists():
        if not torch.equal(heads.prior.read_tensor(vector_path), delta):
            raise ValueError("Existing sweep vectors differ from original fit")
    else:
        heads.fit.kimi.atomic_save(vector_path, delta)

    verifier = heads.spoken.pbif.registry(heads.spoken.source_cache())
    scores = {(q, o, s): heads.bits(base, q, controls[q, f"{o}/{s}"], verifier)
              for q in plan["test_ids"] for o in heads.ORDERS for s in ("neutral", "angry")}
    cases = choose_requests(plan["test_ids"], scores)
    neutral = {(r["question_id"], r["order"]): r for r in base["records"] if r["style"] == "neutral"}
    # Complete individual heads first, including the two previous validation candidates.
    locations = list(heads.TIED_HEADS)
    locations += [(l, h) for l in range(heads.LAYERS) for h in range(heads.HEADS) if (l, h) not in heads.TIED_HEADS]
    records = [dict(neutral[q, o], layer=l, head=h, condition=f"{o}/L{l:02d}-H{h:02d}")
               for l, h in locations for q, o in cases]
    recipe = dict(base, protocol="kimi-pbif-heldout-angry-win-single-head-v1",
                  fit_config_sha256=digest(heads.OUT / CONFIG), strength=choice["strength"],
                  strength_sha256=digest(heads.OUT / "strength.json"), vector_sha256=digest(vector_path),
                  selection="seed 42, shuffled distinct held-out requests, angry count > neutral count; "
                            "one winning order per request, prefer less represented order when both win",
                  fit="original first-prediction capture, 80 ranking requests, both orders",
                  edit="one head before output projection, last position every prediction",
                  controls={q: dict(order=o, neutral=scores[q, o, "neutral"], angry=scores[q, o, "angry"])
                            for q, o in cases}, bank={q: base["bank"][q] for q, o in cases}, records=records)
    freeze(OUT / CONFIG, recipe)
    print(f"{len(cases)} angry wins. {len(records)} single-head generations at {choice['strength']}×.", flush=True)


def run():
    with heads.prior.job_lock(OUT):
        # Let explicitly queued head checks/tied heads finish before taking the GPU overnight.
        for stem in ("kimi-pbif-spoken-tied-heads", "kimi-pbif-spoken-head-checks",
                     "kimi-pbif-spoken-head-timing-comparison"):
            with (OUT.parent / f"{stem}.lock").open("a") as lock:
                print(f"Waiting for any active {stem} queue.", flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run([os.environ.get("KIMI_HEAD_SCORER", sys.executable), "-u", __file__, "prepare"], check=True)
        plan = json.loads((OUT / CONFIG).read_text())
        if digest(OUT / VECTORS) != plan["vector_sha256"]:
            raise ValueError("Sweep vectors changed")
        vectors = heads.prior.read_tensor(OUT / VECTORS)

        def guard(model, record):
            l, h = record["layer"], record["head"]
            return heads.edit_heads(heads.projections(model), [dict(layer=l, head=h, delta=vectors[l, h])],
                                    plan["strength"])

        heads.fit.spoken.generate(plan, OUT, input_guard=heads.spoken.long_audio_guard, response_guard=guard)


def metrics(neutral, angry, steered):
    rescued, broken = heads.changes("recovery sweep", neutral, steered)
    targets = [i for i, (n, a) in enumerate(zip(neutral, angry, strict=True)) if a and not n]
    return (1, int(sum(steered) > sum(neutral)), sum(steered[i] for i in targets), len(targets), rescued, broken)


def summary():
    if not (OUT / CONFIG).exists():
        print("Awaiting PBIF sweep preparation.")
        return
    plan = json.loads((OUT / CONFIG).read_text())
    rows = heads.prior.saved(OUT, plan)
    n = len(plan["controls"])
    print(f"{len(rows)}/{len(plan['records'])} generations on {n} distinct angry-win requests at {plan['strength']}×.")
    if not rows:
        return
    verifier = heads.spoken.pbif.registry(heads.spoken.source_cache())

    @lru_cache(maxsize=8192)
    def bits(q, response):
        return heads.bits(plan, q, dict(response=response), verifier)

    counts = {}
    for (q, _), r in rows.items():
        ref = plan["controls"][q]
        values = metrics(ref["neutral"], ref["angry"], bits(q, r["response"]))
        key = r["layer"], r["head"]
        previous = counts.get(key, (0,) * len(values))
        counts[key] = tuple(a + b for a, b in zip(previous, values, strict=True))
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["layer", "head", "evaluated", "requests_improved", "angry_only_recovered",
                     "angry_only_available", "all_constraints_rescued", "all_constraints_broken", "net_gain_pp"])
    for l in range(heads.LAYERS):
        for h in range(heads.HEADS):
            values = counts.get((l, h), (0,) * 6)
            net = 100 * (values[4] - values[5]) / (7 * values[0]) if values[0] else None
            writer.writerow([l, h, *values, net])
    atomic_text(OUT / "head-results.csv", buf.getvalue())
    complete = [(key, v) for key, v in counts.items() if v[0] == n]
    print(f"{len(complete)}/{heads.LAYERS * heads.HEADS} heads complete. Top by angry-only constraints recovered:")
    for (l, h), (_, improved, hits, available, rescued, broken) in sorted(
            complete, key=lambda item: (-item[1][2], item[1][5]-item[1][4], item[0]))[:10]:
        print(f"L{l:02d}-H{h:02d}  recovered {hits}/{available} angry-only constraints; "
              f"improved {improved}/{n} requests; {rescued} rescued / {broken} broken overall")
    print(OUT / "head-results.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    {"prepare": prepare, "run": run, "summary": summary}[parser.parse_args().action]()
