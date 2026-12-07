"""Compare saved default-rate flipped IFEval angry fits and outcomes at 1024 and 2048."""
from itertools import combinations

import numpy as np
import torch

from run_queues import if_overnight as standard
from v2.benchmarks import ifeval
from v2.utils import ROOT, digest, read_rows

BASE = ROOT / "outputs"
OLD = BASE / "diffa-ifeval-default-flipped-emotion-x1"
RUN = standard.RUNS["diffa"] / "ifeval"


def tensors(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def compare_vectors(vectors):
    for left, right in combinations(vectors, 2):
        a, b = (vectors[k].double().reshape(-1) for k in (left, right))
        na, nb = a.norm().item(), b.norm().item()
        if a.shape != b.shape or not (na > 0 and nb > 0):
            raise ValueError(f"Invalid vectors: {left}, {right}")
        print(f"{left} vs {right}: cosine {a.dot(b).item() / (na * nb):+.4f}, "
              f"norms {na:.4g} and {nb:.4g}, second/first {nb / na:.3f}x")


def report_outcomes(scores, ids, metric):
    def column(label):
        return np.array([scores[label][q][metric] for q in ids], dtype=int)

    print(f"\n{metric}, {len(ids)} paired prompts")
    effects = {}
    for budget, edits in (("1k", ["full"]), ("2k", ["full", "active"])):
        neutral, angry = (column((budget, k)) for k in ("neutral", "angry"))
        control = column(("1k", "neutral replay")) if budget == "1k" else neutral
        print(f"{budget} natural: neutral {neutral.sum()}, angry {angry.sum()}")
        if budget == "1k":
            print(f"  Neutral steering replay: {control.sum()} passes, "
                  f"{sum(control != neutral)} outcomes differ from the archived neutral delivery.")
        for edit in edits:
            steered = column((budget, edit))
            delta, natural = steered - control, angry - neutral
            effects[budget, edit] = delta
            print(f"  {edit}: {steered.sum()} passes, {sum(delta == 1)} rescued / {sum(delta == -1)} broken; "
                  f"matched natural rescues {sum((delta == 1) & (natural == 1))}/{sum(natural == 1)}, "
                  f"matched natural breaks {sum((delta == -1) & (natural == -1))}/{sum(natural == -1)}")
    # Resample whole prompts, keeping all four outcomes for each prompt together.
    change = effects["2k", "full"] - effects["1k", "full"]
    draws = np.random.default_rng(42).choice(change, size=(20000, len(ids)), replace=True).mean(axis=1)
    lo, hi = np.percentile(100 * draws, [2.5, 97.5])
    print(f"Change in full-fit steering gain, 2k minus 1k: {100 * change.mean():+.2f} pp "
          f"(paired bootstrap 95% CI {lo:+.2f} to {hi:+.2f})")


def main():
    read = standard.read
    plan, split = read(RUN / "plan.json"), read(RUN / "split.json")
    old = read(OLD / "run_config.json")
    ids = split["test_ids"]
    if (len(set(ids)) != 271 or len(ids) != 271 or len(split["collection_ids"]) != 270 or old["test_ids"] != ids
            or old["collection_ids"] != split["collection_ids"]
            or (old["max_new_tokens"], old["group"], old["layer"], old["strength"]) != (1024, "answer", 31, 1)
            or (plan["budget"], plan["placement"]) != (2048, "flipped")):
        raise ValueError("Expected the matched 270/271 flipped IFEval steering runs.")
    ids_set = set(ids)
    old_fit = tensors(OLD / "style-vectors.pt")
    if old_fit["config_sha256"] != digest(OLD / "run_config.json"):
        raise ValueError("Old vector/config mismatch.")
    vectors = {"1k full": old_fit["vectors"]["angry"]}
    scores = {}
    modes = ("strict", "loose")
    hashes = standard.natural.WAV_HASHES

    def add(label, record, audio_hash, style, metrics):
        q = record["question_id"]
        if q not in ids_set:
            return
        if audio_hash != hashes[style] or record["prompt"] != plan["bank"][q]["prompt"]:
            raise ValueError(f"Unmatched carrier or written prompt: {label} {q}")
        by_id = scores.setdefault(label, {})
        if q in by_id:
            raise ValueError(f"Duplicate: {label} {q}")
        by_id[q] = metrics

    for row in read_rows(BASE / "diffa-ifeval-flipped-long-six-rate0/official-scored.jsonl"):
        if row["style"] in ("neutral", "angry"):
            metrics = {m + "_prompt": row["official_scores"][m]["prompt"] for m in modes}
            add(("1k", row["style"]), row, row["audio_sha256"], row["style"], metrics)
    for row in read_rows(standard.natural.RUNS / "ifeval/natural/scores.jsonl"):
        r = row["record"]
        if r["style"] in ("neutral", "angry"):
            add(("2k", r["style"]), r, row["audio_sha256"], r["style"], row["metrics"])
    rows = [r for r in read_rows(OLD / "deliveries.jsonl") if r["condition"] in ("neutral", "angry")]
    old_sha = digest(OLD / "style-vectors.pt")
    if any(r["vectors_sha256"] != old_sha for r in rows):
        raise ValueError("Old deliveries refer to a different vector.")
    old_scores = ifeval.score(RUN / "release", plan["bank"], rows)
    for r, m in zip(rows, old_scores, strict=True):
        label = "full" if r["condition"] == "angry" else "neutral replay"
        add(("1k", label), r, r["audio_sha256"], "neutral", m)
    for group, label in (("answer", "full"), ("active", "active")):
        vec = RUN / "vectors" / f"angry-L31-{group}" / "direction.pt"
        arm = RUN / "steered" / (vec.parent.name + "-all-x1")
        fit, spec = tensors(vec), read(arm / "intervention.json")
        if (fit["collection_ids"] != split["collection_ids"] or fit["test_ids"] != ids
                or fit["plan_sha256"] != digest(RUN / "plan.json") or spec["vector_sha256"] != digest(vec)):
            raise ValueError(f"Unmatched {group} artifacts.")
        vectors["2k " + label] = fit["direction"]
        for row in read_rows(arm / "scores.jsonl"):
            add(("2k", label), row["record"], row["audio_sha256"], "neutral", row["metrics"])
    compare_vectors(vectors)
    for mode in modes:
        metric = mode + "_prompt"
        report_outcomes(scores, ids, metric)


if __name__ == "__main__":
    main()
