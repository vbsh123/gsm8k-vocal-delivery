"""Apply the frozen 2048-token IFEval angry vector only to answer positions 1–1024."""
import argparse
import os
from contextlib import contextmanager
from statistics import mean

import torch

from run_queues import if_overnight as original
from run_queues.diffa_global_priority import global_priority
from v2.benchmarks import ifeval
from v2.diffa import Diffa
from v2.experiment import row_id
from v2.recordings import clip_path
from v2.scoring import paired
from v2.utils import ROOT, digest, freeze, gpu, lock, read_rows, write_json

RUN = original.RUNS["diffa"] / "ifeval"
FULL = RUN / "steered/angry-L31-answer-all-x1"
VECTOR = RUN / "vectors/angry-L31-answer/direction.pt"
OUT = ROOT / "outputs/diffa-ifeval-2048-angry-first-1024"
BUDGET, PREFIX, LAYER = 2048, 1024, 31


@contextmanager
def steer_prefix(block, direction):
    calls = 0

    def edit(module, args, output):
        nonlocal calls
        hidden = output[0]
        if hidden.ndim != 3 or hidden.size(1) < BUDGET or direction.shape != hidden.shape[-1:]:
            raise ValueError("Expected the native 2048-position answer buffer and its L31 vector.")
        edited = hidden.clone()
        edited[:, -BUDGET:-BUDGET + PREFIX] += direction.to(edited)
        calls += 1
        return (edited, *output[1:])

    with block.register_forward_hook(edit):
        yield
    if not calls:
        raise RuntimeError("L31 edit did not run.")


def controls():
    plan = original.read(RUN / "plan.json")
    sha = digest(RUN / "plan.json")
    split = original.read(RUN / "split.json")
    ids = set(split["test_ids"])
    records = [r for r in plan["records"] if r["style"] == "neutral" and r["question_id"] in ids]
    fit = torch.load(VECTOR, map_location="cpu", weights_only=True)
    spec = original.read(FULL / "intervention.json")
    vector_sha = digest(VECTOR)
    if ((plan["model"], plan["placement"], plan["budget"], plan["benchmark"]) != ("diffa", "flipped", BUDGET, "ifeval")
            or len(records) != len(ids) or len(ids) != 271
            or set(fit["test_ids"]) != ids or fit["collection_ids"] != split["collection_ids"]
            or (fit["emotion"], fit["layer"], fit["group"], fit["plan_sha256"]) != ("angry", LAYER, "answer", sha)
            or (spec["vector_sha256"], spec["strength"], spec["schedule"]) != (vector_sha, 1.0, "all")):
        raise ValueError("The completed full-buffer run differs from the expected experiment.")
    full = {row_id(x["record"]): x for x in read_rows(FULL / "scores.jsonl")}
    if set(full) != {row_id(r) for r in records}:
        raise ValueError("Incomplete full-buffer controls.")
    for r in records:
        x = full[row_id(r)]
        if x["record"] != r or x["plan_sha256"] != sha or x["audio_sha256"] != original.natural.WAV_HASHES["neutral"]:
            raise ValueError("Unmatched full-buffer control.")
    return plan, fit, records, full, dict(plan=sha, vector=vector_sha, prefix=PREFIX,
                                         full_scores=digest(FULL / "scores.jsonl"))


def run(priority=global_priority):
    plan, fit, records, full, settings = controls()
    freeze(OUT / "settings.json", settings)
    files = {}
    pending = []
    for r in records:
        key = row_id(r)
        if r["clip"] not in files:
            wav = clip_path(RUN, r["clip"])
            if digest(wav) != full[key]["audio_sha256"]:
                raise ValueError("Neutral audio differs from the full-buffer arm.")
            files[r["clip"]] = wav
        path = OUT / "answers" / (key + ".json")
        if path.exists():
            if original.read(path)["record"] != r:
                raise ValueError(f"Saved record differs at {path}")
        else:
            pending.append((r, path))
    print(f"{len(pending)}/271 pending with the original 2k vector.", flush=True)
    if not pending:
        return
    with priority(), gpu(), torch.inference_mode():
        model = Diffa(BUDGET)
        if model.settings != original.read(RUN / "model.json") or model.checkpoint != fit["checkpoint"]:
            raise ValueError("Decoder or checkpoint differs from the full-buffer arm.")
        for i, (r, path) in enumerate(pending, len(records) - len(pending) + 1):
            with steer_prefix(model.layers[LAYER], fit["direction"]):
                answer = model.generate(files[r["clip"]], r["prompt"])
            metrics, = ifeval.score(RUN / "release", plan["bank"], [dict(r, response=answer["response"])])
            write_json(path, dict(record=r, metrics=metrics, **answer))
            print(f"{i}/271 {r['question_id']}", flush=True)


def summary():
    files = sorted((OUT / "answers").glob("*.json"))
    print(f"{len(files)}/271 prefix-steered answers scored.")
    if not files:
        return
    _, _, _, full, settings = controls()
    if settings != original.read(OUT / "settings.json"):
        raise ValueError("Prefix results use different controls.")
    neutral = original.reference()["tasks"]["ifeval"]["neutral"]
    rows = [original.read(p) for p in files]
    keys = [p.stem for p in files]
    if any(full[k]["record"] != r["record"] for k, r in zip(keys, rows)):
        raise ValueError("Prefix records differ from the full-buffer arm.")
    same = sum(full[k]["response"] == r["response"] for k, r in zip(keys, rows))
    print(f"Identical answer texts vs full steering: {same}/{len(rows)}.")
    for metric in ("strict_prompt", "loose_prompt"):
        base = [neutral[k][metric] for k in keys]
        wide = [full[k]["metrics"][metric] for k in keys]
        prefix = [r["metrics"][metric] for r in rows]
        print(f"{metric} passes: neutral {sum(base)}, full {sum(wide)}, first 1024 {sum(prefix)} "
              f"({100 * mean(prefix):.1f}%).")
        for name, other in (("neutral", base), ("full", wide)):
            stats = paired(list(zip(other, prefix)))
            print(f"  vs {name}: {stats['wins']} rescued / {stats['losses']} broken, "
                  f"{stats['gain_pp']:+.2f} pp, exact p={stats['mcnemar_exact_p']:.4g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "start":
        from diffa_multiarith_angry_gap import start
        start(OUT, __file__, "Priority IFEval first-1024 steering")
    else:
        if action == "run":
            with lock(OUT / "worker.lock"):
                run()
        summary()
