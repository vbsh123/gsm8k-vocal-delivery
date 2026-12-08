"""Steer the 2k flipped IFEval decoder with the frozen 1k angry full-buffer direction."""
import argparse
import os

import torch

from diffa_ifeval_budget_diagnosis import OLD, tensors
from diffa_ifeval_first_1024 import BUDGET, LAYER, RUN, controls
from run_queues import if_overnight as original
from v2.benchmarks import ifeval
from v2.diffa import Diffa
from v2.experiment import row_id
from v2.recordings import clip_path
from v2.scoring import paired
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/diffa-ifeval-2k-frozen-1k-angry"


def match_norm(source, reference):
    if source.ndim != 1 or source.shape != reference.shape:
        raise ValueError("The two L31 directions must have the same width.")
    norms = torch.stack([v.double().norm() for v in (source, reference)])
    if not torch.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Expected finite, nonzero vector norms.")
    return (source.double() * (norms[1] / norms[0])).to(reference.dtype)


def experiment():
    plan, fit, records, full, config = controls()
    path = OLD / "run_config.json"
    old = original.read(path)
    weights = OLD / "style-vectors.pt"
    saved = tensors(weights)
    if ((old["task"], old["protocol"], old["max_new_tokens"], old["layer"], old["group"]) !=
            ("ifeval", "diffa-flipped-full-answer-x1-v1", 1024, LAYER, "answer")
            or old["model_revisions"] != fit["checkpoint"]
            or old["collection_ids"] != saved["collection_ids"]
            or any(old[key] != fit[key] for key in ("collection_ids", "test_ids"))
            or saved["config_sha256"] != digest(path)):
        raise ValueError("The 1k and 2k fits must share the checkpoint and the 270/271 split.")
    vector = match_norm(saved["vectors"]["angry"], fit["direction"])
    settings = dict(source_vector_sha256=digest(weights), source_config_sha256=digest(path),
                    evaluation_plan_sha256=config["plan"], reference_vector_sha256=config["vector"],
                    reference_scores_sha256=config["full_scores"], layer=LAYER,
                    schedule="all", group="answer", strength=1, evaluation_budget=BUDGET)
    return plan, fit, records, full, vector, settings


def run():
    plan, fit, records, full, direction, settings = experiment()
    freeze(OUT / "settings.json", settings)
    pending = []
    for record in records:
        key = row_id(record)
        path = OUT / "answers" / (key + ".json")
        if not path.exists():
            pending.append((record, path))
    print(f"{len(pending)}/{len(records)} matched prompts pending.", flush=True)
    if not pending:
        return
    clips = {r["clip"]: clip_path(RUN, r["clip"]) for r, _ in pending}
    hashes = {clip: digest(wav) for clip, wav in clips.items()}
    receipt = digest(OUT / "settings.json")
    with gpu(), torch.inference_mode():
        model = Diffa(BUDGET)
        if model.settings != original.read(RUN / "model.json") or model.checkpoint != fit["checkpoint"]:
            raise ValueError("The evaluation decoder differs from the archived 2k control.")
        for i, (r, path) in enumerate(pending, len(records) - len(pending) + 1):
            if hashes[r["clip"]] != full[row_id(r)]["audio_sha256"]:
                raise ValueError("The neutral carrier differs from the control.")
            with model.steer(LAYER, direction, 1.0):
                answer = model.generate(clips[r["clip"]], r["prompt"])
            metrics, = ifeval.score(RUN / "release", plan["bank"], [dict(r, response=answer["response"])])
            write_json(path, dict(record=r, settings_sha256=receipt, metrics=metrics, **answer))
            print(f"{i}/{len(records)} {r['question_id']}", flush=True)


def summary():
    files = sorted((OUT / "answers").glob("*.json"))
    print(f"{len(files)}/271 answers scored with the frozen 1k direction at 2k.")
    if not files:
        return
    _, _, _, full, _, settings = experiment()
    if original.read(OUT / "settings.json") != settings:
        raise ValueError("Saved results and controls differ.")
    receipt = digest(OUT / "settings.json")
    neutral = original.reference()["tasks"]["ifeval"]["neutral"]
    scored = {}
    for file in files:
        answer = original.read(file)
        if answer["settings_sha256"] != receipt or answer["record"] != full[file.stem]["record"]:
            raise ValueError(f"Unmatched answer at {file}")
        scored[file.stem] = answer["metrics"]
    for metric in ("strict_prompt", "loose_prompt"):
        edited = [s[metric] for s in scored.values()]
        print(f"{metric}: frozen 1k direction {sum(edited)}/{len(edited)}")
        for label, base in (("neutral", [neutral[k][metric] for k in scored]),
                            ("2k-fit ×1", [full[k]["metrics"][metric] for k in scored])):
            stats = paired(list(zip(base, edited, strict=True)))
            print(f"  vs {label} ({sum(base)} passes): {stats['wins']} rescued / "
                  f"{stats['losses']} broken, {stats['gain_pp']:+.2f} pp, "
                  f"exact p={stats['mcnemar_exact_p']:.4g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "start":
        from diffa_multiarith_angry_gap import start
        start(OUT, __file__, "Frozen 1k direction at 2k")
    else:
        if action == "run":
            with lock(OUT / "worker.lock"), lock(RUN / ".lock", wait=True):
                run()
        summary()
