"""Compare adaptive and fixed L0 semantic steering on held-out spoken IFEval failures."""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import math
import os
from statistics import mean
from unittest.mock import patch
from zipfile import ZipFile

import torch

from v2.benchmarks import ifeval
from v2.diffa import Diffa
from v2.scoring import instruction_score
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, write_json

DATA = ROOT / "data/ifeval_spoken_steering"
BUNDLE = DATA / "angry-gap-pilot.zip"
VECTOR = DATA / "angry-L0-semantic/direction.pt"
OUT = ROOT / "outputs/diffa-ifeval-angry-gap"
STYLES = ("neutral", "sad", "happy")


def project_to_target(hidden, unit, target):
    """Shift each semantic token equally, matching the mean projection on one axis."""
    current = (hidden.float().mean(dim=1) * unit).sum(dim=-1)
    shift = (target - current)[:, None, None] * unit
    return hidden + shift.to(hidden.dtype)


@contextmanager
def adaptive(model, unit, target):
    from src.fast_dllm import diffa_generate as decoder

    insert = decoder.insert_audio_embedding
    span = None
    edits = 0

    def locate(text, speech, lengths):
        nonlocal span
        start = int(lengths[0].item())
        span = slice(start + model.model.config.prompt_size, start + speech.shape[1])
        return insert(text, speech, lengths)

    def edit(module, inputs, output):
        nonlocal edits
        h = output[0]
        if span is None or not (0 <= span.start < span.stop <= h.shape[1] - model.budget):
            raise ValueError("Invalid semantic span at DIFFA L0.")
        edited = h.clone()
        edited[:, span] = project_to_target(h[:, span], unit.to(device=h.device), target)
        edits += 1
        return (edited, *output[1:])

    with ExitStack() as stack:
        stack.enter_context(patch.object(decoder, "insert_audio_embedding", locate))
        stack.enter_context(model.layers[0].register_forward_hook(edit))
        yield
        if not edits:
            raise ValueError("No adaptive edits during generation.")


def prepare():
    fit = torch.load(VECTOR, map_location="cpu", weights_only=True)
    with ZipFile(BUNDLE) as z:
        plan = json.loads(z.read("plan.json"))
        train = {x["id"] for x in plan["calibration"]}
        test = {x["id"] for x in plan["tests"]}
        if (plan["direction_sha256"] != digest(VECTOR) or fit["group"] != "semantic"
                or fit["layer"] != 0 or fit["emotion"] != "angry" or fit["model"] != "diffa"
                or not train <= set(fit["collection_ids"]) or test & set(fit["collection_ids"])
                or len(train) != 32 or len(test) != 30 or plan["revision"] != ifeval.REVISION):
            raise ValueError("Incompatible pilot, scoring revision or fit split.")
        for st in STYLES:
            cases = [x for x in plan["tests"] if x["style"] == st]
            if len(cases) != 10 or any(x["natural_scores"]["strict"]["prompt"] or
                                       not x["natural_angry_scores"]["strict"]["prompt"] for x in cases):
                raise ValueError(f"Invalid strict angry-win cohort for {st}.")
        freeze(OUT / "settings.json", dict(bundle=digest(BUNDLE), direction=digest(VECTOR),
               protocol="diffa-L0-semantic-angry-gap-v1", target="mean of per-question forward means"))
        for row in plan["calibration"] + plan["tests"]:
            path = OUT / "audio" / row["file"]
            if not path.exists():
                atomic_bytes(path, z.read(row["file"]))
            if digest(path) != row["sha256"]:
                raise ValueError(f"Recording differs for {path}.")
    return plan, fit


def calibrate(model, plan, unit, out):
    projections = []
    for row in plan["calibration"]:
        path = out / "calibration" / (row["id"] + ".json")
        if not path.exists():
            with model.capture(0) as trace:
                model.generate(out / "audio" / row["file"], plan["prompt"])
            projection = float(torch.stack(trace).mean(dim=0).dot(unit))
            if not math.isfinite(projection):
                raise ValueError("Invalid angry projection.")
            write_json(path, dict(id=row["id"], forwards=len(trace), projection=projection))
        projections.append(json.loads(path.read_text())["projection"])
        print(f"Angry target: {len(projections)}/32 recordings", flush=True)
    target = mean(projections)
    freeze(out / "target.json", dict(projection=target, recordings=len(projections)))
    return target


def generate_arms(model, audio, prompt, vec, unit, target):
    def generate():
        return model.generate(audio, prompt)["response"]

    responses = {"unsteered": generate()}
    with model.steer(0, vec, 1.0):
        responses["fixed"] = generate()
    with adaptive(model, unit, target):
        responses["adaptive"] = generate()
    return responses


def run():
    plan, fit = prepare()
    cache = ROOT / "outputs/v2/ifeval-spoken-acoustic-pilot/release"
    ifeval.release(cache)
    scorer = ifeval.official_scorer(cache)
    vec = fit["direction"].float()
    if vec.ndim != 1 or not vec.isfinite().all() or vec.norm() == 0:
        raise ValueError("Invalid L0 semantic direction.")
    unit = vec / vec.norm()
    cases = [r for r in plan["tests"] if not result_path(r).exists()]
    if not cases:
        return
    with gpu(), torch.inference_mode():
        model = Diffa(plan["budget"], group="semantic")
        if model.checkpoint != fit["checkpoint"]:
            raise ValueError("DIFFA checkpoint differs from the frozen direction.")
        target = calibrate(model, plan, unit, OUT)
        for row in cases:
            responses = generate_arms(model, OUT / "audio" / row["file"], plan["prompt"], vec, unit, target)
            scores = {k: instruction_score(row["example"], v, scorer) for k,v in responses.items()}
            exact = sha256(responses["unsteered"].encode()).hexdigest() == row["natural_answer_sha256"]
            write_json(result_path(row), dict(id=row["id"], style=row["style"], responses=responses,
                       scores=scores, baseline_text_reproduced=exact))
            print(f"{row['id']} {row['style']} complete", flush=True)


def result_path(row):
    return OUT / "answers" / f"{row['id']}-{row['style']}.json"


def summary():
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "answers").glob("*.json"))]
    print(f"{len(rows)}/30 cases complete.")
    for style in STYLES:
        group = [r for r in rows if r["style"] == style]
        failures = [r for r in group if not r["scores"]["unsteered"]["strict"]["prompt"]]
        if not group:
            continue
        fixed = {r["id"] for r in failures if r["scores"]["fixed"]["strict"]["prompt"]}
        adapted = {r["id"] for r in failures if r["scores"]["adaptive"]["strict"]["prompt"]}
        exact = sum(r["baseline_text_reproduced"] for r in group)
        print(f"{style}: reproduced {len(failures)}/{len(group)} strict failures ({exact} exact texts). "
              f"Rescued: fixed {len(fixed)}, adaptive {len(adapted)}, both {len(fixed & adapted)}, "
              f"adaptive only {len(adapted - fixed)}, fixed only {len(fixed - adapted)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "summary"])
    action = parser.parse_args().action
    if action != "summary":
        if not os.environ.get("HF_HOME") and (ROOT.parent / ".hf_home/hub").is_dir():
            os.environ["HF_HOME"] = str(ROOT.parent / ".hf_home")
        with lock(OUT / ".lock"):
            if action == "run":
                run()
            else:
                prepare()
                print("Verified 32 calibration recordings and 30 held-out starting recordings.")
    summary()
