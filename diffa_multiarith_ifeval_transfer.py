"""Use the spoken IFEval angry vector at fixed x1 on the 30 MultiArith pilot recordings."""
import argparse
import json
import os
from zipfile import ZipFile

import torch

import diffa_multiarith_angry_gap as pilot
from v2.benchmarks import multiarith
from v2.diffa import Diffa
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = pilot.OUT / "ifeval-L0-semantic-x1"
VECTOR = ROOT / "data/ifeval_spoken_steering/angry-L0-semantic/direction.pt"


def response_path(row):
    return OUT / "answers" / f"{row['id']}-{row['style']}.json"


def run():
    plan, within = pilot.prepare()
    fit = torch.load(VECTOR, map_location="cpu", weights_only=True)
    if ((fit["benchmark"], fit["model"], fit["emotion"], fit["layer"], fit["group"])
            != ("ifeval", "diffa", "angry", 0, "semantic") or fit["checkpoint"] != within["checkpoint"]):
        raise ValueError("Incompatible source direction or model revision.")
    direction = fit["direction"].float()
    if direction.shape != (4096,) or not direction.isfinite().all() or direction.norm() == 0:
        raise ValueError("Invalid IFEval direction.")
    if any(not pilot.answer_path(r).exists() for r in plan["tests"]):
        raise ValueError("Run on the Phi checkout containing the 30 completed MultiArith controls.")
    freeze(OUT / "settings.json", dict(source=digest(VECTOR), strength=1, layer=0, group="semantic",
           schedule="all", target_settings=digest(pilot.OUT / "settings.json"),
           controls={r["id"]: digest(pilot.answer_path(r)) for r in plan["tests"]}))
    pending = [r for r in plan["tests"] if not response_path(r).exists()]
    if pending:
        print(f"{len(pending)} transfer generations pending. Waiting for shared GPU.", flush=True)
        with gpu(), torch.inference_mode():
            model = Diffa(plan["budget"], group="semantic")
            if model.checkpoint != fit["checkpoint"]:
                raise ValueError("Loaded model differs from the fitted model.")
            for i, r in enumerate(pending, 31-len(pending)):
                with model.steer(0, direction, 1.0):
                    answer = model.generate(pilot.OUT / "audio" / r["file"], plan["prompt"])
                write_json(response_path(r), answer)
                print(f"{i}/30 {r['id']} {r['style']}", flush=True)
    summary(plan)


def summary(plan):
    batch, bank = [], {}
    matched = [r for r in plan["tests"] if response_path(r).exists()]
    print(f"{len(matched)}/30 transfer responses.", flush=True)
    if not matched:
        return
    for r in matched:
        original = json.loads(pilot.answer_path(r).read_text())
        transferred = json.loads(response_path(r).read_text())["response"]
        bank[r["id"]] = r["example"]
        for arm, text in (("unsteered", original["unsteered"]), ("within", original["fixed"]),
                          ("transfer", transferred)):
            batch.append(dict(question_id=r["id"], arm=arm, response=text))
    scored = multiarith.score(OUT / "harness", bank, batch)
    scores = {r["id"]: {} for r in matched}
    for r, metrics in zip(batch, scored, strict=True):
        scores[r["question_id"]][r["arm"]] = metrics
    write_json(OUT / "scores.json", scores)
    for style in (*pilot.STYLES, "all"):
        ids = [r["id"] for r in matched if style == "all" or r["style"] == style]
        if not ids:
            continue
        eligible = [q for q in ids if not scores[q]["unsteered"][pilot.PRIMARY]]
        within = {q for q in eligible if scores[q]["within"][pilot.PRIMARY]}
        transfer = {q for q in eligible if scores[q]["transfer"][pilot.PRIMARY]}
        print(f"{style}: {len(eligible)}/{len(ids)} starting failures. "
              f"MultiArith x1 rescued {len(within)}, IFEval x1 rescued {len(transfer)}; "
              f"both {len(within & transfer)}, within only {len(within-transfer)}, "
              f"transfer only {len(transfer-within)}.")
        strict = [sum(scores[q][arm]["strict-match"] for q in ids) for arm in ("unsteered","within","transfer")]
        print(f"  Strict passes (unsteered / within / transfer): {strict[0]} / {strict[1]} / {strict[2]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "run", "summary"])
    action = parser.parse_args().action
    if not os.environ.get("HF_HOME") and (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ["HF_HOME"] = str(ROOT.parent / ".hf_home")
    if action == "start":
        pilot.start(OUT, __file__, "IFEval to MultiArith transfer")
    elif action == "run":
        with lock(OUT / ".lock"):
            run()
    else:
        with ZipFile(pilot.DATA / "angry-gap-pilot.zip") as bundle:
            summary(json.loads(bundle.read("plan.json")))
