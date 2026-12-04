"""Apply the frozen paired-SVD connector edit to the existing ten sad MultiArith failures."""

import argparse
import json
import os

import torch

import diffa_angry_paired_svd as svd
import diffa_style_probe_recovery as recovery
from v2.benchmarks import multiarith
from v2.diffa import Diffa
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = svd.OUT / "sad-angry-wins"
METRIC = recovery.METRIC


def read(path):
    return json.loads(path.read_text())


def load_fit():
    artifact = svd.OUT / "subspace.pt"
    fit = torch.load(artifact, map_location="cpu", weights_only=True)
    if fit["plan"] != digest(svd.OUT / "plan.json"):
        raise ValueError("Paired SVD fit and source plan differ")
    return artifact, fit


def prepare():
    ids = read(recovery.OUT / "cohort.json")["sad"]
    source = read(recovery.DATA)
    manifest = read(svd.prior.source.PLAN)
    if (
        len(ids) != len(set(ids))
        or len(ids) != 10
        or source["metric"] != METRIC
        or source["plan"] != digest(svd.prior.source.PLAN)
        or source["budget"] != multiarith.BUDGET
        or source["prompt"] != multiarith.INSTRUCTION
    ):
        raise ValueError("Cohort, source scores or MultiArith recipe differ")
    bank = {q: source["bank"][q] for q in ids}
    for q, item in bank.items():
        if item["natural"]["angry"] is not True or item["natural"]["sad"] is not False:
            raise ValueError(f"Expected a natural angry pass and sad failure for {q}")
        if digest(audio_path(q)) != manifest["tasks"]["multiarith"][q]["sad"][1]:
            raise ValueError(f"Unexpected sad recording for {q}")
    artifact, fit = load_fit()
    freeze(
        OUT / "plan.json",
        dict(
            ids=ids,
            source_scores=digest(recovery.DATA),
            fit=digest(artifact),
            source_plan=fit["plan"],
            budget=source["budget"],
            prompt=source["prompt"],
        ),
    )
    return bank, fit, manifest["checkpoint"]


def audio_path(q):
    return svd.prior.source.OUT / "audio" / "multiarith" / f"{q}-sad.wav"


def run():
    bank, fit, checkpoint = prepare()
    run_cases(bank, fit, checkpoint, "sad", {q: audio_path(q) for q in bank}, OUT)


def run_cases(bank, fit, checkpoint, style, audio, out):
    pending = []
    for q in bank:
        target = out / "answers" / f"{q}.json"
        if target.exists():
            continue
        previous = svd.OUT / "transfer" / f"{q}-{style}.json"
        if not previous.exists():
            pending.append(q)
            continue
        row = read(previous)
        if (
            row["id"] != q
            or row["style"] != style
            or row["baseline"][METRIC] is not False
        ):
            raise ValueError(f"Earlier paired-SVD result differs from cohort for {q}")
        write_json(
            target,
            dict(id=q, response=row["response"], score=row["score"], reused=True),
        )
    if pending:
        print(f"{len(pending)} new {style} generations pending.", flush=True)
        with gpu(), torch.inference_mode():
            model = Diffa(multiarith.BUDGET)
            expected = dict(
                read(svd.prior.replay.swap.PILOT / "model.json"),
                budget=multiarith.BUDGET,
            )
            if model.checkpoint != checkpoint or model.settings != expected:
                raise ValueError("Changed DIFFA checkpoint or generation settings")
            for q in pending:
                with svd.prior.intervene(model, fit["basis"], fit["center"]):
                    text = model.generate(audio[q], multiarith.INSTRUCTION)[
                        "response"
                    ]
                (score,) = multiarith.score(
                    recovery.pilot.OUT / "harness",
                    bank,
                    [dict(question_id=q, response=text)],
                )
                write_json(
                    out / "answers" / f"{q}.json",
                    dict(id=q, response=text, score=score, reused=False),
                )
                print(
                    f"{q}: {'rescued' if score[METRIC] else 'still failed'}", flush=True
                )
    freeze(out / "complete.json", dict(total=len(bank)))


def summary():
    if not (OUT / "plan.json").exists():
        print("Awaiting preparation.")
        return
    ids = read(OUT / "plan.json")["ids"]
    rows = [
        read(OUT / "answers" / f"{q}.json")
        for q in ids
        if (OUT / "answers" / f"{q}.json").is_file()
    ]
    wins = [r["id"] for r in rows if r["score"][METRIC]]
    print(
        f"{len(rows)}/{len(ids)} scored. Numeric passes on matched cases: "
        f"natural sad 0, adaptive paired SVD {len(wins)}, natural angry {len(rows)}."
    )
    print("Rescued: " + (", ".join(wins) or "none"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "summary":
        summary()
    elif action == "prepare":
        prepare()
    else:
        with lock(OUT / ".lock"):
            run()
        summary()
