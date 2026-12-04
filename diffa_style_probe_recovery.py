"""Test the frozen IFEval style probe on natural angry wins, ten per starting style."""
import argparse
from contextlib import ExitStack
import json
import os
import random
import subprocess

import torch

import diffa_style_probe_overnight as pilot
from v2.benchmarks import multiarith
from v2.diffa import Diffa
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

DATA = ROOT / "data/diffa_style_probe/multiarith-angry-wins.json"
OUT = pilot.probe.OUT / "angry-wins"
STYLES = ("neutral", "sad", "happy", "terrified")
METRIC = "flexible-numeric"
LIMIT = 10


def select(bank, previous, natural_score):
    selected = {}
    for style in STYLES:
        candidates = sorted(bank)
        random.Random(42).shuffle(candidates)
        # All previously scored natural answers can be screened without generation.
        # Within each tier the order is seeded and independent of steering outcomes.
        candidates.sort(key=lambda q: style not in bank[q]["natural"] and (q, style) not in previous)
        cohort = []
        for q in candidates:
            angry = previous.get((q, "angry"))
            angry_correct = angry["unsteered"][METRIC] if angry else bank[q]["natural"]["angry"]
            if not angry_correct:
                continue
            row = previous.get((q, style))
            if row:
                correct = row["unsteered"][METRIC]
            elif style in bank[q]["natural"]:
                correct = bank[q]["natural"][style]
            else:
                correct = natural_score(q, style)[METRIC]
            if not correct:
                cohort.append(q)
                if len(cohort) == LIMIT:
                    break
        selected[style] = cohort
    return selected


def summary():
    path = OUT / "cohort.json"
    if not path.exists():
        print(f"Awaiting cohort selection. {len(list((OUT/'screen').glob('*.json')))} additional natural scores saved.")
        return
    for style, ids in json.loads(path.read_text()).items():
        measured = {}
        for q in ids:
            path = OUT / "results" / f"{q}-{style}.json"
            if path.exists():
                measured[q] = json.loads(path.read_text())["metrics"][METRIC]
        wins = [q for q in measured if measured[q]]
        print(f"{style}: {len(measured)}/{len(ids)} scored; {len(wins)} rescued of {len(measured)} measured.")
        print("  Selected: " + ", ".join(ids))
        print("  Rescued: " + (", ".join(wins) or "—"))


def prepare():
    if not (pilot.OUT / "complete.json").is_file():
        raise ValueError("Run on the Phi checkout with the completed 150-recording probe pilot.")
    source = json.loads(DATA.read_text())
    settings = json.loads((pilot.OUT / "settings.json").read_text())
    bank = source["bank"]
    if (source["plan"] != digest(pilot.probe.PLAN) or settings["plan"] != source["plan"]
            or settings["method"] != "paired-ridge" or settings["layer"] != 0
            or settings["group"] != "semantic" or settings["schedule"] != "all"
            or source["prompt"] != settings["prompt"] or source["budget"] != settings["budget"]
            or any(settings["strengths"][s] != 1 for s in STYLES)):
        raise ValueError("The historical natural scores and completed pilot must match the L0 ×1 protocol.")
    score_paths = sorted((pilot.OUT / "scores").glob("*.json"))
    previous = {}
    for path in score_paths:
        row = json.loads(path.read_text())
        previous[row["question_id"], row["style"]] = row
    if set(previous) != {(q,s) for q in json.loads(pilot.BANK.read_text()) for s in pilot.STYLES}:
        raise ValueError("Missing original pilot scores.")
    direction_path = pilot.OUT / "direction.pt"
    freeze(OUT / "settings.json", dict(version=1, bank=digest(DATA), settings=digest(pilot.OUT / "settings.json"),
           direction=digest(direction_path), scores={p.name:digest(p) for p in score_paths}, seed=42, limit=LIMIT))
    direction = torch.load(direction_path, weights_only=True, map_location="cpu")
    audio_plan = json.loads(pilot.probe.PLAN.read_text())["tasks"]["multiarith"]
    return bank, settings, previous, direction, audio_plan


def run():
    bank, settings, previous, direction, audio_plan = prepare()
    with ExitStack() as stack:
        model = None

        def generate(q, style, edited):
            nonlocal model
            path = pilot.probe.OUT / "audio" / "multiarith" / f"{q}-{style}.wav"
            if digest(path) != audio_plan[q][style][1]:
                raise ValueError(f"Unexpected recording: {path}")
            if model is None:
                print("Waiting for shared GPU.", flush=True)
                stack.enter_context(gpu())
                stack.enter_context(torch.inference_mode())
                model = Diffa(settings["budget"], group="semantic")
                if model.checkpoint != settings["checkpoint"]:
                    raise ValueError("Mismatched checkpoint.")
            with ExitStack() as hooks:
                if edited:
                    hooks.enter_context(model.steer(settings["layer"], direction, 1.0))
                return model.generate(path, settings["prompt"])

        def scored(q, style, edited):
            folder = "results" if edited else "screen"
            path = OUT / folder / f"{q}-{style}.json"
            if not path.exists():
                answer = generate(q, style, edited)
                metrics, = multiarith.score(pilot.OUT / "harness", bank, [dict(question_id=q, response=answer["response"])])
                write_json(path, dict(question_id=q, style=style, answer=answer, metrics=metrics))
                print(f"{folder} {q} {style}: {metrics[METRIC]}", flush=True)
            return json.loads(path.read_text())["metrics"]

        cohort = select(bank, previous, lambda q,s: scored(q, s, False))
        freeze(OUT / "cohort.json", cohort)
        for style, ids in cohort.items():
            for q in ids:
                if (q, style) in previous:
                    freeze(OUT / "results" / f"{q}-{style}.json", dict(question_id=q, style=style,
                           source="completed pilot", metrics=previous[q,style]["intervention"]))
                else:
                    scored(q, style, True)
    write_json(OUT / "complete.json", {style:len(ids) for style, ids in cohort.items()})
    summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("summary", "start", "run", "prepare"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "summary":
        summary()
    elif action == "start":
        OUT.mkdir(parents=True, exist_ok=True)
        log = OUT / "priority.log"
        with log.open("a") as stream:
            launcher = subprocess.Popen(["bash", "phi_angry_gap_priority.sh", "recovery"],
                                        cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"Recovery priority launcher PID {launcher.pid}. Log: {log}")
    elif action == "prepare":
        prepare()
    else:
        with lock(OUT / ".lock"):
            run()
