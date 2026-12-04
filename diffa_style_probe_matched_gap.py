"""Vary the frozen ×1 edit size using each question's natural angry first-forward score."""
import argparse
import json
import math
import os

import torch

import diffa_style_probe_recovery as fixed
from v2.benchmarks import multiarith
from v2.diffa import Diffa
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = fixed.OUT / "matched-gap"


def prepare():
    bank, settings, _, vector, audio_plan = fixed.prepare()
    score_path = fixed.pilot.probe.OUT / "question-scores.json"
    scores = json.loads(score_path.read_text())
    table = scores["scores"][f"L{settings['layer']}-{settings['method']}"]
    scale = settings["scale"]
    if not math.isfinite(scale) or scale <= 0 or not math.isclose(vector.double().norm().item(), scale, rel_tol=1e-5):
        raise ValueError("Fixed direction must equal the source unit axis times its saved scale.")
    cohort = json.loads((fixed.OUT / "cohort.json").read_text())
    if set(cohort) != set(fixed.STYLES):
        raise ValueError("Missing fixed comparison group.")
    cases = []
    for style in fixed.STYLES:
        ids = cohort[style]
        if len(ids) != fixed.LIMIT or len(set(ids)) != len(ids):
            raise ValueError(f"Expected ten distinct fixed-run questions for {style}.")
        for q in ids:
            values = dict(zip(scores["styles"], table[q], strict=True))
            strength = (values["angry"] - values[style]) / scale
            if not math.isfinite(strength):
                raise ValueError(f"Invalid probe scores for {q}/{style}.")
            path = fixed.OUT / "results" / f"{q}-{style}.json"
            result = json.loads(path.read_text())
            if (result["question_id"], result["style"]) != (q, style):
                raise ValueError(f"Fixed result differs from cohort: {path}")
            cases.append(dict(q=q, style=style, strength=strength, angry_score=values["angry"],
                              start_score=values[style], fixed_pass=result["metrics"][fixed.METRIC]))
    freeze(OUT / "plan.json", dict(protocol="matched-angry-first-forward-gap-v1",
           fixed_settings=digest(fixed.OUT / "settings.json"), scores=digest(score_path), cases=cases))
    return bank, settings, vector, audio_plan, cases


def summary():
    plan = OUT / "plan.json"
    if not plan.exists():
        print("Awaiting matched-gap preparation.")
        return
    rows = []
    for case in json.loads(plan.read_text())["cases"]:
        path = OUT / "results" / f"{case['q']}-{case['style']}.json"
        if path.exists():
            rows.append((case, json.loads(path.read_text())["metrics"][fixed.METRIC]))
    print(f"{len(rows)}/40 matched-gap results. Numeric rescues on the same completed cases.")
    for style in (*fixed.STYLES, "all"):
        paired = [(c["fixed_pass"], edited) for c, edited in rows if style == "all" or c["style"] == style]
        if paired:
            print(f"{style} N={len(paired)}: fixed {sum(a for a,b in paired)}, "
                  f"matched-gap {sum(b for a,b in paired)}, "
                  f"newly rescued {sum(b and not a for a,b in paired)}, "
                  f"fixed rescues lost {sum(a and not b for a,b in paired)}.")


def run():
    bank, settings, vector, audio_plan, cases = prepare()
    pending = [c for c in cases if not (OUT / "results" / f"{c['q']}-{c['style']}.json").exists()]
    if pending:
        print(f"{len(pending)} matched-gap generations pending. Waiting for shared GPU.", flush=True)
        with gpu(), torch.inference_mode():
            model = Diffa(settings["budget"], group=settings["group"])
            if model.checkpoint != settings["checkpoint"]:
                raise ValueError("DIFFA checkpoint differs from the fixed run.")
            for case in pending:
                q, style = case["q"], case["style"]
                audio = fixed.pilot.probe.OUT / "audio" / "multiarith" / f"{q}-{style}.wav"
                if digest(audio) != audio_plan[q][style][1]:
                    raise ValueError(f"Unexpected recording: {audio}")
                with model.steer(settings["layer"], vector, case["strength"]):
                    answer = model.generate(audio, settings["prompt"])
                metrics, = multiarith.score(fixed.pilot.OUT / "harness", bank, [dict(question_id=q, response=answer["response"])])
                write_json(OUT / "results" / f"{q}-{style}.json", dict(**case, answer=answer, metrics=metrics))
                print(f"{q} {style} {case['strength']:.3f}× fixed step, correct={metrics[fixed.METRIC]}", flush=True)
    write_json(OUT / "complete.json", dict(cases=len(cases)))
    summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "summary":
        summary()
    else:
        with lock(OUT / ".lock"):
            if action == "prepare":
                prepare()
            else:
                run()
