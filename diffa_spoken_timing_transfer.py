"""Test whether phoneme timing mismatch predicts steering gains on unseen spoken IFEval questions."""

import argparse
from contextlib import nullcontext
from functools import partial
import gzip
import hashlib
import json
import os
from statistics import mean

import diffa_carrier_timing as timing
from diffa_carrier_timing_comparison import uniform
from run_queues.diffa_global_priority import global_priority
from v2.benchmarks import ifeval
from v2.scoring import instruction_score
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

COHORT = ROOT / "data/spoken-ifeval-timing40.json.gz"
OUT = ROOT / "outputs/diffa-spoken-ifeval-timing40"
STYLES = ("neutral", "sad")
TARGET = "terrified"
ARMS = ("uniform", "phone")
METRICS = ("strict", "loose")


def read(path):
    return json.loads(path.read_text())


def cohort():
    with gzip.open(COHORT, "rt") as stream:
        plan = json.load(stream)
    split = ROOT / "configs/ifeval-spoken508-split.json"
    if (
        digest(split) != plan["split_sha256"]
        or len(plan["cases"]) != 40
        or not plan["cases"].keys() <= set(read(split)["test_ids"])
    ):
        raise ValueError("Unexpected held-out IFEval cohort")
    return plan


def mismatch(source, target):
    bounds = [
        abs(x / source["seconds"] - y / target["seconds"])
        for lexical, a, b, c, d in timing.correspondences(source, target)
        if lexical
        for x, y in ((a, c), (b, d))
    ]
    return 100 * mean(bounds)


def cache():
    for p in (
        ROOT / "outputs/v2/diffa-flipped-2048/ifeval/release",
        ROOT / "external/ifeval",
        OUT / "release",
    ):
        if (p / "instruction_following_eval/evaluation_lib.py").is_file():
            return p
    return OUT / "release"


def answer(q, style, arm):
    return OUT / "answers" / q / f"{style}-{arm}.json"


def wav(q, style):
    return OUT / "audio" / "ifeval" / f"{q}-{style}.wav"


def freeze_setup(plan):
    from diffa_angry_style_probe import stage_recordings

    bundle = ROOT.parent / "spoken-ifeval-timing40-audio.zip"
    if bundle.is_file():
        os.environ.setdefault("DIFFA_STYLE_AUDIO_DIR", str(bundle))
    stage_recordings(
        dict(tasks={"ifeval": {q: c["files"] for q, c in plan["cases"].items()}}),
        OUT / "audio",
    )
    freeze(
        OUT / "setup.json",
        dict(
            cohort_sha256=digest(COHORT),
            budget=plan["budget"],
            prompt=plan["prompt"],
            arms=list(ARMS),
            native_validation_questions=list(plan["cases"])[:2],
        ),
    )
    release = cache()
    ifeval.release(release)
    return ifeval.official_scorer(release)


def measure(model, plan, q, style, arm, evaluator, edit=None):
    from diffa_learned_semantic import intervention

    path = answer(q, style, arm)
    if path.exists():
        row = read(path)
        if [row["question_id"], row["style"], row["arm"]] != [q, style, arm]:
            raise ValueError(f"Unexpected result in {path}")
        return row
    case = plan["cases"][q]
    with intervention(edit, model.model.config.prompt_size) if edit else nullcontext():
        output = model.generate(wav(q, style), plan["prompt"])
    scores = instruction_score(case["item"], output["response"], evaluator)
    row = dict(question_id=q, style=style, arm=arm, metrics=scores, **output)
    write_json(path, row)
    print(q, style, arm, flush=True)
    return row


def run(plan):
    import torch
    from diffa_ifeval_semantic_replay import inputs
    from v2.diffa import Diffa

    evaluator = freeze_setup(plan)
    qs = list(plan["cases"])
    mode_path = OUT / "native-mode.json"
    if mode_path.is_file():
        mode = read(mode_path)["source"]
        if all(
            answer(q, s, a).is_file() for q in qs for s in STYLES for a in ARMS
        ) and (
            mode == "archived"
            or all(
                answer(q, s, "native").is_file() for q in qs for s in (*STYLES, TARGET)
            )
        ):
            return
    with global_priority(), gpu(), torch.inference_mode():
        model = Diffa(plan["budget"])
        if model.checkpoint != plan["checkpoint"]:
            raise ValueError("Model revisions differ from the archived controls")
        freeze(OUT / "model.json", model.settings)
        # Reuse the frozen natural scores only if paired replay matches both text and official checks.
        matched = True
        for q in qs[:2]:
            for s in (*STYLES, TARGET):
                row = measure(model, plan, q, s, "native", evaluator)
                ref = plan["cases"][q]["native"][s]
                matched &= (
                    hashlib.sha256(row["response"].encode()).hexdigest()
                    == ref["text_sha256"]
                    and row["metrics"] == ref["scores"]
                )
        mode = "archived" if matched else "replayed"
        freeze(mode_path, dict(source=mode))
        print(f"Natural score source: {mode}.", flush=True)
        for q, c in plan["cases"].items():
            if mode == "replayed":
                for s in (*STYLES, TARGET):
                    measure(model, plan, q, s, "native", evaluator)
            if all(answer(q, s, a).exists() for s in STYLES for a in ARMS):
                continue
            ref = inputs(model, wav(q, TARGET), plan["prompt"])["speech_embeds"][
                :, model.model.config.prompt_size :
            ]
            for s in STYLES:
                measure(
                    model,
                    plan,
                    q,
                    s,
                    "uniform",
                    evaluator,
                    partial(uniform, length=ref.shape[1]),
                )
                edit = partial(
                    timing.edit_sequence,
                    target=ref,
                    source_clip=c["clips"][s],
                    target_clip=c["clips"][TARGET],
                    arm="timing-only",
                )
                measure(model, plan, q, s, "phone", evaluator, edit)


def summary(plan):
    rows = {s: [] for s in STYLES}
    count = sum(
        answer(q, s, a).exists() for q in plan["cases"] for s in STYLES for a in ARMS
    )
    print(f"Spoken IFEval: {count}/160 edited answers saved.", flush=True)
    if not (OUT / "native-mode.json").exists():
        return
    mode = read(OUT / "native-mode.json")["source"]
    for q, c in plan["cases"].items():
        for s in STYLES:
            if not all(answer(q, s, a).exists() for a in ARMS):
                continue

            def natural(style):
                if mode == "archived":
                    return c["native"][style]["scores"]
                return read(answer(q, style, "native"))["metrics"]

            arms = dict(
                native=natural(s),
                terrified=natural(TARGET),
                **{a: read(answer(q, s, a))["metrics"] for a in ARMS},
            )
            rows[s].append(
                dict(
                    question=q,
                    gap=mismatch(c["clips"][s], c["clips"][TARGET]),
                    arms=arms,
                )
            )
    print(f"Natural controls: {mode}. Only matched arms enter the comparison.")
    for metric in METRICS:
        for s, group in rows.items():
            if not group:
                continue
            flags = [
                [
                    int(r["arms"][a][metric]["prompt"])
                    for a in ("native", "uniform", "phone", "terrified")
                ]
                for r in group
            ]
            rates = [100 * mean(col) for col in zip(*flags)]
            print(
                f"{metric} {s} N={len(flags)}: native {rates[0]:.1f}%, uniform {rates[1]:.1f}%, phone {rates[2]:.1f}%, terrified {rates[3]:.1f}%"
            )
            for name, j in [("native", 0), ("uniform", 1)]:
                wins = sum(f[2] > f[j] for f in flags)
                losses = sum(f[2] < f[j] for f in flags)
                print(
                    f"  phone vs {name}: {wins} rescued / {losses} broken, {100 * (wins - losses) / len(flags):+.2f} pp"
                )
            eligible = [f for f in flags if not f[0] and f[3]]
            print(
                f"  Terrified-only recovered: uniform {sum(f[1] for f in eligible)}/{len(eligible)}, phone {sum(f[2] for f in eligible)}/{len(eligible)}"
            )
    if all(len(g) == 40 for g in rows.values()):
        results = association(rows)
        write_json(
            OUT / "results.json",
            dict(
                cohort_sha256=digest(COHORT),
                native_source=mode,
                rows=rows,
                association=results,
            ),
        )
        for contrast, groups in results.items():
            for label, v in groups.items():
                print(
                    f"  Strict {contrast}, {label}: slope {v['slope']:+.2f} gain pp per 1 pp timing mismatch; paired-question bootstrap 95% CI {v['ci95']}"
                )


def association(rows):
    import numpy as np

    # Resample whole questions. Center gap and gain within each style for the shared slope.
    if [r["question"] for r in rows["neutral"]] != [r["question"] for r in rows["sad"]]:
        raise ValueError("The two styles must share the same questions")
    gap = np.array([[r["gap"] for r in rows[s]] for s in STYLES])
    n = gap.shape[1]
    draws = np.random.default_rng(42).integers(0, n, size=(10000, n))
    picks = np.vstack([np.arange(n), draws])
    results = {}
    for control in ("uniform", "native"):
        gain = np.array(
            [
                [
                    100
                    * (
                        int(r["arms"]["phone"]["strict"]["prompt"])
                        - int(r["arms"][control]["strict"]["prompt"])
                    )
                    for r in rows[s]
                ]
                for s in STYLES
            ]
        )
        x = gap[:, picks]
        x = x - x.mean(axis=-1, keepdims=True)
        y = gain[:, picks]
        numerator = (x * (y - y.mean(axis=-1, keepdims=True))).sum(-1)
        denominator = (x * x).sum(-1)
        groups = {}
        for label, index in [
            ("neutral", [0]),
            ("sad", [1]),
            ("both within-style", [0, 1]),
        ]:
            den = denominator[index].sum(0)
            if den[0] <= 0:
                raise ValueError("No variation in mismatch")
            slopes = numerator[index].sum(0)[den > 0] / den[den > 0]
            ci = np.percentile(slopes[1:], [2.5, 97.5]).round(2).tolist()
            groups[label] = dict(slope=float(slopes[0]), ci95=ci)
        results["phone-minus-" + control] = groups
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "start":
        from diffa_multiarith_angry_gap import start

        start(OUT, __file__, "Priority spoken IFEval timing pilot")
    else:
        plan = cohort()
        if action == "run":
            with lock(OUT / "worker.lock"):
                run(plan)
        summary(plan)
