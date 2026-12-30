"""CLI shared by the benchmark scripts. Each action runs exactly one stage."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

from .azure import AZURE_EXTRA_STYLES, STYLES
from .benchmarks.written import SIZES
from .examples import CARRIER, prepare, split_ids
from .utils import lock


def main(name, argv=None):
    benchmark = import_module(f".benchmarks.{name}", package=__package__)
    parser = argparse.ArgumentParser(description=benchmark.__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for label in (
        "prepare",
        "split",
        "audio",
        "classify",
        "generate",
        "score",
        "collect",
        "steer",
        "geometry",
    ):
        stage = stages.add_parser(label)
        stage.add_argument("--run", required=True, type=Path)
        if label == "prepare":
            if name in SIZES:
                stage.add_argument("--full-delivery", action="store_true",
                                   help="Score natural audio on all questions. Steering stays held out.")
            if name == "bbh":
                stage.add_argument("--objects", choices=("three", "five", "seven"), default="three")
            stage.add_argument("--model", required=True, choices=("diffa", "kimi"))
            stage.add_argument("--placement", required=True, choices=("spoken", "flipped"))
            stage.add_argument("--kimi-audio-first", action="store_true", help="Place Kimi media before task text.")
            stage.add_argument("--bank", type=Path, help="Use a saved question bank or questions.jsonl.")
            stage.add_argument("--ids", type=Path, help="JSON list of the exact cohort IDs")
            stage.add_argument("--limit", type=int, help="Use the first N examples in the selected bank.")
            stage.add_argument(
                "--styles", nargs="+", choices=STYLES + AZURE_EXTRA_STYLES, default=["neutral", "angry"]
            )
            stage.add_argument("--unpaired", action="store_true",
                               help="Prepare deliveries without generating a neutral baseline.")
            stage.add_argument("--instruction", help="Written instruction for spoken placement.")
            stage.add_argument(
                "--carrier", default=CARRIER, help="Spoken instruction for flipped placement."
            )
            stage.add_argument("--voice", default="en-US-JennyNeural")
            stage.add_argument("--intensity", type=float, default=1.5)
            stage.add_argument(
                "--budget", type=int, help=f"Maximum answer tokens (default {benchmark.BUDGET})."
            )
        elif label == "split":
            stage.add_argument("--sweep", "--paper", dest="sweep", action="store_true",
                               help="Historical Kimi layer sweep only. Omit for the final refit.")
        elif label == "audio":
            stage.add_argument(
                "--manifest", type=Path, help="Import matching WAVs from an Azure plan.jsonl."
            )
        elif label == "score" and name == "ifeval":
            stage.add_argument("--matched", action="store_true",
                               help="Report the paper's 508 delivery and 254 steering prompts.")
        elif label == "score" and name == "multiarith":
            stage.add_argument(
                "--ready-checks", action="store_true", help="Also score the Ready prompt instructions."
            )
        elif label == "classify":
            from .classify import MODELS

            stage.add_argument("--classifier", choices=tuple(MODELS), default="emotion2vec")
            stage.add_argument("--device", default="cuda:0")
        elif label == "collect":
            stage.add_argument(
                "--split", required=True, type=Path, help="JSON with collection_ids and test_ids"
            )
            stage.add_argument("--method", choices=("mean", "divergence"), default="mean",
                               help="Use divergence for the first differing prediction in the paper.")
            stage.add_argument("--emotion", required=True)
            stage.add_argument("--layer", required=True, type=int)
            stage.add_argument(
                "--group",
                choices=("answer", "active", "acoustic", "semantic", "audio", "head"),
                default="answer",
            )
            stage.add_argument("--head", type=int, help="Kimi attention head index for --group head")
        elif label == "steer":
            stage.add_argument("--audio-style", default="neutral")
            stage.add_argument("--second-vector", type=Path)
            stage.add_argument("--second-strength", type=float, default=1.0)
            stage.add_argument("--vector", required=True, type=Path)
            stage.add_argument(
                "--transfer-split",
                type=Path,
                help="For a vector from another benchmark, use the target split JSON.",
            )
            stage.add_argument("--strength", default=1.0, type=float)
            stage.add_argument("--schedule", choices=("all", "first", "every-third"), default="all")
    args = parser.parse_args(argv)
    path = args.run / "plan.json"
    if path.is_file():
        existing = json.loads(path.read_text())
        if (
            not isinstance(existing, dict)
            or existing.get("version") != 1
            or existing.get("benchmark") != name
        ):
            parser.error("Choose a run directory prepared for this benchmark with v2.")
    if not path.exists() and args.run.exists() and any(p.name != ".lock" for p in args.run.iterdir()):
        # Failed preparation can leave a partially downloaded release to resume.
        if any(p.name not in (".lock", "release") for p in args.run.iterdir()):
            parser.error("Choose a new run directory. This one already contains other experiment data.")
    if args.stage != "prepare" and not path.is_file():
        parser.error("Prepare this run first.")
    lock_name = ".score.lock" if args.stage == "score" else ".lock"
    with lock(args.run / lock_name):
        if args.stage == "prepare":
            return prepare(benchmark, name, args)
        if not path.is_file():
            parser.error("Prepare this run first.")
        plan = json.loads(path.read_text())
        if plan["version"] != 1 or plan["benchmark"] != name:
            parser.error("This plan belongs to a different benchmark or version.")
        from . import evaluation, experiment, recordings

        if args.stage == "geometry":
            from .geometry import compare_directions

            return compare_directions(args.run)
        if args.stage == "split":
            from .examples import canonical_split

            return canonical_split(args.run, plan, paper=args.sweep)
        if args.stage == "audio":
            return recordings.audio(args.run, plan, args.manifest)
        if args.stage == "classify":
            return recordings.classify(args.run, plan, args.device, args.classifier)
        if args.stage == "generate":
            return experiment.generate(args.run, plan)
        if args.stage == "score":
            scorer = benchmark.score_ready if getattr(args, "ready_checks", False) else None
            return evaluation.evaluate(args.run, plan, benchmark, scorer=scorer,
                                       matched=getattr(args, "matched", False))
        if args.stage == "collect":
            kimi = plan["model"] == "kimi"
            groups = (
                ("answer", "audio", "head")
                if kimi
                else ("answer", "audio", "active", "acoustic", "semantic")
            )
            if args.group not in groups or not 0 <= args.layer < (28 if kimi else 32):
                parser.error("Invalid group or layer for this model.")
            if (args.group == "head") != (args.head is not None) or (
                args.head is not None and not 0 <= args.head < 28
            ):
                parser.error("Use --head 0..27 with the Kimi head group.")
            fit, test = split_ids(args.split, plan["bank"], name)
            return experiment.collect(
                args.run, plan, fit, test, args.emotion, args.layer, args.group, args.head,
                method=args.method,
            )
        if not math.isfinite(args.strength) or (plan["model"] == "diffa" and args.schedule != "all"):
            parser.error("Use a finite strength and an available model schedule.")
        target_ids = None
        if args.transfer_split:
            _, target_ids = split_ids(args.transfer_split, plan["bank"], name)
        return experiment.generate(
            args.run,
            plan,
            vector=args.vector,
            strength=args.strength,
            schedule=args.schedule,
            target_ids=target_ids,
            second_vector=args.second_vector,
            second_strength=args.second_strength,
            audio_style=args.audio_style,
        )
