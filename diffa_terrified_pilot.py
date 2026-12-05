"""Fit terrified-target edits on spoken IFEval and test 20 flipped items per IF benchmark."""

import argparse
import fcntl
import json
import os
import random
import shutil
import sys
import subprocess
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/diffa-terrified-spoken-to-flipped"
NATURAL = ROOT / "outputs/v2/diffa-flipped-2048"
TASKS = ("pbif", "ifeval", "mathif", "ifbench")
TARGET = "terrified"
STARTING = ("neutral", "angry", "happy", "sad")
# One descriptive endpoint per benchmark for the cross-benchmark mean.
ENDPOINT = {
    "pbif": "constraints",
    "ifeval": "strict_prompt",
    "mathif": "correct",
    "ifbench": "strict_prompt",
}
PYTHON = ROOT / ".venv-diffa/bin/python"


def read(path):
    return json.loads(path.read_text())


def output_root(full):
    return OUT / "full-loreft" if full else OUT


def methods(full):
    return ("loreft",) if full else ("das", "loreft")


def full_items(task, bank, excluded):
    module = import_module("v2.benchmarks." + task)
    return [
        (q, order)
        for q in sorted(set(bank) - set(excluded))
        for order in module.prompts(bank[q])
    ]


def source_plan():
    import diffa_learned_semantic as learn
    from v2.benchmarks import ifeval
    from v2.utils import digest, freeze

    manifest = read(learn.source.PLAN)
    ids = sorted(manifest["tasks"]["ifeval"])
    random.Random(42).shuffle(ids)
    if len(ids) != 254:
        raise ValueError("Incomplete source bank")
    plan = dict(
        version=1,
        train=ids[:96],
        valid=ids[96:120],
        target=TARGET,
        source_manifest=digest(learn.source.PLAN),
        checkpoint=manifest["checkpoint"],
        fit_prompt=ifeval.INSTRUCTION,
        fit_budget=ifeval.BUDGET,
        source_placement="spoken",
        rank=learn.RANK,
        bins=learn.BINS,
        lr=0.0005,
        epochs=2,
        seed=42,
    )
    freeze(OUT / "plan.json", plan)
    return plan, {
        "tasks": {
            "ifeval": {
                q: {s: manifest["tasks"]["ifeval"][q][s] for s in ("neutral", TARGET)}
                for q in plan["train"] + plan["valid"]
            }
        }
    }


def choose(task, bank, excluded):
    pool = sorted(set(bank) - set(excluded))
    rng = random.Random(42)
    ids = rng.sample(pool, 20)
    if task == "pbif":
        orders = ["tau+1", "tau-1"] * 10
        rng.shuffle(orders)
    else:
        orders = [""] * 20
    return list(zip(ids, orders, strict=True))


def prepare_task(task, source, full=False):
    from v2.flipped_budget import BANKS, CARRIER, WAV_HASHES
    from v2.utils import freeze

    module = import_module("v2.benchmarks." + task)
    run = NATURAL / task
    local = run / "plan.json"
    if local.is_file():
        plan = read(local)
        if (
            plan["benchmark"],
            plan["model"],
            plan["budget"],
            plan["placement"],
            plan["rate_offset"],
        ) != (task, "diffa", 2048, "flipped", 0):
            raise ValueError(f"Unexpected natural plan for {task}")
        bank = plan["bank"]
    else:
        original = ROOT / "outputs" / BANKS[task][0] / "run_config.json"
        bank = (
            read(original)["bank"]
            if original.is_file()
            else module.examples(OUT / task / "release")
        )
    if len(bank) != BANKS[task][1]:
        raise ValueError(f"Incomplete bank for {task}")
    exclude = source["train"] + source["valid"] if task == "ifeval" else []
    items = full_items(task, bank, exclude) if full else choose(task, bank, exclude)
    cases = [
        dict(question_id=q, order=order, prompt=module.prompts(bank[q])[order])
        for q, order in items
    ]
    spec = dict(
        task=task,
        budget=2048,
        carrier=CARRIER,
        hashes=WAV_HASHES,
        styles=list(STARTING),
        cases=cases,
        bank={q: bank[q] for q, _ in items},
    )
    freeze(output_root(full) / task / "plan.json", spec)
    return spec


def prepare_audio(source):
    import diffa_learned_semantic as learn
    from v2.flipped_budget import WAV_HASHES, carrier
    from v2.utils import atomic_bytes, digest

    learn.source.stage_recordings(source, learn.source.OUT / "audio")
    for style, h in WAV_HASHES.items():
        path = OUT / "carriers" / f"{style}.wav"
        if not path.exists():
            candidates = (NATURAL / "ifeval" / "audio").glob("*.wav")
            verified = [p for p in candidates if digest(p) == h]
            atomic_bytes(path, carrier(style, verified))
        if digest(path) != h:
            raise ValueError(f"Changed flipped {style} recording")


def stage_fit():
    import torch
    import diffa_learned_semantic as learn
    from v2.utils import gpu

    plan, recordings = source_plan()
    prepare_audio(recordings)
    if all((OUT / f"{m}.pt").is_file() for m in learn.METHODS):
        return
    with gpu():
        model = learn.Diffa(plan["fit_budget"])
        if model.checkpoint != plan["checkpoint"]:
            raise ValueError("Source checkpoint differs")
        learn.collect(model, plan, out=OUT, target=TARGET)
        learn.fit(model, plan, out=OUT, target=TARGET)
        torch.cuda.empty_cache()


def answer_path(task, q, order, style, arm, full=False):
    from v2.experiment import row_id

    key = row_id(dict(question_id=q, order=order, style=style))
    return output_root(full) / task / "answers" / arm / (key + ".json")


def saved_natural(task, r, settings, plan_hash):
    from v2.experiment import row_id
    from v2.flipped_budget import WAV_HASHES

    run = NATURAL / task
    path = run / "natural/answers" / (row_id(r) + ".json")
    if not path.exists():
        return None
    a = read(path)
    if (
        plan_hash != a["plan_sha256"]
        or settings != read(run / "model.json")
        or any(a["record"][k] != v for k, v in r.items())
        or a["audio_sha256"] != WAV_HASHES[r["style"]]
    ):
        raise ValueError(f"Natural control differs: {path}")
    return dict(
        response=a["response"],
        response_tokens=a["response_tokens"],
        origin="saved natural",
    )


def evaluate_task(task, full=False):
    import torch
    from contextlib import nullcontext
    import diffa_learned_semantic as learn
    from v2.utils import digest, freeze, gpu, write_json

    source, _ = source_plan()
    spec = prepare_task(task, source, full)
    if full:
        for style, h in spec["hashes"].items():
            if digest(OUT / "carriers" / f"{style}.wav") != h:
                raise ValueError(f"Pilot carrier changed: {style}")
    out = output_root(full) / task
    fits = {m: digest(OUT / f"{m}.pt") for m in methods(full)}
    freeze(
        out / "interventions.json",
        dict(
            source=digest(OUT / "plan.json"),
            weights=fits,
            plan=digest(out / "plan.json"),
        ),
    )
    plan_file = NATURAL / task / "plan.json"
    plan_hash = digest(plan_file) if plan_file.is_file() else None
    jobs = [
        (r, s, m)
        for r in spec["cases"]
        for s in (*STARTING, TARGET)
        for m in (("native",) if s == TARGET else ("native", *methods(full)))
    ]
    pending = [
        (r, s, m)
        for r, s, m in jobs
        if not answer_path(task, r["question_id"], r["order"], s, m, full).exists()
    ]
    if pending:
        with gpu(), torch.inference_mode():
            model = learn.Diffa(spec["budget"])
            if model.checkpoint != source["checkpoint"]:
                raise ValueError("Evaluation checkpoint differs")
            freeze(out / "model.json", model.settings)
            edits = {}
            for m in methods(full):
                fit = learn.load(OUT / f"{m}.pt")
                if fit["plan"] != digest(OUT / "plan.json"):
                    raise ValueError("Fit is from a different plan")
                edit = learn.Edit(m, fit["edit"]["center"])
                edit.load_state_dict(fit["edit"])
                edits[m] = edit.cuda().eval()
            pilot_spec = None
            if full and (OUT / task / "interventions.json").is_file():
                receipt = read(OUT / task / "interventions.json")
                prior_plan = OUT / task / "plan.json"
                if (
                    receipt["source"] != digest(OUT / "plan.json")
                    or receipt["weights"]["loreft"] != fits["loreft"]
                    or receipt["plan"] != digest(prior_plan)
                    or read(OUT / task / "model.json") != model.settings
                ):
                    raise ValueError(f"Pilot provenance differs for {task}")
                pilot_spec = read(prior_plan)
                for field in ("task", "budget", "carrier", "hashes", "styles"):
                    if pilot_spec[field] != spec[field]:
                        raise ValueError(f"Different pilot {field} for {task}")
            pilot_cases = (
                {
                    (r["question_id"], r["order"]): r["prompt"]
                    for r in pilot_spec["cases"]
                }
                if pilot_spec
                else {}
            )
            for i, (r, s, m) in enumerate(pending, 1):
                record = dict(r, style=s)
                if pilot_cases.get((r["question_id"], r["order"])) == r["prompt"]:
                    prior = answer_path(task, r["question_id"], r["order"], s, m)
                    if prior.is_file():
                        a = read(prior)
                        if a["record"] != record or a["arm"] != m:
                            raise ValueError(f"Pilot answer mismatch: {prior}")
                        write_json(
                            answer_path(task, r["question_id"], r["order"], s, m, full),
                            dict(a, origin="reused pilot"),
                        )
                        continue
                answer = (
                    saved_natural(task, record, model.settings, plan_hash)
                    if m == "native"
                    else None
                )
                if answer is None:
                    hook = (
                        learn.intervention(edits[m], model.model.config.prompt_size)
                        if m != "native"
                        else nullcontext()
                    )
                    with hook:
                        answer = model.generate(
                            OUT / "carriers" / f"{s}.wav", r["prompt"]
                        )
                    answer["origin"] = "generated"
                write_json(
                    answer_path(task, r["question_id"], r["order"], s, m, full),
                    dict(record=record, arm=m, **answer),
                )
                if i % 5 == 0:
                    print(
                        f"{task}: {len(jobs) - len(pending) + i}/{len(jobs)} answers ready",
                        flush=True,
                    )
    rows = [
        read(answer_path(task, r["question_id"], r["order"], s, m, full))
        for r, s, m in jobs
    ]
    cache = NATURAL / task / "release"
    scores = score_rows(
        task, cache if cache.is_dir() else out / "release", spec["bank"], rows
    )
    write_json(out / "scores.json", scores)
    report(task, full)


def score_rows(task, cache, bank, answers):
    module = import_module("v2.benchmarks." + task)
    metrics = module.score(
        cache, bank, [dict(a["record"], response=a["response"]) for a in answers]
    )
    return [
        dict(**a["record"], arm=a["arm"], metrics=v)
        for a, v in zip(answers, metrics, strict=True)
    ]


def report(task, full=False):
    out = output_root(full) / task
    count = (
        {"pbif": 396, "ifeval": 421, "mathif": 420, "ifbench": 300}[task]
        if full
        else 20
    )
    total = count * (1 + len(STARTING) * (1 + len(methods(full))))
    final_scores = out / "scores.json"
    if final_scores.is_file():
        rows = read(final_scores)
    else:
        # Answer files are atomically renamed into place. Snapshot the filenames once.
        files = sorted((out / "answers").glob("*/*.json"))
        print(f"{task}: {len(files)}/{total} saved or reused answers", flush=True)
        if not files:
            return
        answers = [read(f) for f in files]
        bank = read(out / "plan.json")["bank"]
        cache = NATURAL / task / "release"
        if not cache.is_dir():
            cache = out / "release"
        # The official scorer may fetch files. Keep it isolated from the running worker.
        with TemporaryDirectory() as temp:
            snapshot = Path(temp) / "release"
            if cache.is_dir():
                shutil.copytree(cache, snapshot)
            rows = score_rows(task, snapshot, bank, answers)
    by_item = defaultdict(dict)
    for r in rows:
        by_item[r["question_id"], r["order"]][r["style"], r["arm"]] = r["metrics"]
    metrics = {
        "ifeval": ("strict_prompt", "loose_prompt"),
        "ifbench": ("strict_prompt", "loose_prompt"),
        "mathif": ("hard", "soft", "correct"),
        "pbif": ("constraints", "all_seven"),
    }[task]
    for style in STARTING:
        for arm in methods(full):
            pairs = [
                item
                for item in by_item.values()
                if (style, "native") in item and (style, arm) in item
            ]
            if not pairs:
                continue
            for metric in metrics:
                base = [item[style, "native"][metric] for item in pairs]
                edited = [item[style, arm][metric] for item in pairs]
                delta = [y - x for x, y in zip(base, edited, strict=True)]
                target = [
                    item[TARGET, "native"][metric]
                    for item in pairs
                    if (TARGET, "native") in item
                ]
                reference = (
                    f"{100 * mean(target):.1f}% on {len(target)}/{len(pairs)}"
                    if target
                    else "pending"
                )
                units = (
                    "requests improved/worsened"
                    if metric in ("soft", "constraints")
                    else "rescued/broken"
                )
                print(
                    f"{task} {style} {arm} {metric} N={len(pairs)}/{count}: "
                    f"native {100 * mean(base):.1f}% -> {100 * mean(edited):.1f}% ({100 * mean(delta):+.1f} pp), "
                    f"{sum(d > 0 for d in delta)}/{sum(d < 0 for d in delta)} {units}; natural terrified {reference}"
                )

    return balanced_cells(task, by_item.values(), full)


def balanced_cells(task, items, full=False):
    """All methods and references in an aggregate cell use identical question/orders."""
    arms = ("native", *methods(full))
    required = {(s, a) for s in STARTING for a in arms} | {(TARGET, "native")}
    complete = [item for item in items if required.issubset(item)]
    if not complete:
        return []
    metric = ENDPOINT[task]
    return [
        dict(
            task=task,
            style=s,
            n=len(complete),
            **{a: mean(item[s, a][metric] for item in complete) for a in arms},
            terrified=mean(item[TARGET, "native"][metric] for item in complete),
        )
        for s in STARTING
    ]


def aggregate_report(cells, full=False):
    print(
        f"\nBalanced summary using prompts with all {9 if full else 13} answers scored."
    )
    if not cells:
        print("Awaiting the first complete prompt.")
        return
    print(
        "PBIF: fraction of constraints met. IFEval/IFBench: strict prompt pass. MathIF: correct answer."
    )
    print(
        "Cells weighted equally. Changes in pp vs the matching unsteered style and vs natural terrified."
    )

    def line(label, group):
        if not group:
            return
        rates = {
            a: 100 * mean(c[a] for c in group)
            for a in ("native", *methods(full), "terrified")
        }
        n = sum(c["n"] for c in group)
        print(
            f"{label} | {n} style-cases | native {rates['native']:.1f}% | terrified {rates['terrified']:.1f}%"
            + "".join(
                f" | {a} {rates[a]:.1f}% ({rates[a] - rates['native']:+.1f} / {rates[a] - rates['terrified']:+.1f} pp)"
                for a in methods(full)
            )
        )

    for c in cells:
        line(f"{c['task']} / {c['style']}", [c])
    for task in TASKS:
        line(f"{task} / all starting styles", [c for c in cells if c["task"] == task])
    count = len({c["task"] for c in cells})
    for style in STARTING:
        line(
            f"{style} / {count} of 4 benchmarks",
            [c for c in cells if c["style"] == style],
        )
    line(f"TOTAL / {count} of 4 benchmarks", cells)
    for a in methods(full):
        gains = [c[a] - c["native"] for c in cells]
        print(
            f"{a} vs same-style baseline: {sum(d > 1e-12 for d in gains)} ahead / "
            f"{sum(abs(d) <= 1e-12 for d in gains)} tied / {sum(d < -1e-12 for d in gains)} behind "
            f"across {len(cells)}/16 benchmark-style cells."
        )


def worker(full=False):
    from v2.utils import lock

    root = output_root(full)
    root.mkdir(parents=True, exist_ok=True)
    extra = ["--full-loreft"] if full else []
    with lock(root / "worker.lock"):
        if full:
            print("Waiting for current terrified pilot.", flush=True)
            with (
                lock(OUT / "start.lock", wait=True),
                lock(OUT / "worker.lock", wait=True),
            ):
                pass
            if not (OUT / "loreft.pt").is_file():
                raise FileNotFoundError(
                    "The terrified pilot must produce loreft.pt first."
                )
        print("Waiting for original DIFFA natural eval queue.", flush=True)
        with lock(NATURAL / "original.lock", wait=True):
            pass
        # Each CUDA worker exits before the next acquires the shared GPU lock.
        if not full:
            subprocess.run([PYTHON, "-u", __file__, "fit"], check=True)
        failed = []
        for task in TASKS:
            if not (root / task / "scores.json").is_file():
                result = subprocess.run(
                    [PYTHON, "-u", __file__, "evaluate", task, *extra]
                )
                if result.returncode:
                    failed.append(task)
        if failed:
            raise SystemExit("Incomplete benchmarks: " + ", ".join(failed))


def pack(destination=None):
    import diffa_learned_semantic as learn

    _, recordings = source_plan()
    learn.source.stage_recordings(recordings, learn.source.OUT / "audio")
    path = destination or ROOT.parent / "terrified-pilot-source.zip"
    with NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED) as z:
            for q, styles in recordings["tasks"]["ifeval"].items():
                for style, (member, _) in styles.items():
                    z.write(learn.audio("ifeval", q, style), member)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=("start", "run", "summary", "pack", "evaluate", "fit"),
        default="start",
        nargs="?",
    )
    p.add_argument("task", choices=TASKS, nargs="?")
    p.add_argument("--cells-file", type=Path, help=argparse.SUPPRESS)
    p.add_argument(
        "--full-loreft",
        action="store_true",
        help="Reuse the pilot fit across all eligible flipped items.",
    )
    args = p.parse_args()
    full = args.full_loreft
    if full and args.action in ("fit", "pack"):
        p.error("Full LoReFT reuses the existing pilot fit.")
    root = output_root(full)
    extra = ["--full-loreft"] if full else []
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    bundle = ROOT.parent / "terrified-pilot-source.zip"
    if bundle.is_file():
        os.environ.setdefault("DIFFA_STYLE_AUDIO_DIR", str(bundle))
    if args.action == "start":
        root.mkdir(parents=True, exist_ok=True)
        with (root / "start.lock").open("a") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Terrified pilot already queued or running.")
                return
            with (root / "run.log").open("a") as log:
                child = subprocess.Popen(
                    [PYTHON, "-u", __file__, "run", *extra],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=(guard.fileno(),),
                )
            print(f"Original DIFFA worker PID {child.pid}. Log: {root / 'run.log'}")
    elif args.action == "run":
        worker(full)
    elif args.action == "fit":
        stage_fit()
    elif args.action == "evaluate":
        if not args.task:
            p.error("evaluate requires a task")
        evaluate_task(args.task, full)
    elif args.action == "pack":
        pack()
    elif args.task:
        cells = report(args.task, full) or []
        if args.cells_file:
            args.cells_file.write_text(json.dumps(cells))
        else:
            aggregate_report(cells, full)
    else:
        # The benchmark verifiers import conflicting module names. Each snapshot
        # uses its own interpreter, just like the final evaluation worker.
        python = PYTHON if PYTHON.is_file() else sys.executable
        cells = []
        with TemporaryDirectory() as temp:
            for task in TASKS:
                path = Path(temp) / (task + ".json")
                subprocess.run(
                    [
                        python,
                        __file__,
                        "summary",
                        task,
                        "--cells-file",
                        str(path),
                        *extra,
                    ],
                    check=True,
                )
                cells.extend(read(path))
        aggregate_report(cells, full)


if __name__ == "__main__":
    main()
