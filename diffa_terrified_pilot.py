"""Fit terrified-target edits on spoken IFEval and test 20 flipped items per IF benchmark."""

import argparse
import fcntl
import json
import os
import random
import subprocess
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/diffa-terrified-spoken-to-flipped"
NATURAL = ROOT / "outputs/v2/diffa-flipped-2048"
TASKS = ("pbif", "ifeval", "mathif", "ifbench")
TARGET = "terrified"
STARTING = ("neutral", "angry", "happy", "sad")
PYTHON = ROOT / ".venv-diffa/bin/python"


def read(path):
    return json.loads(path.read_text())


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


def prepare_task(task, source):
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
    items = choose(task, bank, exclude)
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
    freeze(OUT / task / "plan.json", spec)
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


def answer_path(task, q, order, style, arm):
    from v2.experiment import row_id

    key = row_id(dict(question_id=q, order=order, style=style))
    return OUT / task / "answers" / arm / (key + ".json")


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


def evaluate_task(task):
    import torch
    from contextlib import nullcontext
    import diffa_learned_semantic as learn
    from v2.utils import digest, freeze, gpu, write_json

    source, _ = source_plan()
    spec = prepare_task(task, source)
    out = OUT / task
    fits = {m: digest(OUT / f"{m}.pt") for m in learn.METHODS}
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
        for m in (("native",) if s == TARGET else ("native", *learn.METHODS))
    ]
    pending = [
        (r, s, m)
        for r, s, m in jobs
        if not answer_path(task, r["question_id"], r["order"], s, m).exists()
    ]
    if pending:
        with gpu(), torch.inference_mode():
            model = learn.Diffa(spec["budget"])
            if model.checkpoint != source["checkpoint"]:
                raise ValueError("Evaluation checkpoint differs")
            freeze(out / "model.json", model.settings)
            edits = {}
            for m in learn.METHODS:
                fit = learn.load(OUT / f"{m}.pt")
                if fit["plan"] != digest(OUT / "plan.json"):
                    raise ValueError("Fit is from a different plan")
                edit = learn.Edit(m, fit["edit"]["center"])
                edit.load_state_dict(fit["edit"])
                edits[m] = edit.cuda().eval()
            for i, (r, s, m) in enumerate(pending, 1):
                record = dict(r, style=s)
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
                    answer_path(task, r["question_id"], r["order"], s, m),
                    dict(record=record, arm=m, **answer),
                )
                if i % 5 == 0:
                    print(
                        f"{task}: {len(jobs) - len(pending) + i}/{len(jobs)} answers ready",
                        flush=True,
                    )
    rows = [
        read(answer_path(task, r["question_id"], r["order"], s, m)) for r, s, m in jobs
    ]
    module = import_module("v2.benchmarks." + task)
    cache = NATURAL / task / "release"
    metrics = module.score(
        cache if cache.is_dir() else out / "release",
        spec["bank"],
        [dict(a["record"], response=a["response"]) for a in rows],
    )
    write_json(
        out / "scores.json",
        [
            dict(**a["record"], arm=a["arm"], metrics=v)
            for a, v in zip(rows, metrics, strict=True)
        ],
    )
    report(task)


def report(task):
    out = OUT / task
    if not (out / "scores.json").is_file():
        print(
            f"{task}: {len(list((out / 'answers').glob('*/*.json')))}/260 saved or reused answers"
        )
        return
    by_item = defaultdict(dict)
    for r in read(out / "scores.json"):
        by_item[r["question_id"], r["order"]][r["style"], r["arm"]] = r["metrics"]
    metrics = {
        "ifeval": ("strict_prompt", "loose_prompt"),
        "ifbench": ("strict_prompt", "loose_prompt"),
        "mathif": ("hard", "soft", "correct"),
        "pbif": ("constraints", "all_seven"),
    }[task]
    for style in STARTING:
        for metric in metrics:
            values = {
                arm: [v[style, arm][metric] for v in by_item.values()]
                for arm in ("native", "das", "loreft")
            }
            target = [v[TARGET, "native"][metric] for v in by_item.values()]
            base = values["native"]
            units = (
                "requests improved/worsened"
                if metric in ("soft", "constraints")
                else "rescued/broken"
            )
            print(
                f"{task} {style} {metric} N={len(base)}: native {100 * mean(base):.1f}%, terrified {100 * mean(target):.1f}%",
                end="",
            )
            for m in ("das", "loreft"):
                paired = list(zip(base, values[m], strict=True))
                print(
                    f"; {m} {100 * mean(values[m]):.1f}% ({100 * (mean(values[m]) - mean(base)):+.1f} pp, "
                    f"{sum(y > x for x, y in paired)}/{sum(y < x for x, y in paired)} {units})",
                    end="",
                )
            print()


def worker():
    from v2.utils import lock

    OUT.mkdir(parents=True, exist_ok=True)
    with lock(OUT / "worker.lock"):
        print("Waiting for original DIFFA natural eval queue.", flush=True)
        with lock(NATURAL / "original.lock", wait=True):
            pass
        # Each CUDA worker exits before the next acquires the shared GPU lock.
        subprocess.run([PYTHON, "-u", __file__, "fit"], check=True)
        failed = []
        for task in TASKS:
            if not (OUT / task / "scores.json").is_file():
                result = subprocess.run([PYTHON, "-u", __file__, "evaluate", task])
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
    args = p.parse_args()
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    bundle = ROOT.parent / "terrified-pilot-source.zip"
    if bundle.is_file():
        os.environ.setdefault("DIFFA_STYLE_AUDIO_DIR", str(bundle))
    if args.action == "start":
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "start.lock").open("a") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Terrified pilot already queued or running.")
                return
            with (OUT / "run.log").open("a") as log:
                child = subprocess.Popen(
                    [PYTHON, "-u", __file__, "run"],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=(guard.fileno(),),
                )
            print(f"Original DIFFA pilot PID {child.pid}. Log: {OUT / 'run.log'}")
    elif args.action == "run":
        worker()
    elif args.action == "fit":
        stage_fit()
    elif args.action == "evaluate":
        if not args.task:
            p.error("evaluate requires a task")
        evaluate_task(args.task)
    elif args.action == "pack":
        pack()
    else:
        for task in TASKS:
            report(task)


if __name__ == "__main__":
    main()
