"""Resume missing written DIFFA-2 paper conditions on the original DIFFA host."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from contextlib import nullcontext
from importlib import import_module

from .strict_corrections import compare
from .utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, read_rows, write_json

OUT = ROOT / "outputs/diffa-paper-followup"
TRACK = "tracking_shuffled_objects_three_objects"
TEMP = "temporal_sequences"
MULTI = "bbh_multistep"
EMOTIONS = ("happy", "sad", "terrified")
# SHA256 of the original plan, serialized with sorted keys. These pin the prompt,
# order, fit/test split, decoder and recordings, excluding all short-prompt runs.
PLANS = {
    "gsm8k": "275a2187fccf50476974a7d468a4e7c1b2e1710f869dc449f1649e65c6bcf3a1",
    MULTI: "dee8e92f3878f5bd1796a1c9e8e914b7bef4c4a9f1330953f96f102516294cea",
    TEMP: "e901003821ff40c0cd55aae4724b222a80a58b9b0ed0bd05b647933324aec565",
    TRACK: "cff82dbbb3069397fa5aa4f68d5f1930bd8757324c461977bad409cd7276b186",
    "math500": "081dc0a8bb7f1b137278351cb9e438a990b35476ec45911fe1097e6b96d2609e",
}


def jobs(task):
    for emotion in EMOTIONS:
        yield "natural-" + emotion
        if task != "gsm8k":  # All four GSM8K steering responses already exist.
            yield "steered-" + emotion


def verify(task, plan):
    if hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != PLANS[task]:
        raise ValueError(f"{task}: original plan changed")


def validate_answers(rows, records, style, receipt, vector):
    for answer, record in zip(rows, records, strict=True):
        if (answer["record"] != dict(record, style=style) or answer["protocol"] != receipt
                or answer["vector"] != vector or not isinstance(answer["response"], str)):
            raise ValueError(f"Wrong saved answer for {record['question_id']}")


def write_rows(path, rows):
    atomic_bytes(path, "".join(json.dumps(row) + "\n" for row in rows).encode())


def grade(run, rows):
    # MATH-500 is exported for separate grading in the pinned Math-Verify environment.
    if run.task == "math500":
        raise ValueError("Use the isolated MATH-500 grader")
    benchmark = "gsm8k_full" if run.task == "gsm8k" else run.task
    module = import_module("v2.benchmarks." + benchmark)
    inputs = [dict(r["record"], response=r["response"]) for r in rows]
    metrics = module.score(run.root / "release", run.plan["bank"], inputs)
    return [dict(row, metrics={k: result[k] for k in ("strict-match", "flexible-extract")})
            for row, result in zip(rows, metrics, strict=True)]


def make_run(task, plan, paths):
    from diffa_reasoning_divergence import Run

    class Followup(Run):
        @property
        def root(self):
            return OUT / self.task

        def treatment(self, arm):
            kind, emotion = arm.split("-")
            return (emotion, None) if kind == "natural" else ("neutral", emotion)

    return Followup(task, plan, paths)


def prepare(task, ref):
    import diffa_bbh_mmlu as bbh
    import diffa_reasoning_extra as extra
    import diffa_transfer_bbh as transfer
    from diffa_reasoning_divergence import task_root

    sources = {"gsm8k": task_root("gsm8k"), MULTI: extra.OUT / MULTI, TEMP: bbh.OUT / TEMP,
               TRACK: bbh.ROUND2 / TRACK, "math500": transfer.NUMERIC / "math500"}
    source = sources[task]
    plan = extra.read(source / "plan.json")
    verify(task, plan)
    if plan["settings"] != dict(ref.settings, budget=512):
        raise ValueError("Decoder settings changed")
    audio = {s: digest(ref.paths[s]) for s in ("neutral", "angry", *EMOTIONS)}
    if audio != {s: transfer.six.WAV_HASHES[s] for s in audio}:
        raise ValueError("Unexpected Jenny recordings")
    run = make_run(task, plan, ref.paths)
    freeze(run.root / "plan.json", plan)
    freeze(run.root / "audio.json", audio)
    base = read_rows(source / "neutral/scores.jsonl")
    protocol = source / "neutral/protocol.json"
    if extra.read(protocol) != dict(arm="neutral", sign=None, plan=digest(source / "plan.json")):
        raise ValueError("Unexpected neutral protocol")
    validate_answers(base, run.rows("test_ids"), "neutral", digest(protocol), None)
    if task != "math500":
        fresh = grade(run, base)
        for old, new in zip(base, fresh, strict=True):
            if any(old["metrics"][k] != v for k, v in new["metrics"].items()):
                raise ValueError(f"{task}: neutral scores changed")
        base = fresh
    else:
        base = [{k: v for k, v in row.items() if k != "metrics"} for row in base]
    write_rows(run.root / "neutral/rows.jsonl", base)
    return run, base


def reuse_tracking(run, arm):
    """Reuse the original three-emotion follow-up only with matching provenance."""
    import diffa_bbh_mmlu as bbh
    style, edit = run.treatment(arm)
    emotion = edit or style
    root = bbh.FOLLOWUP / emotion / TRACK
    path = root / arm / "scores.jsonl"
    if not path.exists():
        return None
    expected = dict(run.plan, emotion=emotion, audio={s: digest(run.paths[s]) for s in ("neutral", emotion)},
                    arms={"neutral": ["neutral", None], "natural-" + emotion: [emotion, None],
                          "steered-" + emotion: ["neutral", emotion]},
                    neutral_source=digest(bbh.ROUND2 / TRACK / "neutral/scores.jsonl"))
    protocol = path.parent / "protocol.json"
    if (bbh.read(root / "plan.json") != expected or bbh.read(protocol) !=
            dict(arm=arm, plan=digest(root / "plan.json"), sign=edit + "-neutral" if edit else None)):
        raise ValueError("Incompatible Tracking 3 follow-up")
    vector = digest(path.parent / "direction.pt") if edit else None
    rows = read_rows(path)
    validate_answers(rows, run.rows("test_ids"), style, digest(protocol), vector)
    return rows


def answers(run, arm, model, decoder, *, six_cache=None):
    import torch
    import diffa_divergence_1k as divergence
    import diffa_transfer_bbh as transfer

    folder = run.root / arm
    style, edit = run.treatment(arm)
    protocol = folder / "protocol.json"
    freeze(protocol, dict(plan=digest(run.root / "plan.json"), audio=digest(run.root / "audio.json"),
                          arm=arm, sign=edit + "-neutral" if edit else None))
    if not edit:
        return run.answers(arm, model, live=model is None)
    vector = folder / "direction.pt"
    cache = transfer.OUT if six_cache is None else six_cache
    cached = cache / "fits" / run.task / edit
    if not vector.exists() and (cached / "direction.pt").exists():
        stamp = digest(cache / "plan.json")
        expected = dict(run=stamp, task=run.task, emotion=edit, budget=512)
        saved = torch.load(cached / "direction.pt", map_location="cpu", weights_only=True)
        if (transfer.six.read(cached / "protocol.json") != expected
                or saved["protocol"] != digest(cached / "protocol.json")
                or (six_cache is None and transfer.six.read(cache / "plan.json")["audio"] !=
                    transfer.six.read(run.root / "audio.json"))):
            raise ValueError(f"Unexpected transfer fit for {run.task} {edit}")
        freeze(folder / "reuse.json", dict(source=digest(cached / "direction.pt"), run=stamp))
        atomic_bytes(vector, (cached / "direction.pt").read_bytes())
    if vector.exists():
        saved = torch.load(vector, map_location="cpu", weights_only=True)
        reuse = folder / "reuse.json"
        if reuse.exists():
            if (digest(vector) != transfer.six.read(reuse)["source"]
                    or digest(vector) != digest(cached / "direction.pt")
                    or saved["protocol"] != digest(cached / "protocol.json")):
                raise ValueError("Transfer vector changed")
        elif saved["protocol"] != digest(protocol):
            raise ValueError("Follow-up vector changed")
        direction = saved["direction"]
    elif model is None:
        return []
    else:
        direction = divergence.collect(model, decoder, run, edit, digest(protocol), root=folder)
    if direction.shape != (4096,) or not direction.isfinite().all() or not direction.any():
        raise ValueError("Invalid steering vector")
    with model.steer(31, direction, 1.0) if model is not None else nullcontext():
        return run.answers(arm, model, live=model is None)


def save(run, base, arm, rows):
    folder = run.root / arm
    if run.task == "math500":
        write_rows(folder / "rows.jsonl", rows)
        print(run.task, arm, len(rows), "saved for Math-Verify")
        return
    scored = grade(run, rows)
    result = compare(base, scored)
    write_rows(folder / "rows.jsonl", scored)
    from .scoring import paired
    tests = {metric: paired([(a["metrics"][metric], b["metrics"][metric])
                              for a, b in zip(base, scored, strict=True)])
             for metric in ("strict-match", "flexible-extract")}
    write_json(folder / "paired-summary.json", tests)
    write_json(folder / "corrections.json", result)
    print(run.task, arm, result)


def start():
    log = OUT / "run.log"
    try:
        import fcntl
        OUT.mkdir(exist_ok=True, parents=True)
        with (OUT / "start.lock").open("a") as owner, log.open("a") as stream:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            child = subprocess.Popen(
                [sys.executable, "-u", "-m", "v2.complete_reasoning", "run"],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                cwd=ROOT, start_new_session=True, pass_fds=(owner.fileno(),),
            )
        print(f"Queued PID {child.pid}. Log at {log}")
    except BlockingIOError:
        print(f"Already queued. Log at {log}")


def worker():
    import torch
    import diffa_divergence_1k as divergence
    from src.fast_dllm import diffa_generate as decoder

    with lock(OUT / "worker.lock"):
        ref = divergence.cohort("ifeval")
        pending = []
        for task in PLANS:
            run, base = prepare(task, ref)
            for arm in jobs(task):
                rows = reuse_tracking(run, arm) if task == TRACK else None
                if rows is None:
                    rows = answers(run, arm, None, None)
                if len(rows) == len(base):
                    save(run, base, arm, rows)
                else:
                    pending.append((run, base, arm))
                    print(task, arm, len(rows), "/", len(base))
        if pending:
            print("Waiting for the GPU.")
            with gpu(), torch.inference_mode():
                model = divergence.Diffa(512, "answer")
                for run, base, arm in pending:
                    if model.settings != run.plan["settings"]:
                        raise ValueError("DIFFA model settings changed")
                    save(run, base, arm, answers(run, arm, model, decoder))
        print("All follow-up answers saved.")
        summary(export=True)


def summary(export=False):
    files = []
    for task in PLANS:
        root = OUT / task
        for arm in ("neutral", *jobs(task)):
            folder = root / arm
            path = folder / "rows.jsonl"
            if path.exists():
                files.append(path)
                paired_file = folder / "paired-summary.json"
                if paired_file.exists():
                    files.append(paired_file)
                    for metric, test in json.loads(paired_file.read_text()).items():
                        print(f"{task} {arm} {metric} {test['gain_pp']:+.2f} pp, p={test['mcnemar_exact_p']:.5g}")
                counts = folder / "corrections.json"
                info = json.loads(counts.read_text()) if counts.exists() else {}
                print(task, arm, len(read_rows(path)), "saved", info.get("share_percent", ""))
            else:
                print(task, arm, len(list((folder / "answers").glob("*.json"))), "generated")
    if export:
        dest = ROOT.parent / "reasoning-followup.tar.gz"
        if not files:
            raise ValueError("No saved answers to export")
        with tarfile.open(dest, "w:gz") as out:
            for file in files + sorted(OUT.glob("*/plan.json")):
                out.add(file, arcname=str(file.relative_to(OUT)))
        print("Download", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary", "export"))
    args = parser.parse_args()
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if args.action == "start":
        start()
    elif args.action == "run":
        worker()
    else:
        summary(args.action == "export")
