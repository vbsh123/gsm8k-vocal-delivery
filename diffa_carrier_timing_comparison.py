"""Compare uniform and phoneme-based semantic retiming on the four frozen flipped IF pilots."""
import argparse
import os
import subprocess
import sys
from collections import defaultdict
from statistics import mean

import diffa_carrier_timing as timing
import diffa_terrified_centroid as centroid
import diffa_terrified_pilot as pilot
from v2.experiment import row_id
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/diffa-carrier-timing-comparison"
EXTRA = ROOT / "data/carrier-timing-additional-phones.json"
ARMS = ("uniform", "timing-only")


def uniform(x, length):
    import torch.nn.functional as F

    # align_corners=False places both grids at interval centers, as in timing.edit_sequence.
    return F.interpolate(x.transpose(1, 2).float(), size=length, mode="linear",
                         align_corners=False).transpose(1, 2).to(x.dtype)


def jobs(task, spec):
    for case in spec["cases"]:
        for style in pilot.STARTING:
            record = dict(case, style=style)
            for arm in ARMS:
                yield record, arm, OUT / task / arm / (row_id(record) + ".json")


def evaluate(task):
    import torch
    from diffa_ifeval_semantic_replay import inputs
    from diffa_learned_semantic import intervention
    from v2.diffa import Diffa

    spec, _ = centroid.controls(task)
    base = pilot.OUT / task
    settings = dict(alignment=digest(timing.ALIGNMENT), cohort=digest(base / "plan.json"),
                    controls=digest(base / "scores.json"), model=digest(base / "model.json"))
    freeze(OUT / task / "settings.json", dict(settings, extra_alignment=digest(EXTRA), arms=list(ARMS), version=1))
    clips = pilot.read(timing.ALIGNMENT)["clips"] | pilot.read(EXTRA)
    paths = {s: pilot.OUT / "carriers" / f"{s}.wav" for s in spec["hashes"]}
    aligned = {}
    for style, path in paths.items():
        sha = digest(path)
        if sha != spec["hashes"][style]:
            raise ValueError(f"Carrier changed: {path}")
        aligned[style] = clips[sha]
    target = aligned[pilot.TARGET]
    for s in pilot.STARTING:
        timing.correspondences(aligned[s], target)

    old = timing.OUT / task
    reuse = task in timing.TASKS and (old / "settings.json").is_file()
    if reuse and pilot.read(old / "settings.json") != dict(settings, arms=list(timing.ARMS), version=1):
        raise ValueError(f"Prior sad timing settings differ for {task}")
    pending = []
    for r, arm, path in jobs(task, spec):
        if path.is_file():
            continue
        previous = old / arm / path.name
        if reuse and r["style"] == "sad" and arm == "timing-only" and previous.is_file():
            answer = pilot.read(previous)
            if answer["record"] != r or answer["arm"] != arm or "response" not in answer:
                raise ValueError(f"Prior answer differs: {previous}")
            write_json(path, dict(answer, origin="prior sad timing pilot"))
        else:
            pending.append((r, arm, path))
    print(f"{task}: {len(pending)}/160 generations pending.", flush=True)
    if pending:
        with gpu(), torch.inference_mode():
            model = Diffa(spec["budget"])
            if model.settings != pilot.read(base / "model.json"):
                raise ValueError("Decoder differs from the controls")
            start = model.model.config.prompt_size
            ref = inputs(model, paths[pilot.TARGET], pending[0][0]["prompt"])["speech_embeds"][:, start:]
            if ref.shape[1] != 37:
                raise ValueError("Unexpected terrified semantic length")
            for r, arm, path in pending:
                s = r["style"]
                def edit(x):
                    if arm == "uniform":
                        return uniform(x, ref.shape[1])
                    return timing.edit_sequence(x, ref, aligned[s], target, "timing-only")
                with intervention(edit, start):
                    answer = model.generate(paths[s], r["prompt"])
                write_json(path, dict(record=r, arm=arm, **answer))
                print(task, r["question_id"], s, arm, flush=True)


def report(task):
    out = OUT / task
    if not (out / "settings.json").exists():
        print(f"{task}: 0/160 answers")
        return
    spec, gold = centroid.controls(task)
    files = []
    records = []
    for r, arm, path in jobs(task, spec):
        if path.is_file():
            files.append(path)
            records.append((r, arm))
    print(f"{task}: {len(files)}/160 answers")
    if not files:
        return
    final = out / "scores.json"
    rows = pilot.read(final) if final.exists() else centroid.score_partial(task, spec["bank"], files)
    if len(rows) != len(files):
        raise ValueError("Scorer returned incomplete rows")
    conditions = defaultdict(dict)
    for row, (r, arm) in zip(rows, records, strict=True):
        if row["arm"] != arm or any(row[k] != v for k, v in r.items()):
            raise ValueError("Answer does not match the frozen cohort")
        conditions[r["question_id"], r["order"], r["style"]][arm] = row["metrics"]
    if len(files) == 160 and not final.exists():
        write_json(final, rows)
    metric = pilot.ENDPOINT[task]
    groups = defaultdict(list)
    for key, by_arm in conditions.items():
        if len(by_arm) == 2:
            values = (gold[key], by_arm["uniform"], by_arm["timing-only"], gold[(*key[:2], pilot.TARGET)])
            groups[key[2]].append(values)
            groups["all"].append(values)
    for style in (*pilot.STARTING, "all"):
        values = groups[style]
        if not values:
            continue
        base, uniform_score, timing_score, target = (100 * mean(v[metric] for v in col) for col in zip(*values))
        available = uniform_hits = timing_hits = shared = 0
        for row in values:
            flags = [v["instructions"] if task == "pbif" else [v[metric]] for v in row]
            for b, u, t, goal in zip(*flags, strict=True):
                if not b and goal:
                    available += 1
                    uniform_hits += bool(u)
                    timing_hits += bool(t)
                    shared += bool(u and t)
        print(f"  {style} N={len(values)} {metric}: native {base:.1f}%, uniform {uniform_score:.1f}%, "
              f"phone timing {timing_score:.1f}%, terrified {target:.1f}%. Terrified-only recoveries "
              f"uniform {uniform_hits}/{available}, phone timing {timing_hits}/{available}, shared {shared}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary", "evaluate", "report"))
    parser.add_argument("task", nargs="?", choices=pilot.TASKS)
    args = parser.parse_args()
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if args.action in ("evaluate", "report"):
        if not args.task:
            parser.error("Supply a benchmark")
        (evaluate if args.action == "evaluate" else report)(args.task)
        return
    tasks = [args.task] if args.task else pilot.TASKS
    if args.action == "run":
        with lock(OUT / "worker.lock"):
            for task in tasks:
                centroid.controls(task)
            for task in tasks:
                for action in ("evaluate", "report"):
                    subprocess.run([sys.executable, "-u", __file__, action, task], check=True)
    else:
        for task in tasks:
            subprocess.run([sys.executable, __file__, "report", task], check=True)


if __name__ == "__main__":
    main()
