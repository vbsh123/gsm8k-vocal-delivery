"""Compare phone-local means and duration transfer on the frozen sad carrier pilot."""
import argparse
import os
import subprocess
import sys
from statistics import mean

import diffa_terrified_centroid as centroid
import diffa_terrified_pilot as pilot
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/diffa-carrier-phone-timing"
ALIGNMENT = ROOT / "data/terrified-carrier-phones.json"
TASKS = ("ifeval", "pbif")
ARMS = ("phone-means", "timing-only")


def correspondences(source, target):
    """Include intervening silence in the time map, including the clip edges."""
    if list(source["words"]) != list(target["words"]):
        raise ValueError("Carrier transcripts differ")
    end_a = end_b = 0.0
    segments = []
    for word, phones in source["words"].items():
        for a, b in zip(phones, target["words"][word], strict=True):
            phone, a0, a1 = a
            other, b0, b1 = b
            # PocketSphinx aligned "the" before "task" as DH IY in angry and DH AH in terrified.
            same_slot = phone == other or (word == "2-the" and {phone, other} == {"IY", "AH"})
            if not same_slot or not end_a <= a0 < a1 or not end_b <= b0 < b1:
                raise ValueError(f"Incompatible phone alignment at {word}")
            segments.extend([(False, end_a, a0, end_b, b0), (True, a0, a1, b0, b1)])
            end_a, end_b = a1, b1
    if end_a > source["seconds"] or end_b > target["seconds"]:
        raise ValueError("Alignment exceeds waveform length")
    segments.append((False, end_a, source["seconds"], end_b, target["seconds"]))
    return segments


def edit_sequence(x, target, source_clip, target_clip, arm):
    import torch

    n, m = x.shape[1], target.shape[1]
    if arm not in ARMS or x.shape[0] != 1 or target.shape[0] != 1 or x.shape[-1] != target.shape[-1]:
        raise ValueError("Unexpected arm or semantic sequence shape")
    ds, dt = source_clip["seconds"], target_clip["seconds"]
    a = torch.linspace(0, ds, n + 1, device=x.device)
    b = torch.linspace(0, dt, m + 1, device=x.device)
    centers = (b[1:] + b[:-1]) / 2
    times = torch.full_like(centers, float("nan"))
    current = x[0].float()
    change = torch.zeros_like(current)
    for lexical, a0, a1, b0, b1 in correspondences(source_clip, target_clip):
        if arm == "phone-means" and lexical:
            wa = (a[1:].clamp(max=a1) - a[:-1].clamp(min=a0)).clamp_min(0)
            wb = (b[1:].clamp(max=b1) - b[:-1].clamp(min=b0)).clamp_min(0)
            difference = (wb / wb.sum()) @ target[0].float() - (wa / wa.sum()) @ current
            change += (wa * n / ds)[:, None] * difference
        if arm == "timing-only" and b1 > b0:
            inside = (centers >= b0) & (centers < b1)
            times[inside] = a0 + (centers[inside] - b0) * ((a1 - a0) / (b1 - b0))
    if arm == "phone-means":
        return (current + change)[None].to(x.dtype)
    if not times.isfinite().all():
        raise ValueError("Incomplete time map")
    pos = (times * n / ds - 0.5).clamp(0, n - 1)
    left = pos.long()
    return torch.lerp(current[left], current[(left + 1).clamp(max=n-1)], (pos-left)[:, None])[None].to(x.dtype)


def files_for(task, spec):
    from v2.experiment import row_id

    for case in spec["cases"]:
        record = dict(case, style="sad")
        for arm in ARMS:
            yield record, arm, OUT / task / arm / (row_id(record) + ".json")


def evaluate(task):
    import torch
    from diffa_ifeval_semantic_replay import inputs
    from diffa_learned_semantic import intervention
    from v2.diffa import Diffa

    spec, _ = centroid.controls(task)
    paths = {s: pilot.OUT / "carriers" / (s + ".wav") for s in ("sad", "terrified")}
    clips = pilot.read(ALIGNMENT)["clips"]
    source, target = [clips[digest(paths[s])] for s in ("sad", "terrified")]
    if any(digest(p) != spec["hashes"][s] for s, p in paths.items()):
        raise ValueError("Unexpected carrier")
    base = pilot.OUT / task
    freeze(OUT / task / "settings.json", dict(alignment=digest(ALIGNMENT), cohort=digest(base/"plan.json"),
           controls=digest(base/"scores.json"), model=digest(base/"model.json"), arms=list(ARMS), version=1))
    pending = [(r, arm, p) for r, arm, p in files_for(task, spec) if not p.exists()]
    if pending:
        print(f"{task}: {len(pending)} generations pending; waiting for GPU.", flush=True)
        with gpu(), torch.inference_mode():
            model = Diffa(spec["budget"])
            if model.settings != pilot.read(base / "model.json"):
                raise ValueError("Decoder differs from natural controls")
            count = model.model.config.prompt_size
            ref = inputs(model, paths["terrified"], pending[0][0]["prompt"])["speech_embeds"][:, count:]
            for record, arm, path in pending:
                with intervention(lambda x: edit_sequence(x, ref, source, target, arm), count):
                    answer = model.generate(paths["sad"], record["prompt"])
                write_json(path, dict(arm=arm, record=record, **answer))
                print(task, arm, record["question_id"], flush=True)


def report(task):
    spec, gold = centroid.controls(task)
    entries = []
    for record, arm, path in files_for(task, spec):
        if path.is_file():
            row = pilot.read(path)
            if row["record"] != record or row["arm"] != arm:
                raise ValueError(f"Unexpected saved answer {path}")
            entries.append(row)
    print(f"{task}: {len(entries)}/40 answers")
    if not entries:
        return
    rows = pilot.score_rows(task, centroid.scorer_cache(task), spec["bank"], entries)
    if len(rows) == 40:
        write_json(OUT / task / "scores.json", rows)
    global_path = centroid.OUT / task / "scores.json"
    if global_path.is_file():
        rows += [dict(r, arm="whole-centroid") for r in pilot.read(global_path) if r["style"] == "sad"]
    metric = pilot.ENDPOINT[task]
    for arm in (*ARMS, "whole-centroid"):
        matched = [r for r in rows if r["arm"] == arm]
        if not matched:
            continue
        scores, reproduced, available = [], 0, 0
        for r in matched:
            key = r["question_id"], r["order"]
            s, t = [gold[(*key, style)] for style in ("sad", "terrified")]
            e = r["metrics"]
            scores.append((s[metric], e[metric], t[metric]))
            sf, ef, tf = ([v[metric]] for v in (s,e,t)) if task == "ifeval" else (v["instructions"] for v in (s,e,t))
            for before, after, target in zip(sf, ef, tf, strict=True):
                available += int(not before and target)
                reproduced += int(not before and target and after)
        before, after, natural = [100*mean(v) for v in zip(*scores)]
        up = sum(e>s for s,e,t in scores)
        down = sum(e<s for s,e,t in scores)
        print(f"  {arm} N={len(scores)}: sad {before:.1f}% -> {after:.1f}% ({after-before:+.2f} pp); "
              f"terrified {natural:.1f}%; {up} improved / {down} worsened; "
              f"{reproduced}/{available} terrified-only {'constraints' if task=='pbif' else 'passes'} recovered.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "queue", "summary", "evaluate", "report"))
    parser.add_argument("task", nargs="?", choices=TASKS)
    args = parser.parse_args()
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if args.action in ("evaluate", "report"):
        if not args.task:
            parser.error("Specify a benchmark")
        (evaluate if args.action == "evaluate" else report)(args.task)
    elif args.action == "summary":
        for task in TASKS:
            subprocess.run([sys.executable, __file__, "report", task], check=True)
    else:
        with lock(OUT / "worker.lock", wait=args.action == "queue"):
            for task in TASKS:
                for action in ("evaluate", "report"):
                    subprocess.run([sys.executable, "-u", __file__, action, task], check=True)
