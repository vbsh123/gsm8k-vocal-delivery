"""Fit a native-length semantic edit per phone and phase, then evaluate neutral and sad PBIF."""
import argparse
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

import diffa_carrier_timing_comparison as comparison
import diffa_phone_loreft as phone
from diffa_learned_semantic import intervention
from v2.diffa import Diffa
from v2.experiment import row_id
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

pilot = comparison.pilot
OUT = ROOT / "outputs/diffa-pbif-phone-phase"
WEIGHTS = ROOT / "data/diffa-phone-phase-r1.pt"
STYLES = ("neutral", "sad")
PHASES = (1/6, 1/2, 5/6)
STRENGTH = 0.5
ARM = "phone-phase-native"


def spans(clip):
    """Lexical phones on the source recording's normalized timeline."""
    ticks = 100 * clip["seconds"]
    return [(name, start/ticks, (start+length)/ticks)
            for word in clip["phones"] for name, start, length in word if length > 0]


def pairs(clips, style, states):
    source, target = clips[style], clips["terrified"]
    keys, src_times, dst_times = [], [], []
    for a, b in zip(source["phones"], target["phones"], strict=True):
        if [p[0] for p in a] != [p[0] for p in b]:
            continue
        for (name, start, duration), (_, other_start, other_duration) in zip(a, b, strict=True):
            if min(duration, other_duration) <= 0:
                continue
            for i, phase in enumerate(PHASES):
                keys.append((name, i))
                src_times.append((start + phase*duration) / (100*source["seconds"]))
                dst_times.append((other_start + phase*other_duration) / (100*target["seconds"]))
    if not keys:
        raise ValueError("No aligned lexical phones")
    return keys, phone.sample_at(states[style], src_times), phone.sample_at(states["terrified"], dst_times)


def overlap_weights(n, intervals, keys):
    """A short phone may cover only part of one token. Silence receives zero weight."""
    edges = torch.arange(n + 1, dtype=torch.float64) / n
    weights = torch.zeros(n, len(keys))
    index = {key: i for i, key in enumerate(keys)}
    for name, start, end in intervals:
        for phase in range(3):
            key = (name, phase)
            if key in index:
                left = start + phase*(end-start)/3
                right = start + (phase+1)*(end-start)/3
                overlap = (edges[1:].clamp(max=right) - edges[:-1].clamp(min=left)).clamp_min(0)
                weights[:, index[key]] += (overlap*n).float()
    if weights.sum(1).max() > 1.0001:
        raise ValueError("Overlapping source alignment")
    return weights


def apply_edit(x, weights, axes, targets):
    if x.shape[-2:] != (weights.shape[0], axes.shape[1]) or weights.shape[1] != len(axes):
        raise ValueError("Native sequence and fitted dimensions differ")
    current = x.float()
    gaps = targets - current @ axes.T
    return (current + STRENGTH * ((gaps * weights) @ axes)).to(x.dtype)


def fit(directory, output):
    plan = phone.load_alignment()
    assert set(plan["train"]).isdisjoint(plan["valid"])

    def load(q):
        return {s: phone.learn.load(directory / f"{q}-{s}.pt").float()
                for s in (*phone.STYLES, "terrified")}

    # Each fitting question contributes one matched mean per phone and phase.
    by_key = defaultdict(list)
    for q in plan["train"]:
        states = load(q)
        question = defaultdict(list)
        for s in phone.STYLES:
            keys, x, y = pairs(plan["questions"][q], s, states)
            for key, src, dst in zip(keys, x, y, strict=True):
                question[key].append((src, dst))
        for key, items in question.items():
            x, y = (torch.stack(col).mean(0) for col in zip(*items))
            by_key[key].append((y-x, y))
    keys, axes, targets, support = [], [], [], []
    for key, examples in sorted(by_key.items()):
        if len(examples) < 2:
            continue
        shift, target = (torch.stack(col).mean(0) for col in zip(*examples))
        if shift.norm() <= 1e-8:
            continue
        axis = shift / shift.norm()
        keys.append(key)
        axes.append(axis)
        targets.append(target @ axis)
        support.append(len(examples))
    axes, targets = torch.stack(axes), torch.stack(targets)
    validation = []
    for q in plan["valid"]:
        states = load(q)
        clips = plan["questions"][q]
        for s in phone.STYLES:
            _, x, y = pairs(clips, s, states)
            w = overlap_weights(len(states[s]), spans(clips[s]), keys)
            edited = apply_edit(states[s], w, axes, targets)
            _, z, _ = pairs(clips, s, dict(states, **{s: edited}))
            validation.append(dict(q=q, style=s, native=(x-y).square().mean().item(),
                                   edited=(z-y).square().mean().item()))
    phone.learn.source.save_tensor(output, dict(keys=keys, axes=axes, targets=targets, support=support,
                                       alignment=digest(phone.ALIGN), train=plan["train"], valid=plan["valid"],
                                       source_styles=phone.STYLES, strength=STRENGTH, validation=validation))
    print(f"{len(keys)} phone-phase axes; {len(plan['train'])} fit / {len(plan['valid'])} validation questions.")
    for s in phone.STYLES:
        rows = [r for r in validation if r["style"] == s]
        print(f"{s}: held-out aligned MSE {mean(r['native'] for r in rows):.5f} -> "
              f"{mean(r['edited'] for r in rows):.5f}")


def controls():
    spec, gold = comparison.centroid.controls("pbif")
    records = [dict(case, style=s) for case in spec["cases"] for s in STYLES]
    base = pilot.OUT / "pbif"
    settings = dict(cohort=digest(base/"plan.json"), model=digest(base/"model.json"),
                    controls=digest(base/"scores.json"), fit=digest(WEIGHTS),
                    alignment=digest(comparison.timing.ALIGNMENT), extra_alignment=digest(comparison.EXTRA),
                    arm=ARM, strength=STRENGTH, version=1)
    return spec, gold, records, settings


def answer_path(r):
    return OUT / "answers" / (row_id(r) + ".json")


def evaluate():
    spec, _, records, settings = controls()
    freeze(OUT/"settings.json", settings)
    pending = [r for r in records if not answer_path(r).exists()]
    if not pending:
        return
    snap = phone.learn.load(WEIGHTS)
    if snap["alignment"] != digest(phone.ALIGN) or snap["strength"] != STRENGTH:
        raise ValueError("Fit and experiment differ")
    clips = pilot.read(comparison.timing.ALIGNMENT)["clips"] | pilot.read(comparison.EXTRA)
    paths = {s: pilot.OUT/"carriers"/f"{s}.wav" for s in STYLES}
    weights = {}
    for s, path in paths.items():
        sha = digest(path)
        if sha != spec["hashes"][s]:
            raise ValueError(f"Changed source recording: {path}")
        clip = clips[sha]
        intervals = [(name, a/clip["seconds"], b/clip["seconds"])
                     for word in clip["words"].values() for name, a, b in word]
        # These are the verified native lengths for the two frozen WAV hashes.
        weights[s] = overlap_weights({"neutral": 39, "sad": 49}[s], intervals, snap["keys"])
    print(f"{len(pending)}/40 pending. Waiting for the shared GPU.", flush=True)
    with gpu(), torch.inference_mode():
        model = Diffa(spec["budget"])
        if model.settings != pilot.read(pilot.OUT/"pbif/model.json"):
            raise ValueError("Decoder differs from controls")
        device = next(model.layers[0].parameters()).device
        axes, target = snap["axes"].to(device), snap["targets"].to(device)
        weights = {s: w.to(device) for s, w in weights.items()}
        for i, r in enumerate(pending, 41-len(pending)):
            w = weights[r["style"]]
            with intervention(lambda x: apply_edit(x, w, axes, target), model.model.config.prompt_size):
                ans = model.generate(paths[r["style"]], r["prompt"])
            write_json(answer_path(r), dict(record=r, arm=ARM, **ans))
            print(f"{i}/40 {r['style']} {r['question_id']}", flush=True)


def summary():
    if not (OUT/"settings.json").is_file():
        print("PBIF: 0/40 phone-phase answers saved.")
        return
    spec, gold, records, settings = controls()
    if pilot.read(OUT/"settings.json") != settings:
        raise ValueError("Saved settings changed")
    done = [r for r in records if answer_path(r).is_file()]
    print(f"PBIF: {len(done)}/40 phone-phase answers saved.")
    if not done:
        return
    paths = [answer_path(r) for r in done]
    expected = [(r, ARM) for r in done]
    timing_root = comparison.OUT/"pbif"
    if (timing_root/"settings.json").exists():
        old = pilot.read(timing_root/"settings.json")
        for k in ("model", "controls", "cohort", "alignment", "extra_alignment"):
            if old[k] != settings[k]:
                raise ValueError("Timing pilot settings differ")
        for r in done:
            p = timing_root/"timing-only"/(row_id(r)+".json")
            if p.is_file():
                paths.append(p)
                expected.append((r, "timing-only"))
    scores = comparison.centroid.score_partial("pbif", spec["bank"], paths)
    by_case = defaultdict(dict)
    for row, (r, arm) in zip(scores, expected, strict=True):
        if row["arm"] != arm or any(row[k] != v for k, v in r.items()):
            raise ValueError("Mismatched scored answer")
        by_case[row_id(r)][arm] = row["metrics"]["instructions"]
    if len(done) == 40:
        write_json(OUT/"scores.json", [r for r in scores if r["arm"] == ARM])
    for s in STYLES:
        flags, matched = [], []
        for r in done:
            if r["style"] != s:
                continue
            k = r["question_id"], r["order"]
            original, target = (gold[(*k, style)]["instructions"] for style in (s, "terrified"))
            case = by_case[row_id(r)]
            bits = list(zip(original, case[ARM], target, strict=True))
            if len(bits) != 7:
                raise ValueError("Expected seven PBIF constraints")
            flags.extend(bits)
            if "timing-only" in case:
                matched.extend((*b,t) for b,t in zip(bits,case["timing-only"],strict=True))
        if flags:
            base, edited, target = (100*mean(c) for c in zip(*flags))
            print(f"{s} N={len(flags)//7}: native {base:.1f}%, phase {edited:.1f}%, terrified {target:.1f}%; "
                  f"{sum(not b and e for b,e,t in flags)} rescued / {sum(b and not e for b,e,t in flags)} broken; "
                  f"{sum(not b and t and e for b,e,t in flags)}/{sum(not b and t for b,e,t in flags)} terrified-only recovered.")
        if matched:
            eligible = [r for r in matched if not r[0] and r[2]]
            print(f"  Timing comparison N={len(matched)//7}: timing {100*mean(r[3] for r in matched):.1f}%, "
                  f"phase {100*mean(r[1] for r in matched):.1f}%; terrified-only phase only "
                  f"{sum(r[1] and not r[3] for r in eligible)}, timing only {sum(r[3] and not r[1] for r in eligible)}, "
                  f"both {sum(r[1] and r[3] for r in eligible)}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "run", "summary"))
    p.add_argument("--states", type=Path)
    p.add_argument("--output", type=Path, default=OUT/"fit.pt")
    args = p.parse_args()
    if (ROOT.parent/".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent/".hf_home"))
    if args.action == "fit":
        if args.states is None:
            p.error("fit requires --states")
        torch.set_num_threads(2)
        fit(args.states, args.output)
    elif args.action == "run":
        with lock(OUT/"worker.lock"):
            evaluate()
        summary()
    else:
        summary()
