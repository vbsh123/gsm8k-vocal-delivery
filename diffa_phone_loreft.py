"""Fit rank-four LoReFT on phone-aligned spoken IFEval states and evaluate held-out sad."""
import argparse
from contextlib import nullcontext
import gzip
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from statistics import mean

import torch
import diffa_carrier_timing as timing
import diffa_learned_semantic as learn
from v2.benchmarks import multiarith
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

pilot = timing.pilot
OUT = ROOT / "outputs/diffa-phone-loreft"
ALIGN = ROOT / "data/ifeval-phone-loreft-alignments.json.gz"
BANK = ROOT / "data/diffa_style_probe/multiarith-steering30.json"
STYLES = ("neutral", "angry", "happy")
ARM = "phone-loreft"
TASKS = (*timing.TASKS, "multiarith")
PBIF_STYLES = (*pilot.STARTING, pilot.TARGET)


def load_alignment():
    with gzip.open(ALIGN, "rt") as stream:
        return json.load(stream)


def sample_at(sequence, times):
    pos = (torch.tensor(times) * len(sequence) - 0.5).clamp(0, len(sequence)-1)
    left = pos.long()
    return torch.lerp(sequence[left].float(), sequence[(left+1).clamp(max=len(sequence)-1)].float(),
                      (pos-left)[:, None])


def matched_states(clip_a, clip_b, a, b):
    times_a, times_b = [], []
    for wa, wb in zip(clip_a["phones"], clip_b["phones"], strict=True):
        # Exclude a whole word if dictionary pronunciation variants differ.
        if [p[0] for p in wa] != [p[0] for p in wb]:
            continue
        for pa, pb in zip(wa, wb, strict=True):
            if min(pa[2], pb[2]) <= 0:
                continue
            for p, clip, times in [(pa, clip_a, times_a), (pb, clip_b, times_b)]:
                times.extend((p[1]+phase*p[2]) / (100*clip["seconds"]) for phase in (1/6, .5, 5/6))
    if not times_a:
        raise ValueError("No matching phones")
    return sample_at(a, times_a), sample_at(b, times_b)


def fit_states(directory, output):
    plan = load_alignment()
    pairs = {}
    for q, clips in plan["questions"].items():
        states = {s: learn.load(directory / f"{q}-{s}.pt") for s in (*STYLES, "terrified")}
        for s in STYLES:
            pairs[q,s] = matched_states(clips[s], clips["terrified"], states[s], states["terrified"])
    torch.manual_seed(42)
    edit = learn.Edit("loreft", torch.zeros(1, 1, 4096))
    optimizer = torch.optim.Adam(edit.parameters(), lr=.0005)
    keys = [(q,s) for q in plan["train"] for s in STYLES]
    for epoch in range(4):
        random.Random(42+epoch).shuffle(keys)
        for key in keys:
            x, target = pairs[key]
            objective = (edit(x)-target).square().mean()
            optimizer.zero_grad()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(edit.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    validation = []
    with torch.no_grad():
        for q in plan["valid"]:
            for s in STYLES:
                x, y = pairs[q,s]
                validation.append(dict(question=q, style=s, baseline=float((x-y).square().mean()),
                                       edited=float((edit(x)-y).square().mean())))
    learn.source.save_tensor(output, dict(edit=edit.state_dict(), alignment=digest(ALIGN),
                                         rank=4, epochs=4, seed=42, lr=.0005, validation=validation))
    print(f"Aligned held-out semantic MSE: {mean(r['baseline'] for r in validation):.5f} -> "
          f"{mean(r['edited'] for r in validation):.5f}", flush=True)


def checkpoint():
    return OUT / "fit.pt"


def prepare_fit():
    if checkpoint().is_file():
        load_edit("cpu")
        return
    packaged = ROOT / "data/diffa-phone-loreft-r4.pt"
    if packaged.is_file():
        snapshot = learn.load(packaged)
        if snapshot["alignment"] != digest(ALIGN):
            raise ValueError("Packaged edit has a different source alignment")
        learn.source.save_tensor(checkpoint(), snapshot)
        load_edit("cpu")
        return
    align = load_alignment()
    manifest = learn.read(learn.source.PLAN)
    ids = align["train"] + align["valid"]
    recordings = {q:{s:manifest["tasks"]["ifeval"][q][s] for s in (*STYLES, "terrified")} for q in ids}
    for q, styles in recordings.items():
        for s, (_, checksum) in styles.items():
            if checksum != align["questions"][q][s]["sha256"]:
                raise ValueError(f"Unexpected source recording {q}/{s}")
    learn.source.stage_recordings({"tasks":{"ifeval":recordings}},learn.source.OUT/"audio")
    directory = OUT/"states"
    with gpu(), torch.inference_mode():
        model = learn.Diffa(learn.ifeval.BUDGET)
        if model.checkpoint != manifest["checkpoint"]:
            raise ValueError("DIFFA revisions differ from fitting cohort")
        for q in ids:
            for style in (*STYLES, "terrified"):
                dest = directory / f"{q}-{style}.pt"
                if not dest.is_file():
                    native = learn.replay.inputs(model, learn.audio("ifeval",q,style), learn.ifeval.INSTRUCTION)
                    sequence = native["speech_embeds"][0, model.model.config.prompt_size:]
                    learn.source.save_tensor(dest,sequence.detach().cpu().contiguous().clone())
            print("Spoken IFEval captures", q, flush=True)
    del model
    torch.set_num_threads(2)
    fit_states(directory, checkpoint())


def load_edit(device):
    snap = learn.load(checkpoint())
    if snap["alignment"] != digest(ALIGN):
        raise ValueError("Checkpoint does not match the frozen alignment manifest")
    edit = learn.Edit("loreft", torch.zeros(1, 1, 4096))
    edit.load_state_dict(snap["edit"])
    return edit.to(device).eval()


def experiment(task):
    manifest = learn.read(learn.source.PLAN)
    if task == "multiarith":
        bank = learn.read(BANK)
        subset = {q:{s:manifest["tasks"][task][q][s] for s in ("sad","terrified")} for q in bank}
        learn.source.stage_recordings({"tasks":{task:subset}}, learn.source.OUT/"audio")
        settings = dict(bank=digest(BANK), manifest=digest(learn.source.PLAN), prompt=multiarith.INSTRUCTION)
        records = [dict(question_id=q, order="", style=s, prompt=multiarith.INSTRUCTION)
                   for q in bank for s in ("sad","terrified")]
        jobs = [(r,arm,learn.audio(task,r["question_id"],r["style"])) for r in records
                for arm in (("native", ARM) if r["style"]=="sad" else ("native",))]
        budget = multiarith.BUDGET
    else:
        spec, _ = timing.centroid.controls(task)
        bank = spec["bank"]
        base = pilot.OUT / task
        settings = dict(plan=digest(base/"plan.json"), controls=digest(base/"scores.json"),
                        model=digest(base/"model.json"))
        styles = PBIF_STYLES if task == "pbif" else ("sad",)
        waves = {style: pilot.OUT / "carriers" / (style + ".wav") for style in styles}
        for style, wave in waves.items():
            if digest(wave) != spec["hashes"][style]:
                raise ValueError(f"Changed {style} carrier")
        jobs = [(dict(case, style=style), ARM, waves[style])
                for case in spec["cases"] for style in styles]
        budget = spec["budget"]
    freeze(OUT/task/"settings.json", dict(**settings, budget=budget, weights=digest(checkpoint())))
    jobs = [(r,a,w,OUT/task/"answers"/a/(r["question_id"]+"-"+r["style"]+".json")) for r,a,w in jobs]
    pending = [j for j in jobs if not j[3].exists()]
    if pending:
        print(f"{task}: waiting for GPU for {len(pending)} generations", flush=True)
        with gpu(), torch.inference_mode():
            model = learn.Diffa(budget)
            if model.checkpoint != manifest["checkpoint"] or (
                    task != "multiarith" and model.settings != pilot.read(pilot.OUT/task/"model.json")):
                raise ValueError("Checkpoint or decoding controls differ")
            edit = load_edit(next(model.layers[0].parameters()).device)
            for i,(r,arm,w,path) in enumerate(pending,1):
                hook = learn.intervention(edit,model.model.config.prompt_size) if arm==ARM else nullcontext()
                with hook:
                    ans = model.generate(w,r["prompt"])
                write_json(path,dict(record=r,arm=arm,**ans))
                print(f"{task} {i}/{len(pending)} {r['question_id']} {r['style']} {arm}",flush=True)
    answers = []
    for r,arm,_,path in jobs:
        a = pilot.read(path)
        if a["record"] != r or a["arm"] != arm:
            raise ValueError(f"Unexpected saved answer at {path}")
        answers.append(a)
    cache = OUT/task/"release" if task=="multiarith" else timing.centroid.scorer_cache(task)
    write_json(score_path(task),pilot.score_rows(task,cache,bank,answers))


def score_path(task):
    return OUT / task / ("scores-five-styles.json" if task == "pbif" else "scores.json")


def pbif_summary():
    spec, gold = timing.centroid.controls("pbif")
    expected = {(c["question_id"], c["order"], style): dict(c, style=style)
                for c in spec["cases"] for style in PBIF_STYLES}
    path = score_path("pbif")
    if path.exists():
        rows = pilot.read(path)
        if len(rows) != len(expected):
            raise ValueError("Incomplete final PBIF scores")
    else:
        # Score a read-only snapshot using an isolated copy of the PBIF scorer.
        files = sorted((OUT / "pbif" / "answers" / ARM).glob("*.json"))
        rows = timing.centroid.score_partial("pbif", spec["bank"], files) if files else []
    seen = set()
    groups = {s: [] for s in PBIF_STYLES}
    for row in rows:
        key = row["question_id"], row["order"], row["style"]
        if key in seen or key not in expected or row["arm"] != ARM or row["prompt"] != expected[key]["prompt"]:
            raise ValueError(f"Unexpected PBIF score: {key}")
        seen.add(key)
        groups[row["style"]].append((gold[key], row["metrics"], gold[(*key[:2], pilot.TARGET)]))
    print(f"PBIF {len(seen)}/100 scored. Scores are fractions of the seven constraints met.")
    for style, cases in [*groups.items(), ("all", [case for group in groups.values() for case in group])]:
        if not cases:
            print(f"  {style}: awaiting answers")
            continue
        native, steered, target = (100 * mean(v["constraints"] for v in group) for group in zip(*cases))
        flags = [bits for case in cases for bits in zip(*(v["instructions"] for v in case), strict=True)]
        rescued = sum(not a and b for a,b,_ in flags)
        broken = sum(a and not b for a,b,_ in flags)
        print(f"  {style} N={len(cases)}: native {native:.1f}% -> LoReFT {steered:.1f}% "
              f"({steered-native:+.2f} pp); natural terrified {target:.1f}%; "
              f"{rescued} rescued / {broken} broken constraints.")


def summary(task="pbif"):
    if task == "pbif":
        pbif_summary()
        return
    if not checkpoint().is_file():
        print("Awaiting fitted phone-LoReFT edit.")
        return
    snap = learn.load(checkpoint())
    validation = snap["validation"]
    print(f"Spoken IFEval validation MSE: {mean(v['baseline'] for v in validation):.5f} -> "
          f"{mean(v['edited'] for v in validation):.5f}")
    path = OUT/task/"scores.json"
    if not path.is_file():
        n = len(list((OUT/task/"answers").glob("*/*.json")))
        print(f"{task}: {n}/{90 if task=='multiarith' else 20} saved")
        return
    rows = pilot.read(path)
    if task == "multiarith":
        gold = {(r["question_id"],r["order"],r["style"]):r["metrics"] for r in rows if r["arm"]=="native"}
        metric = "flexible-numeric"
    else:
        _,gold = timing.centroid.controls(task)
        metric = pilot.ENDPOINT[task]
    values = []
    hits = total = 0
    for r in rows:
        if r["arm"] != ARM:
            continue
        k = r["question_id"],r["order"]
        base, ref = [gold[(*k,s)] for s in ("sad","terrified")]
        edited = r["metrics"]
        values.append((base[metric],edited[metric],ref[metric]))
        flags = [v["instructions"] if task=="pbif" else [v[metric]] for v in (base,edited,ref)]
        for a,b,c in zip(*flags,strict=True):
            total += int(c and not a)
            hits += int(c and b and not a)
    a,b,c = [100*mean(x) for x in zip(*values)]
    print(f"{task} N={len(values)}: sad {a:.1f}% -> {b:.1f}% ({b-a:+.2f} pp); terrified {c:.1f}%; "
          f"{sum(y>x for x,y,_ in values)} improved / {sum(y<x for x,y,_ in values)} worsened; "
          f"{hits}/{total} terrified-only {'constraints' if task=='pbif' else 'passes'} recovered.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","queue","summary","evaluate","fit"))
    parser.add_argument("task",nargs="?",choices=TASKS)
    parser.add_argument("--states",type=Path)
    parser.add_argument("--output",type=Path,default=OUT/"refit.pt")
    args=parser.parse_args()
    if (ROOT.parent/".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME",str(ROOT.parent/".hf_home"))
    if args.action=="fit":
        if not args.states:
            parser.error("--states must contain pre-L0 semantic sequences")
        torch.set_num_threads(2)
        fit_states(args.states,args.output)
    elif args.action=="summary":
        summary(args.task or "pbif")
    elif args.action=="evaluate":
        if not args.task:
            parser.error("Specify a task")
        experiment(args.task)
    else:
        with lock(OUT/"worker.lock", wait=args.action == "queue"):
            prepare_fit()
            task = args.task or "pbif"
            subprocess.run([sys.executable,"-u",__file__,"evaluate",task],check=True)
        summary(task)
