"""Matched-prefix angry-minus-neutral fitting on original spoken Kimi IFEval, 2k."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

from v2.benchmarks import ifeval
from v2.experiment import save_tensor
from v2.kimi import Kimi
from v2.recordings import clip_path
from v2.scoring import paired
from v2.utils import ROOT, digest, freeze, gpu, lock, read_rows, write_json

SOURCE = ROOT / "outputs/v2/kimi-spoken-2048/ifeval"
OUT = ROOT / "outputs/kimi-spoken-ifeval-aligned-fit-2048"
SPLIT = ROOT / "configs/ifeval-spoken508-split.json"
LAYERS = (14, 21, 27)
ALL_LAYERS = tuple(range(28))
POSITIONS = (0, 1, 4, 8, 16)  # count of answer tokens already consumed
STRENGTHS = (1, -1)


def read(path):
    return json.loads(path.read_text())


def partition(split):
    pool = sorted(split["collection_ids"])
    test = sorted(split["test_ids"])
    if len(set(pool + test)) != 508 or len(pool) != 254 or len(test) != 254:
        raise ValueError("Expected disjoint historical 254/254 split")
    dev = set(random.Random(42).sample(pool, 64))
    return dict(fit=[q for q in pool if q not in dev], dev=sorted(dev), test=test)


def prepare(source, out, layers=LAYERS):
    plan = read(source / "plan.json")
    if (plan["model"], plan["placement"], plan["benchmark"], plan["budget"]) != (
        "kimi", "spoken", "ifeval", 2048
    ) or plan.get("kimi_audio_first"):
        raise ValueError("Expected original-order spoken Kimi IFEval at 2k")
    splits = partition(read(SPLIT))
    ids = {q for group in splits.values() for q in group}
    if ids != set(plan["bank"]):
        raise ValueError("Historical IDs differ from the input bank")
    sha = digest(source / "plan.json")
    records = {(r["question_id"], r["style"]): r for r in plan["records"] if r["style"] in ("neutral", "angry")}
    controls = {}
    for row in read_rows(source / "natural/scores.jsonl"):
        r = row["record"]
        if r["style"] not in ("neutral", "angry"):
            continue
        key = r["question_id"], r["style"]
        if key in controls or r != records[key] or row["plan_sha256"] != sha:
            raise ValueError(f"Invalid archived control {key}")
        controls[key] = row
    if set(controls) != {(q, s) for q in ids for s in ("neutral", "angry")}:
        raise ValueError("Incomplete natural neutral/angry controls")
    freeze(out / "protocol.json", dict(version=1, splits=splits, layers=list(layers),
           prefix_lengths=list(POSITIONS), strengths=list(STRENGTHS), source_plan=sha,
           natural_scores=digest(source / "natural/scores.jsonl"), model=read(source / "model.json")))
    return splits, controls


def checked_input(source, row):
    r = row["record"]
    path = clip_path(source, r["clip"])
    if read(path.with_suffix(".json"))["audio_sha256"] != row["audio_sha256"]:
        raise ValueError(f"Waveform differs from scored control: {path}")
    return path, r["prompt"]


def trace(model, sampler, inputs, *, forced=None, short=False, layers=(), margin=None, positions=POSITIONS):
    """Capture states before sampling. Replay the supplied native token IDs, including EOS."""
    import torch
    emitted, preferred, margins = [], [], []
    sums, snapshots, calls = {}, {}, {layer: 0 for layer in layers}
    original = sampler.sample_text_logits

    def capture(layer):
        def hook(module, args, output):
            index = calls[layer]
            calls[layer] += 1
            h = output[0][0, -1].detach().float()
            if layer not in sums:
                sums[layer] = torch.zeros_like(h)
            sums[layer].add_(h)
            if index in positions:
                snapshots[layer, index] = h.clone()
        return hook

    def sample(instance, logits, *args, **kwargs):
        i = len(emitted)
        if margin and i == margin[0]:
            _, native, donor = margin
            scores = logits.reshape(-1, logits.shape[-1])[-1].float()
            margins.append((scores[donor] - scores[native]).item())
        result = original(instance, logits, *args, **kwargs)
        native = int(result.item())
        if i <= positions[-1]:
            preferred.append(native)
        value = native if forced is None else forced[i]
        emitted.append(value)
        return result if value == native else result.new_full(result.shape, value)

    budget = len(forced) if forced is not None else positions[-1] + 1 if short else model.budget
    with ExitStack() as stack:
        for layer in layers:
            handle = model.layers[layer].register_forward_hook(capture(layer))
            stack.callback(handle.remove)
        stack.enter_context(patch.object(sampler, "sample_text_logits", sample))
        stack.enter_context(patch.object(model, "budget", budget))
        answer = model.generate(*inputs)
    if not emitted or any(n != len(emitted) for n in calls.values()) or (forced is not None and emitted != forced):
        raise ValueError("Native forward/sampler positions or forced history did not match")
    return dict(answer=answer["response"], ids=preferred, snapshots=snapshots,
                means={l: h / len(emitted) for l, h in sums.items()}, margins=margins)


def aligned_difference(neutral, replay, layers):
    import torch
    positions = [i for i in POSITIONS if i < len(neutral["ids"])]
    aligned = torch.stack([torch.stack([replay["snapshots"][l, i] - neutral["snapshots"][l, i]
                           for i in positions]).mean(0) for l in layers])
    return aligned, positions


def fit_one(model, sampler, source, controls, q, layers=LAYERS):
    import torch
    natural = {}
    for style in ("neutral", "angry"):
        row = controls[q, style]
        natural[style] = trace(model, sampler, checked_input(source, row), layers=layers)
        if natural[style]["answer"] != row["response"]:
            raise ValueError(f"Native replay differs on fitting prompt {q}/{style}")
    neutral, angry = natural["neutral"], natural["angry"]
    replay = trace(model, sampler, checked_input(source, controls[q, "angry"]),
                   forced=neutral["ids"], layers=layers)
    aligned, positions = aligned_difference(neutral, replay, layers)
    whole = torch.stack([angry["means"][l] - neutral["means"][l] for l in layers])
    return dict(q=q, aligned=aligned.cpu(), whole=whole.cpu(), positions=positions)


def fit(model, sampler, source, out, controls, ids, layers=LAYERS):
    import torch
    totals = {}
    for i, q in enumerate(ids, 1):
        path = out / "pairs" / f"{q}.pt"
        if not path.exists():
            save_tensor(path, fit_one(model, sampler, source, controls, q, layers))
            print(f"fit {i}/{len(ids)} {q}", flush=True)
        pair = torch.load(path, map_location="cpu", weights_only=True)
        for name in ("aligned", "whole"):
            h = pair[name].double()
            if pair["q"] != q or h.shape != (len(layers), 3584) or not h.isfinite().all():
                raise ValueError(f"Incompatible fit pair {path}")
            totals[name] = totals.get(name, 0) + h
    vectors = {name: (value / len(ids)).float() for name, value in totals.items()}
    noise = torch.randn(vectors["aligned"].shape, generator=torch.Generator().manual_seed(42))
    vectors["random"] = noise * (vectors["aligned"].norm(dim=1) / noise.norm(dim=1))[:, None]
    path = out / "vectors.pt"
    if path.exists():
        old = torch.load(path, map_location="cpu", weights_only=True)
        if any(not torch.equal(old[k], v) for k,v in vectors.items()):
            raise ValueError("Frozen vectors differ from fitting pairs")
    else:
        save_tensor(path, vectors)
    return vectors


@contextmanager
def edit(model, layer, vector, strength):
    index = 0
    def hook(module, inputs, outputs):
        nonlocal index
        i = index
        index += 1
        if i in POSITIONS and strength:
            h = outputs[0].clone()
            h[:, -1] += strength * vector.to(h)
            return (h, *outputs[1:])
    handle = model.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def diagnostic(model, sampler, source, controls, q):
    n = trace(model, sampler, checked_input(source, controls[q, "neutral"]), short=True)["ids"]
    a = trace(model, sampler, checked_input(source, controls[q, "angry"]), forced=n)["ids"]
    for i in POSITIONS:
        if i < len(n) and n[i] != a[i]:
            return dict(prefix=n[:i+1], target=[i, n[i], a[i]])
    return dict(prefix=[], target=[])


def arm_name(arm):
    method, layer, strength = arm
    return f"{method}-L{layer}-x{strength}"


def sweep(model, sampler, source, out, controls, ids, split, arms, vectors, layers=LAYERS):
    for q in ids:
        base = controls[q, "neutral"]
        inputs = checked_input(source, base)
        diag = None
        if split == "dev":
            path = out / "diagnostic" / f"{q}.json"
            if not path.exists():
                write_json(path, diagnostic(model, sampler, source, controls, q))
            diag = read(path)
        for arm in arms:
            method, layer, strength = arm
            target = out / split / arm_name(arm) / f"{q}.json"
            if target.exists():
                continue
            vector = vectors[method][layers.index(layer)]
            with edit(model, layer, vector, strength):
                response = model.generate(*inputs)["response"]
            if strength == 0 and response != base["response"]:
                raise ValueError(f"Zero-strength replay differs: {q}")
            margin = None
            if diag and diag["target"]:
                with edit(model, layer, vector, strength):
                    margins = trace(model, sampler, inputs, forced=diag["prefix"], margin=diag["target"])["margins"]
                margin, = margins
            write_json(target, dict(q=q, arm=arm_name(arm), response=response, margin=margin))
        print(f"{split} {q}: {len(arms)} arms saved", flush=True)


def score(out, source, split, ids, controls, arms):
    results = {}
    bank = read(source / "plan.json")["bank"]
    for arm in arms:
        name = arm_name(arm)
        rows = [read(out / split / name / f"{q}.json") for q in ids]
        if any(r["q"] != q or r["arm"] != name for q,r in zip(ids, rows)):
            raise ValueError("Saved answer identity mismatch")
        metrics = ifeval.score(source / "release", bank, [dict(question_id=r["q"], response=r["response"]) for r in rows])
        result = {}
        for key in ("strict_prompt", "loose_prompt"):
            triples = [(controls[q,"neutral"]["metrics"][key], controls[q,"angry"]["metrics"][key], m[key])
                       for q, m in zip(ids, metrics, strict=True)]
            result[key] = dict(**paired([(n,e) for n,a,e in triples]), angry=sum(a for n,a,e in triples),
                               angry_only=sum(a and not n for n,a,e in triples),
                               recovered=sum(a and not n and e for n,a,e in triples))
        if split == "dev":
            zero_dir = out / split / arm_name(ZERO)
            changes = [r["margin"] - read(zero_dir / f"{r['q']}.json")["margin"] for r in rows if r["margin"] is not None]
            result["donor_margin"] = dict(n=len(changes), increased=sum(d>0 for d in changes),
                                          mean_change=sum(changes)/len(changes) if changes else None)
        results[name] = result
    write_json(out / f"{split}-scores.json", results)
    return results


ZERO = ("aligned", LAYERS[0], 0)


def development_arms(layers):
    return [ZERO, *(("aligned", layer, strength) for layer in layers for strength in STRENGTHS)]


DEV = development_arms(LAYERS)


def select(results, arms=DEV):
    # Ties follow the frozen layer/strength order. Retain the strongest active
    # candidate for the test comparison even if development favored zero.
    return max(arms[1:], key=lambda arm: results[arm_name(arm)]["strict_prompt"]["steered_correct"])


def comparators(winner):
    _, layer, strength = winner
    return [(method, layer, strength) for method in ("whole", "random")]


def run(source, out, splits, controls, layers=LAYERS, fit_only=False):
    import torch
    with gpu(), torch.inference_mode():
        model = Kimi(2048)
        from kimia_infer.utils.sampler import KimiASampler

        if model.settings != read(source / "model.json"):
            raise ValueError("Decoder settings differ from the archived natural controls")
        vectors = fit(model, KimiASampler, source, out, controls, splits["fit"], layers)
        if fit_only:
            return
        dev = development_arms(layers)

        def generate(split, arms):
            sweep(model, KimiASampler, source, out, controls, splits[split], split, arms, vectors, layers)
        def official(stage):
            subprocess.run([str(ROOT/".venv-diffa/bin/python"), __file__, stage,
                            "--source", str(source), "--out", str(out),
                            *(["--all-layers"] if layers == ALL_LAYERS else [])], check=True)
        generate("dev", dev)
        official("select")
        winner = tuple(read(out / "winner.json")["arm"])
        generate("dev", comparators(winner))
        official("score-dev")
        generate("test", [ZERO, winner, *comparators(winner)])
        official("score-test")


def live_scores(source, out, layers):
    splits, controls = prepare(source, out, layers)
    bank = read(source / "plan.json")["bank"]
    winner_file = out / "winner.json"
    winner = tuple(read(winner_file)["arm"]) if winner_file.exists() else None
    groups = [("dev", development_arms(layers))]
    if winner:
        groups.extend([("dev", comparators(winner)), ("test", [ZERO, winner, *comparators(winner)])])
    for split, arms in groups:
        saved = out / f"{split}-scores.json"
        official = read(saved) if saved.exists() else {}
        if all(arm_name(a) in official for a in arms):
            continue
        names = [arm_name(a) for a in arms]
        folders = [out / split / name for name in names]
        ids = [q for q in splits[split] if all((folder / f"{q}.json").is_file() for folder in folders)]
        if not ids:
            if any(next(folder.glob("*.json"), None) for folder in folders):
                print(f"{split}: waiting for the first question with all {len(arms)} comparison answers.")
            continue
        # Many arms generate exactly the same text for the same prompt.
        cached = {(q, c["response"]): c["metrics"] for (q, _), c in controls.items()}
        rows = {}
        for name, folder in zip(names, folders):
            keys = []
            for q in ids:
                row = read(folder / f"{q}.json")
                if row["arm"] != name or row["q"] != q:
                    raise ValueError(f"Saved answer identity mismatch in {folder}")
                keys.append((q, row["response"]))
            rows[name] = keys
        missing = list(dict.fromkeys(k for keys in rows.values() for k in keys if k not in cached))
        if missing:
            scored = ifeval.score(source / "release", bank, [dict(question_id=q, response=t) for q,t in missing])
            cached.update(zip(missing, scored, strict=True))
        print(f"Live {split}, {len(ids)}/{len(splits[split])} common questions. Strict / loose prompt passes.")
        for style in ("neutral", "angry"):
            metrics = [controls[q,style]["metrics"] for q in ids]
            print(f"  natural {style}: {sum(m['strict_prompt'] for m in metrics)} / {sum(m['loose_prompt'] for m in metrics)}")
        print("  arm                      strict / loose     strict rescued / broken vs neutral")
        for name, keys in rows.items():
            scores = [cached[k] for k in keys]
            pairs = [(controls[q,"neutral"]["metrics"]["strict_prompt"], m["strict_prompt"]) for q,m in zip(ids,scores)]
            wins = sum(e and not n for n,e in pairs)
            losses = sum(n and not e for n,e in pairs)
            print(f"  {name:24} {sum(m['strict_prompt'] for m in scores):3} / {sum(m['loose_prompt'] for m in scores):3}"
                  f"               {wins} / {losses}")


def summary(out, layers=LAYERS):
    for split, expected in (("pairs", 190), ("dev", 64 * (len(development_arms(layers)) + 2)), ("test", 254 * 4)):
        path = out / split
        pattern = "*.pt" if split == "pairs" else "*/*.json"
        print(f"{split}: {sum(1 for _ in path.glob(pattern))}/{expected} saved")
        scores = out / f"{split}-scores.json"
        if scores.exists():
            for arm,r in read(scores).items():
                s = r["strict_prompt"]
                print(f"  {arm}: neutral {s['baseline_correct']}, angry {s['angry']}, edited {s['steered_correct']}"
                      f"/{s['pairs']}; {s['wins']} rescued / {s['losses']} broken, {s['gain_pp']:+.2f} pp,"
                      f" CI {s['ci95_gain_pp']}, exact p={s['mcnemar_exact_p']:.4g}; angry-only {s['recovered']}/{s['angry_only']}")
                if "donor_margin" in r:
                    print("    matched-prefix margin:", r["donor_margin"])
    if (out / "winner.json").exists():
        print("Frozen selection:", read(out / "winner.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "fit", "run", "summary", "live-scores", "select", "score-dev", "score-test"))
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--all-layers", action="store_true", help="Fit and screen each answer layer L0–L27 independently.")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    layers = ALL_LAYERS if args.all_layers else LAYERS
    dev = development_arms(layers)
    default_out = OUT.with_name(OUT.name + "-all-layers") if args.all_layers else OUT
    source, out = args.source.resolve(), (args.out or default_out).resolve()
    if args.action == "summary":
        summary(out, layers)
        if (out / "dev").is_dir() and not (out / "test-scores.json").exists():
            scorer = ROOT / ".venv-diffa/bin/python"
            sys.stdout.flush()
            subprocess.run([str(scorer) if scorer.is_file() else sys.executable, __file__, "live-scores",
                            "--source", str(source), "--out", str(out),
                            *(["--all-layers"] if args.all_layers else [])], check=True)
        return
    if args.action == "live-scores":
        live_scores(source, out, layers)
        return
    splits, controls = prepare(source, out, layers)
    if args.action == "prepare":
        print(f"{len(layers)} answer layers; 190 fit / 64 development / 254 held-out prompts; complete 2k natural controls verified.")
    elif args.action in ("run", "fit"):
        if (ROOT.parent / ".hf_home").is_dir():
            os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
        with lock(out / "worker.lock"):
            run(source, out, splits, controls, layers, fit_only=args.action == "fit")
        summary(out, layers)
    elif args.action == "select":
        results = score(out, source, "dev", splits["dev"], controls, dev)
        best = select(results, dev)
        freeze(out / "winner.json", dict(arm=list(best), strict_beats_zero=(
            results[arm_name(best)]["strict_prompt"]["steered_correct"] >
            results[arm_name(ZERO)]["strict_prompt"]["steered_correct"])))
    else:
        winner = tuple(read(out / "winner.json")["arm"])
        split = args.action.removeprefix("score-")
        arms = dev + comparators(winner) if split == "dev" else [ZERO, winner, *comparators(winner)]
        score(out, source, split, splits[split], controls, arms)


if __name__ == "__main__":
    main()
