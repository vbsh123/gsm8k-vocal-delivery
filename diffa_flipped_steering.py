"""Paired L31 full-answer-buffer ×1 steering for written IFEval and PBIF."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
from zipfile import ZipFile

import ifeval_carrier as carrier
import kimi_ifeval_flip as written
import pbif_emotions as pbif
from diffa_model_receipts import model_revisions
from extract_audio_vectors import save_tensor
from kimi_spoken_ifeval import SPLIT
from pbif_steering import LAYER, capture, split_requests
from phi4_queued_workers import gpu_queue
from phi4_sweep import job_lock
from run_diffa_spoken_prompt import saved
from steer import install_interventions
from winning_diffa_sweeps import atomic_text, digest, freeze

INPUTS = Path("inputs/flipped-steering")
MANIFESTS = {
    "ifeval": ("kimi-ifeval-flip-inputs.zip", "sha256.json",
               "55177da8d5d3c17154ea6fe4350ae81b2857cf6a578931dfca05e5e68b0ce376"),
    "pbif": ("kimi-pbif-inputs.zip", "carriers.json",
             "7f9bbafc6fc2e0a4975e38a4a65438f2b8859d15598f701cde393b643f380cad"),
}


def unpack(task, folder):
    name, manifest, checksum = MANIFESTS[task]
    bundle = next((d/name for d in (INPUTS, Path("/workspace"), Path("outputs"), Path(".")) if (d/name).is_file()), None)
    if bundle is None:
        raise FileNotFoundError(f"Place {name} in {INPUTS} or /workspace.")
    clips = {}
    with ZipFile(bundle) as archive:
        content = archive.read(manifest)
        if sha256(content).hexdigest() != checksum:
            raise ValueError(f"Unexpected original {task} carrier manifest")
        hashes = json.loads(content)
        rates = carrier.RATES if task == "ifeval" else (0,)
        for rate in rates:
            for style in written.STYLES:
                wav = f"rate{rate:+d}-{style}.wav" if task == "ifeval" else f"{style}.wav"
                path = folder/"audio"/wav
                data = archive.read(wav)
                expected = hashes[wav if task == "ifeval" else style]
                if sha256(data).hexdigest() != expected:
                    raise ValueError(f"Changed carrier {wav}")
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(data)
                clips[rate,style] = dict(voice="en-US-JennyNeural", audio_file=str(path.resolve()), audio_sha256=expected)
        if task == "pbif":
            cache = folder/"upstream"
            cache.mkdir(exist_ok=True)
            for name, (_, expected) in pbif.SOURCES.items():
                data = archive.read("upstream/"+name)
                if sha256(data).hexdigest() != expected:
                    raise ValueError(f"Changed PBIF release file {name}")
                (cache/name).write_bytes(data)
    return clips


def ifeval_split(bank):
    split = json.loads(SPLIT.read_text())
    fit, test = split["collection_ids"], split["test_ids"]
    extra = sorted(bank.keys() - set(fit+test))
    if (len(fit) != 254 or len(test) != 254 or len(extra) != 33 or len(set(fit+test)) != 508
            or len(bank) != 541 or split["official_revision"] != carrier.official.REVISION):
        raise ValueError("Unexpected original IFEval split or revision")
    random.Random(42).shuffle(extra)
    return fit+extra[:16], test+extra[16:]


def condition(order, style):
    return f"{order}/{style}" if order else style


def prepare(task, folder, *, default_rate=False):
    if not default_rate:
        clips = unpack(task, folder)
    if task == "pbif":
        bank = pbif.question_bank(folder/"upstream")
        styles = pbif.ADDED_STYLES
        source = pbif.make_plan(bank, clips, carrier, ("neutral", *styles))
        fit, test = split_requests(bank)
        orders = pbif.ORDERS
        pbif.registry(folder/"upstream", prepare=True)
    else:
        bank = written.bank()
        styles = written.STYLES[1:]
        if default_rate:
            from ifeval_default_carriers import source as default_source
            source = default_source(folder, bank, written.STYLES)
        else:
            source = carrier.build_plan(bank, clips, written.STYLES)
        fit, test = ifeval_split(bank)
        orders = ("",)
    src = folder/"source.json"
    freeze(src, source)
    test_set = set(test)
    records = []
    for r in source["records"]:
        if r["question_id"] in test_set and r["style"] == "neutral":
            for style in ("neutral", *styles):
                records.append(dict(r, condition=condition(r.get("order", ""), style), vector_style=style))
    plan = dict(task=task, protocol="diffa-flipped-full-answer-x1-v1",
                layer=LAYER, group="answer", strength=1., max_new_tokens=source["max_new_tokens"],
                recipe=source["recipe"], model_revisions=model_revisions(), source_sha256=digest(src),
                collection_ids=fit, test_ids=test, styles=list(styles), orders=list(orders), records=records)
    freeze(folder/"run_config.json", plan)
    print(f"{task}: {len(fit)} fitting, {len(test)} held out, {len(records)} held-out responses.", flush=True)
    return plan, source


def fit_vectors(folder, plan, source, layer, generate, receipt):
    import torch
    ids, styles = plan["collection_ids"], plan["styles"]
    inputs = {(r["question_id"], r["condition"]): r for r in source["records"]}
    checkpoint = folder/"fit.pt"
    state = dict(ids=[], sums={}, config_sha256=receipt)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (state["config_sha256"] != receipt or state["ids"] != ids[:len(state["ids"])]
                or (state["ids"] and set(state["sums"]) != set(styles))):
            raise ValueError("Incompatible fit checkpoint")
    for q in ids[len(state["ids"]):]:
        for order in plan["orders"]:
            def trace(style):
                return capture(layer, generate, inputs[q, condition(order, style)], plan["max_new_tokens"])
            neutral = trace("neutral")
            for style in styles:
                emotion = trace(style)
                n = min(len(neutral), len(emotion))
                delta = (emotion[:n]-neutral[:n]).mean(0).double()/len(plan["orders"])
                if not delta.isfinite().all():
                    raise ValueError(f"Non-finite fitting difference for {q}/{style}")
                if style not in state["sums"]:
                    state["sums"][style] = torch.zeros_like(delta)
                state["sums"][style] += delta
        state["ids"].append(q)
        save_tensor(torch, state, checkpoint)
        print(f"Fit {len(state['ids'])}/{len(ids)} {q}, all styles.", flush=True)
    vectors = {s:(state["sums"][s]/len(ids)).float() for s in styles}
    path = folder/"style-vectors.pt"
    if not path.exists():
        save_tensor(torch, dict(config_sha256=receipt, vectors=vectors, collection_ids=ids), path)
    else:
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if (cached["config_sha256"] != receipt or cached["collection_ids"] != ids
                or any(not torch.equal(cached["vectors"][s], v) for s,v in vectors.items())):
            raise ValueError("Saved vectors differ from fit checkpoint")
    return vectors


def evaluate(folder, plan, rows, layers, generate, vectors, receipt, *, vector_file=None):
    target = next(layers[LAYER].parameters())
    vectors = {s:v.to(target) for s,v in vectors.items()}
    checksum = digest(vector_file or folder/"style-vectors.pt")
    if any(r["vectors_sha256"] != checksum for r in rows.values()):
        raise ValueError("Saved responses refer to different vectors")
    count = len(rows)
    with (folder/"deliveries.jsonl").open("a") as stream:
        for r in plan["records"]:
            if (r["question_id"], r["condition"]) in rows:
                continue
            style = r["vector_style"]
            edit = nullcontext() if style == "neutral" else install_interventions(
                layers, {(LAYER, "answer"):vectors[style]}, [dict(layer=LAYER, group="answer", strength=1.)],
                {}, plan["max_new_tokens"])
            with edit as hooks:
                response = generate(r)
            forwards = hooks[0]["state"]["steered"] if hooks else 0
            if style != "neutral" and forwards == 0:
                raise ValueError(f"Steering hook did not fire for {r['condition']}")
            row = dict(r, **response, run_config_sha256=receipt, vectors_sha256=checksum, steered_forwards=forwards)
            stream.write(json.dumps(row)+"\n")
            stream.flush()
            count += 1
            print(f"{count}/{len(plan['records'])} {r['question_id']} {r['condition']}", flush=True)


def summary(folder, plan):
    import torch
    src = folder/"source.json"
    if digest(src) != plan["source_sha256"]:
        raise ValueError("Source plan changed")
    source = json.loads(src.read_text())
    checkpoint = folder/"fit.pt"
    fitted = len(torch.load(checkpoint, map_location="cpu", weights_only=True)["ids"]) if checkpoint.exists() else 0
    rows = saved(folder, plan)
    print(f"Fit {fitted}/{len(plan['collection_ids'])} prompts. "
          f"Held-out responses {len(rows)}/{len(plan['records'])}.")
    if not rows:
        return
    bank = {q:source["bank"][q] for q in plan["test_ids"]}
    if plan["task"] == "pbif":
        print("All emotion labels below denote ×1 steering on neutral carrier audio.")
        pbif.report(folder, dict(plan, bank=bank), rows, pbif.registry(folder/"upstream"), ("neutral", *plan["styles"]))
        return
    evaluator = carrier.official.official_scorer()
    scores = {(q,s):carrier.official.score(bank[q], r["response"], evaluator) for (q,s),r in rows.items()}
    results = {}
    for style in plan["styles"]:
        ids = [q for q in bank if (q,style) in scores and (q,"neutral") in scores]
        if not ids:
            continue
        for mode in ("strict","loose"):
            result = carrier.paired([(scores[q,"neutral"][mode]["prompt"], scores[q,style][mode]["prompt"]) for q in ids])
            results[f"{style}/{mode}"] = result
            print(f"{style} ×1 {mode} N={len(ids)}: {result['baseline_correct']} -> {result['steered_correct']}, "
                  f"{result['gain_pp']:+.2f} pp, 95% CI {result['ci95_gain_pp']}, p={result['mcnemar_exact_p']:.4g}")
    atomic_text(folder/"summary.json", json.dumps(results, indent=2)+"\n")


def overlap_groups(eligible, changed, styles):
    """Group eligible prompts by the exact set of directions that changed their outcome."""
    patterns = {}
    for q in eligible:
        pattern = tuple(s for s in styles if q in changed[s])
        patterns.setdefault(pattern, []).append(q)
    histogram = [sum(len(ids) for group, ids in patterns.items() if len(group) == n)
                 for n in range(len(styles)+1)]
    pairs = []
    for a,b in combinations(styles, 2):
        left, right = changed[a], changed[b]
        union = len(left | right)
        shared = len(left & right)
        pairs.append(dict(pair=[a,b], shared=shared, union=union,
                          jaccard=shared/union if union else None,
                          expected_uniform=len(left)*len(right)/len(eligible) if eligible else None))
    return dict(eligible=len(eligible), counts={s:len(changed[s]) for s in styles},
                by_number_of_directions=histogram, pairs=pairs,
                patterns=[dict(directions=list(group), ids=ids) for group,ids in patterns.items()])


def overlap(folder, plan):
    src = folder/"source.json"
    if digest(src) != plan["source_sha256"]:
        raise ValueError("Source prompt bank changed")
    bank = json.loads(src.read_text())["bank"]
    ids, styles = plan["test_ids"], plan["styles"]
    rows = saved(folder, plan)
    expected = {(q,s) for q in ids for s in ("neutral", *styles)}
    if set(rows) != expected:
        raise ValueError(f"Overlap requires the matched held-out outputs: {len(rows)}/{len(expected)} saved")
    evaluator = carrier.official.official_scorer()
    scores = {key:carrier.official.score(bank[key[0]], row["response"], evaluator) for key,row in rows.items()}
    report = {}
    for mode in ("strict", "loose"):
        for label, baseline in (("rescues", False), ("breaks", True)):
            eligible = [q for q in ids if scores[q,"neutral"][mode]["prompt"] == baseline]
            changed = {s:{q for q in eligible if scores[q,s][mode]["prompt"] != baseline} for s in styles}
            group = overlap_groups(eligible, changed, styles)
            report[f"{mode}/{label}"] = group
            hist = group["by_number_of_directions"]
            print(f"{mode} {label} on {len(eligible)} eligible prompts · "
                  f"{sum(hist[1:])} changed by any, {hist[1]} by exactly one, "
                  f"{sum(hist[2:])} by at least two, {hist[-1]} by all four.")
            print("  Totals: " + ", ".join(f"{s} {n}" for s,n in group["counts"].items()))
            for pair in group["pairs"]:
                expected_count = pair["expected_uniform"]
                ref = "—" if expected_count is None else f"{expected_count:.1f}"
                print(f"  {' / '.join(pair['pair'])}: {pair['shared']}/{pair['union']} shared/union "
                      f"(uniform random overlap at these counts: {ref} prompts)")
    path = folder/"overlap.json"
    atomic_text(path, json.dumps(report, indent=2)+"\n")
    print(f"Prompt IDs by exact combination: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*MANIFESTS, "ifeval-default"))
    parser.add_argument("action", choices=("prepare","run","summary","overlap"))
    args = parser.parse_args()
    folder = Path("outputs")/f"diffa-{args.task}-flipped-emotion-x1"
    default_rate = args.task == "ifeval-default"
    if default_rate:
        args.task = "ifeval"
    config = folder/"run_config.json"
    if args.action == "overlap":
        if args.task != "ifeval":
            parser.error("overlap uses binary IFEval prompt passes")
        overlap(folder, json.loads(config.read_text()))
        return
    if args.action == "summary":
        if config.is_file():
            summary(folder, json.loads(config.read_text()))
        else:
            print("Awaiting preparation.")
        return
    with job_lock(folder):
        plan, source = prepare(args.task, folder, default_rate=default_rate)
        if args.action == "prepare":
            return
        rows = saved(folder, plan, repair=True)
        if len(rows) < len(plan["records"]):
            import torch
            from src.dataloader import build_chat_prompt
            with gpu_queue(), torch.inference_mode():
                backend = carrier.night.DiffaBackend()
                for prompt in {r["prompt"] for r in source["records"]}:
                    carrier.pilot.evaluation.context_guard(backend.tokenizer, prompt, build_chat_prompt)
                def generate(r):
                    return backend.generate(r, dict(source, prompt=r["prompt"]), capture=False)
                layers = backend.model.llm_model.model.transformer.blocks
                receipt = digest(config)
                vectors = fit_vectors(folder, plan, source, layers[LAYER], generate, receipt)
                evaluate(folder, plan, rows, layers, generate, vectors, receipt)
        summary(folder, plan)


if __name__ == "__main__":
    main()
