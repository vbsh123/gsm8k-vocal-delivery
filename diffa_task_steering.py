"""Within-task and transferred steering on flipped DIFFA MathIF and IFBench."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean

import diffa_flipped_steering as steer
import ifbench_placement as ifbench
import mathif_runs as mathif

BASE = {"mathif": mathif.FOLDERS["diffa"], "ifbench": ifbench.FOLDERS["diffa"]}
LABEL = "neutral-L31-answer-angry-x1"


# Normal-rate Jenny carriers from the original five-style PBIF carrier manifest.
ADDED_HASHES = {
    "happy": "3a533c4b983b4f5436064090ae79ddeabe9de9694f2917c6dccc42bf2cf6a821",
    "sad": "e3edda6426e3c003602be1c2411fdcd37920380cdceea5b58d94e9ff4d8af7c2",
    "terrified": "2e2ff5313864e7a70c0c8689a94645f9c491cf5a57ec33631ec46c484161a74f",
}


def added_carriers(folder):
    from zipfile import ZipFile
    from collie_placement import copy_member
    from kimi_pbif import BUNDLE

    clips = {}
    for style, checksum in ADDED_HASHES.items():
        name = f"{style}.wav"
        cached = folder/"audio"/name
        existing = (cached, Path("outputs/diffa-pbif-flipped-emotion-x1/audio")/name,
                    steer.pbif.EXTENDED/"audio"/"rate+0"/f"q00000-azure-{style}.wav")
        path = next((p for p in existing if p.is_file() and steer.digest(p) == checksum), None)
        if path is None:
            archive = next((d/BUNDLE for d in (steer.INPUTS, Path("/workspace"), Path("outputs"), Path("."))
                            if (d/BUNDLE).is_file()), None)
            if archive is None:
                raise FileNotFoundError(f"Missing verified {name}; place {BUNDLE} in /workspace")
            with ZipFile(archive) as z:
                copy_member(z, name, cached, checksum)
            path = cached
        clips[style] = dict(audio_file=str(path.resolve()), audio_sha256=checksum)
    return clips


def split(task, bank):
    rng = random.Random(42)
    if task == "ifbench":
        ids = sorted(bank)
        rng.shuffle(ids)
        return ids[:len(ids)//2], ids[len(ids)//2:]

    # Keep repeated question text together even if its formatting requirements change.
    groups = defaultdict(lambda: defaultdict(list))
    for q, item in bank.items():
        question = " ".join(item["question"].split())
        groups[item["source"]][question].append(q)
    fit, test = [], []
    for source in sorted(groups):
        keys = sorted(groups[source])
        rng.shuffle(keys)
        keys.sort(key=lambda k: -len(groups[source][k]))
        halves = ([], [])
        for key in keys:
            min(halves, key=len).extend(sorted(groups[source][key]))
        fit.extend(halves[0])
        test.extend(halves[1])
    rng.shuffle(fit)
    rng.shuffle(test)
    if {" ".join(bank[q]["question"].split()) for q in fit} & {" ".join(bank[q]["question"].split()) for q in test}:
        raise ValueError("MathIF question overlaps fit and test across sources")
    return fit, test


def prepare(task, folder, *, transfer=False, added=False):
    base = BASE[task]
    config = base / "run_config.json"
    source = json.loads(config.read_text())
    pilot = ifbench.pilot
    controls = pilot.saved(base, source)
    if task == "mathif":
        bank = mathif.release()
        primary, expected = "correct", 420
        if source["scorer_revision"] != mathif.CODE_REV or source["data_revision"] != mathif.DATA_REV:
            raise ValueError("MathIF release changed")
    else:
        bench = ifbench.benchmark
        bank = {f'ifbench_{r["key"]}':r for r in bench.setup_official()}
        primary, expected = "loose_prompt", 300
        if (source["data_revision"] != bench.REVISION or source["data_sha256"] != bench.DATA_SHA256
                or source["verifier_hashes"] != {p:steer.digest(bench.UPSTREAM/p) for p in bench.FILES}):
            raise ValueError("IFBench release changed")
    keys = {(q,s) for q in bank for s in ("neutral", "angry")}
    revisions = json.loads((base/"model-revisions.json").read_text())
    recipe = dict(pilot.evaluation.night.vanilla.RECIPE, max_new_tokens=1024)
    if (source["model"] != "diffa" or source["task"] != task or source["bank"] != bank
            or len(bank) != expected or keys != controls.keys() or len(source["records"]) != len(keys)
            or source["seed"] != 42 or source["max_new_tokens"] != 1024 or source["recipe"] != recipe
            or revisions != steer.model_revisions()):
        raise ValueError(f"Expected the complete original flipped DIFFA {task} run")
    from pbif_placement_vectors import CARRIER_HASHES
    for r in source["records"]:
        item = bank[r["question_id"]]
        prompt = mathif.prompt(item) if task == "mathif" else item["prompt"]
        if (r["style"] != r["condition"] or r["prompt"] != prompt
                or r["audio_sha256"] != CARRIER_HASHES[r["style"]]):
            raise ValueError(f"Unexpected original input for {r['question_id']}")
    for path, checksum in {(r["audio_file"], r["audio_sha256"]) for r in source["records"]}:
        if steer.digest(path) != checksum:
            raise ValueError(f"Changed carrier WAV: {path}")
    fit, test = split(task, bank)
    if len(fit) != expected//2 or len(test) != expected//2 or set(fit) & set(test) or set(fit+test) != set(bank):
        raise ValueError("Unexpected fit/test split")
    inputs = {(r["question_id"],r["style"]):r for r in source["records"]}
    plan = dict(protocol="diffa-within-task-flipped-angry-x1-v1", task=task, layer=steer.LAYER,
                group="answer", strength=1., primary_metric=primary, model_revisions=revisions,
                source_sha256=steer.digest(config), controls_sha256=steer.digest(base/"deliveries.jsonl"),
                recipe=recipe, max_new_tokens=1024, collection_ids=fit, test_ids=test,
                styles=["angry"], orders=[""], records=[
                    dict(inputs[q,"neutral"], condition=LABEL, vector_style="angry") for q in test])
    if added:
        clips = added_carriers(folder)
        records = []
        for q in fit:
            neutral = inputs[q, "neutral"]
            records.append(neutral)
            for style, clip in clips.items():
                records.append(dict(neutral, style=style, condition=style, **clip))
        source = dict(source, records=records)
        steer.freeze(folder/"fitting-inputs.json", records)
        plan.update(protocol="diffa-flipped-added-directions-x1-v1", styles=list(clips),
                    fitting_inputs_sha256=steer.digest(folder/"fitting-inputs.json"),
                    records=[dict(inputs[q,"neutral"], condition=f"neutral-L31-answer-{style}-x1",
                                  vector_style=style) for q in test for style in clips])
    if transfer:
        import diffa_ifbench_transfer as pbif
        _, receipt, _ = pbif.pbif_vector(recipe, plan["max_new_tokens"], bank)
        within = BASE["mathif"].with_name("diffa-mathif-flipped-angry-x1")
        if json.loads((within/"run_config.json").read_text()) != plan:
            raise ValueError("Within-MathIF run differs in inputs, controls or held-out split")
        reference = steer.saved(within, plan)
        within_hash = steer.digest(within/"style-vectors.pt")
        if (set(reference) != {(q, LABEL) for q in test}
                or any(r["vectors_sha256"] != within_hash or r["steered_forwards"] <= 0 for r in reference.values())):
            raise ValueError("Expected all 210 within-MathIF steered comparison responses")
        plan.update(protocol="diffa-flipped-pbif-to-mathif-v1", collection_ids=[],
                    vector_file=str(pbif.VECTOR), vector_sha256=steer.digest(pbif.VECTOR),
                    vector_source_sha256=receipt, within_folder=str(within),
                    within_sha256=steer.digest(within/"deliveries.jsonl"),
                    within_config_sha256=steer.digest(within/"run_config.json"))
    steer.freeze(folder/"run_config.json", plan)
    if added:
        print(f"{task}: {len(fit)} fit prompts per direction; {len(plan['records'])} steered neutral responses.")
    elif transfer:
        print(f"Frozen PBIF vector verified; {len(test)} held-out MathIF inputs.", flush=True)
    else:
        print(f"{task}: {len(fit)} fit pairs, {len(test)} held-out neutral inputs; primary metric {primary}.", flush=True)
    return plan, source


def score(task, items, responses):
    if task == "mathif":
        return mathif.official_scores(items, responses)
    bench = ifbench.benchmark
    evaluator = bench.official_scorer()
    values = [bench.score(item, text, evaluator) for item,text in zip(items, responses, strict=True)]
    return {mode+"_prompt":[r[mode]["prompt"] for r in values] for mode in ("loose","strict")}


def summary(task, folder, plan):
    import torch
    base = BASE[task]
    fit = folder/"fit.pt"
    n = len(torch.load(fit, map_location="cpu", weights_only=True)["ids"]) if fit.exists() else 0
    steered = steer.saved(folder, plan)
    added = plan.get("protocol") == "diffa-flipped-added-directions-x1-v1"
    labels = {r["condition"]:r["vector_style"] for r in plan["records"]}
    ids = [q for q in plan["test_ids"] if all((q,label) in steered for label in labels)]
    if added:
        print(f"{task}: fit {n}/{len(plan['collection_ids'])}; {len(steered)}/{len(plan['records'])} steered "
              f"neutral responses, {len(ids)}/{len(plan['test_ids'])} held-out prompts matched across directions.")
    elif "mathif_strengths" in plan:
        print(f"MathIF vector → {task}: {len(steered)}/{len(plan['records'])} new responses, "
              f"{len(ids)}/{len(plan['test_ids'])} prompts matched across strengths.")
    elif "vector_file" in plan:
        print(f"PBIF → MathIF: {len(ids)}/{len(plan['test_ids'])} steered responses.", flush=True)
    else:
        print(f"{task} angry ×1: fit {n}/{len(plan['collection_ids'])}; steered {len(ids)}/{len(plan['test_ids'])}.", flush=True)
    if not ids:
        return
    if (steer.digest(base/"run_config.json") != plan["source_sha256"]
            or steer.digest(base/"deliveries.jsonl") != plan["controls_sha256"]):
        raise ValueError("Original controls changed")
    vector_hash = plan.get("vector_sha256") or steer.digest(folder/"style-vectors.pt")
    if any(r["vectors_sha256"] != vector_hash or r["steered_forwards"] <= 0 for r in steered.values()):
        raise ValueError("Steered response does not match the fitted vector")
    source = json.loads((base/"run_config.json").read_text())
    controls = steer.saved(base, source)
    items = [source["bank"][q] for q in ids]
    arms = {"neutral":controls}
    arms.update({label:steered for label in labels})
    if not added:
        arms["angry"] = controls
    scored = {style:score(task, items, [rows[q,style]["response"] for q in ids]) for style,rows in arms.items()}
    pairs = [("neutral", label) for label in arms if label != "neutral"]
    names = {"neutral":"unsteered neutral", "angry":"natural angry"}
    names.update({label:f"{style} ×1 steered neutral" if added else "steered neutral" for label,style in labels.items()})
    if "within_folder" in plan:
        within = Path(plan["within_folder"])
        if (steer.digest(within/"deliveries.jsonl") != plan["within_sha256"]
                or steer.digest(within/"run_config.json") != plan["within_config_sha256"]):
            raise ValueError("Within-MathIF reference changed")
        rows = steer.saved(within, json.loads((within/"run_config.json").read_text()))
        scored["within"] = score(task, items, [rows[q,LABEL]["response"] for q in ids])
        if "mathif_strengths" in plan:
            names["within"] = f"{task} ×1 within-task neutral"
            names.update({label: f"MathIF angry ×{plan['mathif_strengths'][arm]:g} on neutral"
                          for label, arm in labels.items()})
            pairs.append(("neutral", "within"))
            pairs.extend(("within", label) for label in labels)
        else:
            names.update(within="MathIF-steered neutral")
            names[LABEL] = "PBIF-steered neutral"
            pairs.append(("within", LABEL))
    comparisons = {}
    for metric in sorted(scored["neutral"], key=lambda k:k != plan["primary_metric"]):
        for ref, label in pairs:
            before = scored[ref][metric]
            after = scored[label][metric]
            diffs = [y-x for x,y in zip(before,after)]
            if metric == "soft":
                stats = steer.pbif.paired_mean(diffs)
                if all(v == 0 for v in diffs):
                    stats.update(ci95_pp=[0,0], p=1.)
                ci, p = stats["ci95_pp"], stats["p"]
            else:
                stats = steer.carrier.paired(list(zip(before,after)))
                ci, p = stats["ci95_gain_pp"], stats["mcnemar_exact_p"]
            key = label if ref == "neutral" else f"{label}_vs_{ref}"
            comparisons[f"{metric}/{key}"] = stats
            flips = "" if metric == "soft" else f", {stats['wins']} rescued / {stats['losses']} broken"
            print(f"{metric}, {names[label]} vs {names[ref]}: {mean(before):.1%} → {mean(after):.1%}, "
                  f"{100*mean(diffs):+.2f} pp, 95% CI {ci}, p={p}{flips}")
    steer.atomic_text(folder/"summary.json", json.dumps(dict(ids=ids, scores=scored, comparisons=comparisons),indent=2)+"\n")


def fit_natural_plan(folder, plan, source):
    ids = plan["collection_ids"]
    records = [r for r in source["records"] if r["style"] in plan["styles"]]
    expected = {(q,s) for q in ids for s in plan["styles"]}
    if ({(r["question_id"],r["condition"]) for r in records} != expected or len(records) != len(expected)
            or set(ids) & set(plan["test_ids"])):
        raise ValueError("Natural fitting inputs differ from the steering split")
    natural = dict(source, protocol="diffa-flipped-natural-fitting-half-v1", records=records,
                   bank={q:source["bank"][q] for q in ids},
                   steering_plan_sha256=steer.digest(folder/"run_config.json"))
    steer.freeze(folder/"fit-natural/run_config.json", natural)
    return natural


def save_fit_answer(record, result, folder, saved, receipt, recipe, origin):
    key = record["question_id"], record["condition"]
    if key in saved:
        if result["response"] != saved[key]["response"]:
            raise ValueError(f"Repeated fitting response differs for {key}")
        return
    row = dict(record, **result, model="diffa", run_config_sha256=receipt,
               generation_source=origin, **recipe)
    with (folder/"deliveries.jsonl").open("a") as stream:
        stream.write(json.dumps(row)+"\n")
    saved[key] = row


def fit_natural_summary(task, folder, plan):
    from scipy.stats import friedmanchisquare
    from diffa_flipped_natural import score as official_score
    output = folder/"fit-natural"
    config = output/"run_config.json"
    if not config.exists():
        print(f"{task} natural fitting half: no saved responses yet.")
        return
    natural = json.loads(config.read_text())
    if natural["steering_plan_sha256"] != steer.digest(folder/"run_config.json"):
        raise ValueError("Natural responses belong to another fit")
    added_rows = steer.saved(output, natural)
    print(f"{task} natural fitting half: {len(added_rows)}/{len(natural['records'])} added responses.")
    styles = ["angry", *plan["styles"]]
    ids = [q for q in plan["collection_ids"] if all((q,s) in added_rows for s in plan["styles"])]
    if not ids:
        return
    base = BASE[task]
    if (steer.digest(base/"run_config.json") != plan["source_sha256"]
            or steer.digest(base/"deliveries.jsonl") != plan["controls_sha256"]):
        raise ValueError("Original neutral/angry controls changed")
    controls = steer.saved(base, json.loads((base/"run_config.json").read_text()))
    records = [((added_rows if s in plan["styles"] else controls)[q,s])
               for q in ids for s in ["neutral", *styles]]
    scores = official_score(task, natural["bank"], records)
    scored = {(r["question_id"], r["style"]):v for r,v in zip(records, scores, strict=True)}
    print(f"{len(ids)} fitting prompts matched across all five natural deliveries.")
    for metric in (("correct", "hard", "soft") if task == "mathif" else ("strict", "loose")):
        values = {s:[scored[q,s][metric] if task == "mathif" else scored[q,s][metric]["prompt"]
                     for q in ids] for s in ["neutral", *styles]}
        baseline = mean(values["neutral"])
        for s in styles:
            print(f"  {metric} · {s} vs neutral: {100*mean(values[s]):.1f}% "
                  f"({100*(mean(values[s])-baseline):+.2f} pp)")
        if metric == "soft":
            if all(len(set(row)) == 1 for row in zip(*(values[s] for s in styles))):
                print("  Across four natural emotions: all soft scores tied on every prompt.")
                continue
            statistic, p = friedmanchisquare(*(values[s] for s in styles))
            test = "Friedman"
        else:
            bits = {(q,s):{"metrics":{metric:v}} for s in styles for q,v in zip(ids,values[s])}
            result = steer.carrier.emotion_test(bits, ids, styles, metric)
            statistic, p, test = result["q"], result["p_asymptotic"], "Cochran Q"
        print(f"  Across four natural emotions: {test}={statistic:.3f}, df=3, asymptotic p={p:.5g}")
    if len(ids) == len(plan["collection_ids"]):
        steer.atomic_text(output/"official-scored.jsonl", "".join(
            json.dumps(dict(r, official_scores=v))+"\n" for r,v in zip(records,scores,strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*BASE, "pbif-mathif", "mathif-emotions", "ifbench-emotions"))
    parser.add_argument("action",choices=("run","prepare","summary","fit-summary"))
    args = parser.parse_args()
    added = args.task.endswith("-emotions")
    name = args.task.removesuffix("-emotions")
    suffix = "added-emotions-x1" if added else "angry-x1"
    folder = Path("outputs")/f"diffa-{name}-flipped-{suffix}"
    transfer = args.task == "pbif-mathif"
    task = "mathif" if transfer else name
    config = folder/"run_config.json"
    if args.action in ("summary", "fit-summary"):
        if config.exists():
            plan = json.loads(config.read_text())
            if args.action == "summary":
                summary(task, folder, plan)
            if added:
                fit_natural_summary(task, folder, plan)
        else:
            print(f"{args.task}: awaiting preparation.")
        return
    with steer.job_lock(folder):
        plan, source = prepare(task, folder, transfer=transfer, added=added)
        if args.action == "prepare":
            return
        rows = steer.saved(folder, plan, repair=True)
        natural_folder = folder/"fit-natural"
        if added:
            natural = fit_natural_plan(folder, plan, source)
            natural_rows = steer.saved(natural_folder, natural, repair=True)
            natural_receipt = steer.digest(natural_folder/"run_config.json")
        steering_pending = len(rows) < len(plan["records"])
        if steering_pending or (added and len(natural_rows) < len(natural["records"])):
            import torch
            from src.dataloader import build_chat_prompt
            with steer.gpu_queue(), torch.inference_mode():
                backend = steer.carrier.night.DiffaBackend()
                for prompt in {r["prompt"] for r in source["records"] + plan["records"]}:
                    ifbench.pilot.evaluation.context_guard(backend.tokenizer, prompt, build_chat_prompt)
                def generate(record):
                    return backend.generate(record, dict(source, prompt=record["prompt"]), capture=False)
                layers = backend.model.llm_model.model.transformer.blocks
                receipt = steer.digest(config)
                def generate_fit(record):
                    result = generate(record)
                    if added and record["style"] in plan["styles"]:
                        save_fit_answer(record, result, natural_folder, natural_rows, natural_receipt,
                                        plan["recipe"], "fitting-forward")
                    return result
                if transfer:
                    import diffa_ifbench_transfer as pbif
                    vector, source_receipt, _ = pbif.pbif_vector(plan["recipe"], plan["max_new_tokens"], source["bank"])
                    if source_receipt != plan["vector_source_sha256"] or steer.digest(pbif.VECTOR) != plan["vector_sha256"]:
                        raise ValueError("PBIF source changed while queued")
                    vectors = {"angry":vector}
                elif steering_pending:
                    vectors = steer.fit_vectors(folder, plan, source, layers[steer.LAYER], generate_fit, receipt)
                if added:
                    for r in natural["records"]:
                        if (r["question_id"], r["condition"]) in natural_rows:
                            continue
                        save_fit_answer(r, generate(r), natural_folder, natural_rows, natural_receipt,
                                        plan["recipe"], "natural-replay")
                        print(f"{task} natural fitting half {len(natural_rows)}/{len(natural['records'])}", flush=True)
                if steering_pending:
                    steer.evaluate(folder, plan, rows, layers, generate, vectors, receipt,
                                   vector_file=plan.get("vector_file"))
        summary(task, folder, plan)
        if added:
            fit_natural_summary(task, folder, plan)


if __name__ == "__main__":
    main()
