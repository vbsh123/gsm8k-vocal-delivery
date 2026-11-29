"""Force the first differing angry text prediction during neutral Kimi generation."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import kimi_ifeval_prefill as prefill
from evaluate_kimi_audio import messages
from rescore_audio_steering import paired
from winning_diffa_sweeps import atomic_text, digest, freeze

fit = prefill.fit
OUT = Path("outputs/kimi-spoken-ifeval-first-divergence")
LABEL = "neutral-first-angry-token"


def first_difference(neutral, angry):
    for i, (a, b) in enumerate(zip(neutral, angry)):
        if a != b:
            return i
    if len(neutral) != len(angry):
        raise ValueError("Unmatched token-stream lengths without a differing token (including EOS)")
    return None


def native_trace(model, sampler, record, plan, edit=None):
    original = sampler.sample_text_logits
    ids = []

    def sample(instance, *args, **kwargs):
        value = original(instance, *args, **kwargs)
        token = int(value.item())
        if edit:
            forced = edit(len(ids), token)
            if forced is not None:
                value = value.new_full(value.shape, forced)
        ids.append(int(value.item()))
        return value

    fit.kimi.seed()
    with patch.object(sampler, "sample_text_logits", sample):
        _, text = model.generate(messages(record["audio_file"], record.get("prompt", plan["prompt"])), **plan["params"])
    if not ids:
        raise ValueError("Native text sampler produced no prediction")
    return text, ids


def margins(model, hidden, vectors, before, donor):
    """Raw angry-minus-neutral text-logit margin at one fixed neutral prefix."""
    def margin(h):
        logits = model.alm.lm_head(model.alm.model.norm(h)).reshape(-1).float()
        return (logits[donor] - logits[before]).item()

    base = margin(hidden)
    return dict(neutral=base, **{k:margin(hidden + v.to(hidden)) for k,v in vectors.items()})


def trial(model, sampler, records, base, vectors):
    texts, ids = {}, {}
    for style in fit.STYLES:
        texts[style], ids[style] = native_trace(model, sampler, records[style], base)
    neutral, angry = ids["neutral"], ids["angry"]
    step = first_difference(neutral, angry)
    result = dict(neutral_response=texts["neutral"], angry_response=texts["angry"],
                  prediction=None if step is None else step+1, response=texts["neutral"], margins=None)
    if step is None:
        if texts["neutral"] != texts["angry"]:
            raise ValueError("Identical native text predictions decoded differently")
        return result
    hidden = None
    index = 0
    def capture(module, inputs, outputs):
        nonlocal hidden, index
        if index == step:
            hidden = outputs[0][:, -1, :].detach().clone()
        index += 1

    def edit(i, token):
        if i <= step and token != neutral[i]:
            raise ValueError(f"Neutral replay diverged before the intervention on prediction {i+1}")
        if i == step:
            result["margins"] = margins(model, hidden, vectors, neutral[i], angry[i])
            return angry[i]

    layer = fit.kimi.decoder_layers(model)[27]
    with ExitStack() as stack:
        stack.callback(layer.register_forward_hook(capture).remove)
        text, edited = native_trace(model, sampler, records["neutral"], base, edit)
    if edited[:step+1] != angry[:step+1] or result["margins"] is None:
        raise ValueError("Forced token did not reach the shared prefix boundary")
    result.update(response=text, neutral_id=neutral[step], angry_id=angry[step])
    return result


def prepare():
    import torch
    source = fit.spoken.OUTPUT/"run_config.json"
    base = json.loads(source.read_text())
    split = json.loads(fit.spoken.SPLIT.read_text())
    prior = prefill.OUT/"run_config.json"
    config = json.loads(prior.read_text())
    ids = split["test_ids"]
    if (len(ids) != 254 or config["test_ids"] != ids or config["collection_ids"] != split["collection_ids"]
            or config["protocol"] != "kimi-spoken-ifeval-L27-first-fit-L0-audio-v1"
            or config["source_sha256"] != digest(source) or config["split_sha256"] != digest(fit.spoken.SPLIT)):
        raise ValueError("First-prediction fit and original held-out prompts differ")
    path = prefill.OUT/"first-answer-vector.pt"
    artifact = torch.load(path, weights_only=True, map_location="cpu")
    first = artifact["vector"]
    if artifact["config_sha256"] != digest(prior) or first.shape != (3584,) or not first.isfinite().all():
        raise ValueError("Invalid first-prediction L27 vector")
    whole, checksum = fit.source_vector(base)
    records = {(r["question_id"],r["condition"]):r for r in base["records"]}
    plan = dict(protocol="kimi-first-divergence-oracle-v1", source_sha256=digest(source),
                split_sha256=digest(fit.spoken.SPLIT), test_ids=ids, first_vector_sha256=digest(path),
                whole_vector_sha256=checksum, params=base["params"], prompt=base["prompt"],
                records=[dict(records[q,"neutral"], condition=LABEL,
                              angry_audio_sha256=records[q,"angry"]["audio_sha256"]) for q in ids])
    freeze(OUT/"run_config.json", plan)
    return plan, records, {"first_fit":first, "whole_answer_fit":whole[27]}


def run():
    import torch
    with fit.job_lock(OUT):
        plan, records, vectors = prepare()
        done = prefill.saved(OUT, plan, repair=True)
        remaining = [r for r in plan["records"] if (r["question_id"], LABEL) not in done]
        if not remaining:
            return
        receipt = digest(OUT/"run_config.json")
        with fit.gpu_queue(), torch.inference_mode():
            model = fit.kimi.load_model(Path("external/Kimi-Audio"))
            from kimia_infer.utils.sampler import KimiASampler
            with (OUT/"deliveries.jsonl").open("a") as stream:
                for i,r in enumerate(remaining,len(done)+1):
                    q = r["question_id"]
                    pair = {s:records[q,s] for s in fit.STYLES}
                    for record in pair.values():
                        if digest(record["audio_file"]) != record["audio_sha256"]:
                            raise ValueError(f"Changed input audio for {q}")
                    result = trial(model, KimiASampler, pair, plan, vectors)
                    stream.write(json.dumps(dict(r, **result, run_config_sha256=receipt))+"\n")
                    stream.flush()
                    print(f"{i}/{len(plan['records'])} {q}, first differing prediction: {result['prediction']}", flush=True)


def summary():
    config = OUT/"run_config.json"
    if not config.exists():
        print("Awaiting 254 held-out Kimi spoken IFEval diagnostics.")
        return
    plan = json.loads(config.read_text())
    rows = list(prefill.saved(OUT, plan).values())
    print(f"{len(rows)}/{len(plan['test_ids'])} held-out prompts complete.")
    if not rows:
        return
    source = fit.spoken.OUTPUT/"run_config.json"
    if digest(source) != plan["source_sha256"]:
        raise ValueError("Natural reference configuration changed")
    base = json.loads(source.read_text())
    archived = prefill.saved(fit.spoken.OUTPUT, base)
    fit.spoken.official.setup_official()
    evaluator = fit.spoken.official.official_scorer()
    scores = []
    matches = {s:0 for s in fit.STYLES}
    for r in rows:
        q = r["question_id"]
        scores.append([fit.spoken.official.score(base["bank"][q], r[k], evaluator)
                       for k in ("neutral_response","angry_response","response")])
        for style in fit.STYLES:
            matches[style] += r[f"{style}_response"] == archived[q,style]["response"]
    print("Natural replay exact text matches:", matches)
    print(f"Native text streams diverged on {sum(r['prediction'] is not None for r in rows)}/{len(rows)} prompts.")
    report = dict(n=len(rows), replay_matches=matches)
    for mode in ("strict","loose"):
        bits = [(n[mode]["prompt"], a[mode]["prompt"], f[mode]["prompt"]) for n,a,f in scores]
        stats = paired([(n,f) for n,a,f in bits])
        wins = sum(a and not n for n,a,f in bits)
        recovered = sum(a and not n and f for n,a,f in bits)
        report[mode] = dict(stats, angry_only=wins, recovered_angry_only=recovered)
        print(f"{mode}: {stats['baseline_correct']} → {stats['steered_correct']}, {stats['gain_pp']:+.2f} pp, "
              f"exact p={stats['mcnemar_exact_p']:.4g}; {recovered}/{wins} angry-only passes recovered, "
              f"{stats['losses']}/{stats['baseline_correct']} neutral passes broken.")
    margin_results = {}
    for cohort in ("all divergent", "strict angry-only"):
        values = [r["margins"] for r,(n,a,_) in zip(rows,scores) if r["margins"] is not None
                  and (cohort == "all divergent" or (a["strict"]["prompt"] and not n["strict"]["prompt"]))]
        for key in ("first_fit","whole_answer_fit"):
            if values:
                changes = [v[key]-v["neutral"] for v in values]
                better = sum(c>0 for c in changes)
                margin_results[f"{cohort}/{key}"] = dict(n=len(values), higher=better, mean_change=mean(changes))
                print(f"{cohort}, L27 {key}: donor token margin rose on {better}/{len(values)}, "
                      f"mean change {mean(changes):+.3f} logits.")
    atomic_text(OUT/"summary.json", json.dumps(dict(report, margins=margin_results),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run","summary"))
    if parser.parse_args().action == "run":
        run()
    else:
        summary()
