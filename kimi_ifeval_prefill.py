"""Compare first-prediction L27 answer steering and prefill L0 audio steering on spoken IFEval."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import kimi_ifeval_audio_heldout as audio
import kimi_ifeval_collect as fit
from evaluate_kimi_audio import messages
from rescore_audio_steering import paired
from run_diffa_spoken_prompt import saved
from winning_diffa_sweeps import atomic_text, digest, freeze

OUT = Path("outputs/kimi-spoken-ifeval-first-L27-audio-L0")
ANSWER = "neutral-L27-first-fit-first-x1"
AUDIO = "neutral-L0-prefill-audio-x1"


@contextmanager
def first_sample(sampler):
    """Observe the native sampled text ID, including EOS, before decoding strips special tokens."""
    ids = []
    original = sampler.sample_text_logits

    def sample(instance, *args, **kwargs):
        token = original(instance, *args, **kwargs)
        if not ids:
            ids.append(int(token.item()))
        return token

    with patch.object(sampler, "sample_text_logits", sample):
        yield ids
    if not ids:
        raise ValueError("No native text prediction observed")


def generate(model, sampler, record, prompt, params):
    fit.kimi.seed()
    with first_sample(sampler) as token:
        _, response = model.generate(messages(record["audio_file"], prompt), **params)
    return response, token[0]


def answer_direction(model, fitting, receipt):
    import torch
    folder = OUT / "fit"
    folder.mkdir(exist_ok=True)
    records = {(r["question_id"], r["condition"]):r for r in fitting["records"]}
    layer = fit.kimi.decoder_layers(model)[27]
    total = torch.zeros(3584, dtype=torch.float64)
    for i, q in enumerate(fitting["collection_ids"], 1):
        path = folder / f"{q}.pt"
        if not path.exists():
            means = {}
            for style in fit.STYLES:
                record = records[q, style]
                if digest(record["audio_file"]) != record["audio_sha256"]:
                    raise ValueError(f"Changed fitting audio for {q}/{style}")
                fit.kimi.seed()
                with fit.kimi.capture_means([layer]) as (sums, counts):
                    model.generate(messages(record["audio_file"], fitting["prompt"]),
                                   **dict(fitting["params"], max_new_tokens=1))
                if counts != {0:1}:
                    raise ValueError(f"Expected one L27 prediction for {q}/{style}")
                means[style] = sums[0].cpu()
            fit.kimi.atomic_save(path, dict(question_id=q, config_sha256=receipt,
                                            delta=means["angry"] - means["neutral"]))
            print(f"L27 first-prediction fit {i}/{len(fitting['collection_ids'])}: {q}", flush=True)
        row = torch.load(path, map_location="cpu", weights_only=True)
        delta = row["delta"]
        if ((row["question_id"], row["config_sha256"]) != (q, receipt)
                or delta.shape != total.shape or not delta.isfinite().all()):
            raise ValueError(f"Incompatible first-prediction fit at {path}")
        total += delta
    return (total / len(fitting["collection_ids"])).float()


def run():
    import torch
    from run_kimi_multiarith import text_tokens
    with fit.job_lock(OUT):
        fitting = fit.prepare()
        base, audio_plan = audio.prepare_plan()
        vector = audio.audio_vectors(audio_plan)
        ids = fitting["test_ids"]
        if [r["question_id"] for r in audio_plan["records"]] != ids:
            raise ValueError("Audio and answer target prompts differ")
        plan = dict(audio_plan, protocol="kimi-spoken-ifeval-L27-first-fit-L0-audio-v1",
                    records=[dict(r, condition=label, steering=label)
                             for r in audio_plan["records"] for label in (ANSWER, AUDIO)],
                    collection_ids=fitting["collection_ids"], test_ids=ids,
                    fit_source_sha256=digest(fit.OUTPUT / "run_config.json"),
                    audio_vector_sha256=audio_plan["vector_sha256"],
                    interventions={ANSWER:"L27 answer position, first prediction fit and edit, x1",
                                   AUDIO:"L0 audio positions, prefill mean fit and edit, x1"})
        for k in ("layer", "strength", "group", "vector_sha256"):
            del plan[k]
        freeze(OUT / "run_config.json", plan)
        receipt = digest(OUT / "run_config.json")
        done = saved(OUT, plan, repair=True)
        if len(done) == len(plan["records"]):
            return
        with fit.gpu_queue(), torch.inference_mode():
            model = fit.kimi.load_model(Path("external/Kimi-Audio"))
            from kimia_infer.utils.sampler import KimiASampler
            answer = answer_direction(model, fitting, receipt)
            path = OUT / "first-answer-vector.pt"
            if not path.exists():
                fit.kimi.atomic_save(path, dict(config_sha256=receipt, vector=answer))
            artifact = torch.load(path, map_location="cpu", weights_only=True)
            if artifact["config_sha256"] != receipt or not torch.equal(artifact["vector"], answer):
                raise ValueError("First-prediction vector changed")
            audio_edit = audio.audio_guard(vector, 0)
            records = {(r["question_id"], r["condition"]):r for r in plan["records"]}
            with (OUT / "deliveries.jsonl").open("a") as stream:
                for q in ids:
                    pending = [s for s in (ANSWER, AUDIO) if (q,s) not in done]
                    if not pending:
                        continue
                    r = records[q, pending[0]]
                    if digest(r["audio_file"]) != r["audio_sha256"]:
                        raise ValueError(f"Changed held-out neutral audio for {q}")
                    prompt = r.get("prompt", base["prompt"])
                    _, neutral = generate(model, KimiASampler, r, prompt, dict(base["params"], max_new_tokens=1))
                    for label in pending:
                        r = records[q, label]
                        edit = (audio_edit(model, r) if label == AUDIO else
                                fit.kimi.steer_layer(fit.kimi.decoder_layers(model)[27], answer, schedule="first"))
                        with edit:
                            response, first = generate(model, KimiASampler, r, prompt, base["params"])
                        row = dict(r, response=response, response_tokens=text_tokens(model, response),
                                   neutral_first_id=neutral, steered_first_id=first, run_config_sha256=receipt)
                        stream.write(json.dumps(row) + "\n")
                        stream.flush()
                        done[q,label] = row
                        print(f"{len(done)}/{len(records)} {q} {label}, first ID {neutral} → {first}", flush=True)


def summary():
    config = OUT / "run_config.json"
    if not config.exists():
        print("Awaiting preparation. Planned 254 held-out neutral responses per condition.")
        return
    plan = json.loads(config.read_text())
    rows = saved(OUT, plan)
    print(f"L27 first-prediction fit {len(list((OUT/'fit').glob('*.pt')))}/{len(plan['collection_ids'])} pairs.")
    if not rows:
        print("0/508 steered responses.")
        return
    source = fit.spoken.OUTPUT / "run_config.json"
    if digest(source) != plan["source_sha256"]:
        raise ValueError("Natural reference configuration changed")
    natural = saved(fit.spoken.OUTPUT, json.loads(source.read_text()))
    fit.spoken.official.setup_official()
    evaluator = fit.spoken.official.official_scorer()
    report = {}
    for label in (ANSWER, AUDIO):
        ids = [q for q in plan["test_ids"] if (q,label) in rows]
        changed = sum(rows[q,label]["steered_first_id"] != rows[q,label]["neutral_first_id"] for q in ids)
        print(f"{label}: {len(ids)}/254 responses, first text ID changed on {changed}/{len(ids)}.")
        scores = {}
        for q in ids:
            scores[q] = [fit.spoken.official.score(plan["bank"][q], r["response"], evaluator)
                         for r in (natural[q,"neutral"], rows[q,label])]
        for cohort, members in (("all", ids), ("outside selection", [q for q in ids if q not in plan["selection_ids"]])):
            if not members:
                continue
            for mode in ("strict", "loose"):
                result = paired([tuple(s[mode]["prompt"] for s in scores[q]) for q in members])
                report[f"{label}/{cohort}/{mode}"] = result
                print(f"  {cohort} {mode} (N={len(members)}): {result['baseline_correct']} → "
                      f"{result['steered_correct']}, {result['wins']} rescued / {result['losses']} broken, "
                      f"{result['gain_pp']:+.2f} pp, exact p={result['mcnemar_exact_p']:.4g}")
    atomic_text(OUT / "summary.json", json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run","summary"))
    if parser.parse_args().action == "run":
        run()
    else:
        summary()
