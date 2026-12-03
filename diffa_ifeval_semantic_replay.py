"""Probe semantic values and sequence length at the saved spoken DIFFA decisions."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch
import torch.nn.functional as F

import diffa_ifeval_first_decision as first
from v2.recordings import clip_path
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

swap = first.swap
OUT = ROOT / "outputs/diffa-ifeval-semantic-first-decision"
ARMS = ("neutral", "angry_values_neutral_length", "neutral_values_angry_length", "angry_values_angry_length")


def resize(values, length):
    if values.ndim != 3 or values.shape[0] != 1 or min(length, values.shape[1]) < 1:
        raise ValueError("Expected a nonempty semantic sequence for one recording.")
    if values.shape[1] == length:
        return values
    return F.interpolate(values.transpose(1, 2).float(), size=length, mode="linear",
                         align_corners=False).transpose(1, 2).to(values.dtype)


def conditions(neutral, angry, acoustic_count):
    if neutral.shape[-1] != angry.shape[-1] or not 0 < acoustic_count < min(neutral.size(1), angry.size(1)):
        raise ValueError("Unexpected acoustic/semantic boundary.")
    acoustic = neutral[:, :acoustic_count]
    n, a = neutral[:, acoustic_count:], angry[:, acoustic_count:]
    return dict(zip(ARMS, (neutral, torch.cat((acoustic, resize(a, n.size(1))), 1),
                           torch.cat((acoustic, resize(n, a.size(1))), 1),
                           torch.cat((acoustic, a), 1)), strict=True))


class CapturedInputs(Exception):
    pass


def inputs(backend, path, prompt):
    # Capture exactly what the native decoder consumes, including any native padding.
    import src.modeling_DIFFA as modeling
    result = {}

    def stop(model, ids, **kwargs):
        if model is not backend.model or kwargs["gen_length"] != backend.budget:
            raise ValueError("Unexpected decoder inputs.")
        result.update(ids=ids, **kwargs)
        raise CapturedInputs

    with patch.object(modeling, "fast_dllm_generate", stop):
        try:
            backend.generate(path, prompt)
        except CapturedInputs:
            return result
    raise ValueError("Expected a native fast-dLLM decoder call.")


class DecoderInput:
    """Use the existing first-decision replay with frozen text and connector inputs."""
    def __init__(self, backend, decoder, args):
        self.model = backend.model
        self.budget = backend.budget
        self.decoder = decoder
        self.ids = args["ids"]
        self.kwargs = {k: v for k, v in args.items() if k not in ("ids", "speech_embeds")}

    def generate(self, speech, prompt):
        self.decoder.generate(self.model, self.ids, speech_embeds=speech, **self.kwargs)


def neutral_history(runner, speech, step):
    history = []
    original = runner.decoder.get_transfer_index_dynamic

    def observe(logits, temperature, remasking, mask_index, x, *args, **kwargs):
        ids, chosen = original(logits, temperature, remasking, mask_index, x, *args, **kwargs)
        history.append(first.snapshot(ids, chosen, mask_index, x, runner.budget))
        if len(history) == step + 1:
            raise first.DecisionMeasured
        return ids, chosen

    with patch.object(runner.decoder, "get_transfer_index_dynamic", observe):
        try:
            runner.generate(speech, "")
        except first.DecisionMeasured:
            return history
    raise ValueError("Neutral replay ended before the saved decision.")


def verify(measured, saved, key):
    for site in saved["sites"]:
        actual, expected = measured[site["position"]], site["arms"][key]
        if (actual["token"] != expected["token"] or actual["committed"] != expected["committed"]
                or abs(actual["angry_minus_neutral_logits"] - expected["angry_minus_neutral_logits"]) > 1e-5):
            raise ValueError(f"Could not reproduce saved {key} at position {site['position']}.")


def probe(backend, decoder, paths, prompt, saved):
    n, a = [inputs(backend, paths[arm], prompt) for arm in ("neutral", "angry")]
    if not torch.equal(n["ids"], a["ids"]) or not torch.equal(n["audio_info_lengths"], a["audio_info_lengths"]):
        raise ValueError("Expected identical written prompt and audio insertion position.")
    count = backend.model.config.prompt_size
    speech = conditions(n["speech_embeds"], a["speech_embeds"], count)
    runner = DecoderInput(backend, decoder, n)
    step = saved["forward"] - 1
    history = neutral_history(runner, speech["neutral"], step)
    sites = {s["position"]: (s["neutral_token"], s["angry_token"]) for s in saved["sites"]}
    measured = {arm: first.replay(runner, decoder, value, "", history, step, sites) for arm, value in speech.items()}
    verify(measured["neutral"], saved, "neutral")
    verify(measured["angry_values_angry_length"], saved, "neutral_acoustic_on_angry")
    return dict(neutral_length=n["speech_embeds"].size(1)-count, angry_length=a["speech_embeds"].size(1)-count,
                forward=step+1, sites=[dict(s, arms={**{k:s["arms"][k] for k in ("neutral","angry")},
                    **{arm: measured[arm][s["position"]] for arm in ARMS[1:]}}) for s in saved["sites"]])


def run():
    plan = json.loads((swap.PILOT / "plan.json").read_text())
    config = json.loads((first.OUT / "config.json").read_text())
    if config["swap_config"]["plan_sha256"] != digest(swap.PILOT / "plan.json"):
        raise ValueError("Pilot and first-decision plan differ.")
    freeze(OUT / "config.json", dict(protocol="diffa-semantic-first-decision-v1", source=config,
            interpolation="linear over normalized semantic-token position, align_corners=False", acoustic="neutral"))
    pending = []
    for r in plan["records"]:
        q = r["question_id"]
        source = first.OUT / "answers" / f"{q}.json"
        saved = json.loads(source.read_text())
        target = OUT / "answers" / f"{q}.json"
        identity = dict(question_id=q, decision_sha256=digest(source), strict=saved["strict"], status=saved["status"])
        if target.exists():
            if json.loads(target.read_text())["decision_sha256"] != identity["decision_sha256"]:
                raise ValueError(f"Changed source decision for {q}.")
            continue
        if saved["status"] == "same_final_text":
            write_json(target, identity)
            continue
        parent = swap.OUT / "answers" / f"{q}.json"
        receipt = json.loads(parent.read_text())["identity"]
        paths = dict(neutral=clip_path(swap.PILOT, r["clip"]), angry=swap.OUT / "angry" / f"{q}.wav")
        if (saved["status"] != "measured" or saved["question_id"] != q or digest(parent) != saved["source_sha256"]
                or any(digest(path) != receipt[k+"_sha256"] for k, path in paths.items())):
            raise ValueError(f"Source swap or WAV differs for {q}.")
        pending.append((paths, r["prompt"], saved, identity, target))
    print(f"{len(pending)} recorded decisions pending.", flush=True)
    if pending:
        with gpu(), torch.inference_mode():
            backend = swap.Diffa(plan["budget"])
            if backend.settings != config["swap_config"]["model"] or backend.model.stage != 2:
                raise ValueError("Model differs from first-decision run.")
            import src.fast_dllm.diffa_generate as decoder
            for i,(paths,prompt,saved,identity,target) in enumerate(pending, 1):
                result = probe(backend, decoder, paths, prompt, saved)
                write_json(target, dict(identity, **result))
                print(f"{i}/{len(pending)} {identity['question_id']} semantic positions "
                      f"{result['neutral_length']} neutral, {result['angry_length']} angry", flush=True)


def summary():
    rows = [json.loads(p.read_text()) for p in sorted((OUT/"answers").glob("*.json"))]
    measured = [r for r in rows if r["status"] == "measured"]
    print(f"{len(rows)}/64 accounted for, {len(measured)} measured.")
    if not measured:
        return
    unequal = [r for r in measured if r["neutral_length"] != r["angry_length"]]
    print(f"Different native semantic sequence lengths on {len(unequal)}/{len(measured)}.")
    for label, group in (("all", measured), ("different lengths", unequal)):
        if not group or (label != "all" and len(group) == len(measured)):
            continue
        for arm in ARMS:
            agreement, shifts = [], []
            for r in group:
                def decision(s, k):
                    v = s["arms"][k]
                    return v["token"] if v["committed"] else None
                agreement.append(mean(decision(s, arm) == decision(s, "angry") for s in r["sites"]))
                margins = [s["arms"][arm]["angry_minus_neutral_logits"]-s["arms"]["neutral"]["angry_minus_neutral_logits"]
                           for s in r["sites"] if s["angry_token"] != s["neutral_token"]]
                if margins:
                    shifts.append(mean(margins))
            shift = f"{mean(shifts):+.3f} logits on {len(shifts)}" if shifts else "no competing-token sites"
            print(f"{label} · {arm}: angry decision agreement {mean(agreement):.1%} (N={len(group)}); margin shift {shift}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary"))
    if parser.parse_args().action == "run":
        if Path("/workspace/.hf_home/hub").is_dir():
            os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
        with lock(OUT/".lock"):
            run()
    summary()
