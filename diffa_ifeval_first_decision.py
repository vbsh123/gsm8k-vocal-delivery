"""Locate the first native diffusion commitment difference and replay its shared history."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

import diffa_ifeval_connector_swap as swap
from v2.recordings import clip_path
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/diffa-ifeval-first-decision"
ARMS = ("neutral", "angry", "angry_acoustic_only", "neutral_acoustic_on_angry")


class DecisionMeasured(Exception):
    """End a diagnostic replay before generating the rest of the answer."""


def snapshot(ids, chosen, eligible, buffer, budget):
    if ids.shape != chosen.shape or ids.shape != buffer.shape or ids.shape[0] != 1:
        raise ValueError("Unexpected decoder batch or sequence.")
    if chosen[:, :-budget].any() or (chosen & ~eligible).any():
        raise ValueError("Decoder committed outside eligible answer positions.")
    allowed = eligible[0, -budget:].nonzero().flatten().tolist()
    positions = chosen[0, -budget:].nonzero().flatten().tolist()
    predictions = ids[0, -budget:].tolist()
    return dict(buffer=buffer[0, -budget:].tolist(), eligible=allowed,
                proposed={p: predictions[p] for p in allowed},
                committed={p: predictions[p] for p in positions})


def first_difference(natural, angry):
    for step, (n, a) in enumerate(zip(natural, angry)):
        if n["buffer"] != a["buffer"] or n["eligible"] != a["eligible"]:
            raise ValueError("Natural answer histories diverged before the identified decision.")
        if n["committed"] != a["committed"]:
            return step
    return None


def trace_natural(backend, decoder, path, prompt):
    history, acoustic = [], []
    select = decoder.get_transfer_index_dynamic

    def observe(logits, temperature, remasking, mask_index, x, *args, **kwargs):
        ids, chosen = select(logits, temperature, remasking, mask_index, x, *args, **kwargs)
        history.append(snapshot(ids, chosen, mask_index, x, backend.budget))
        return ids, chosen

    def capture(module, args, output):
        acoustic.append(output.detach().clone())

    with backend.model.acoustic_connector.register_forward_hook(capture), \
            patch.object(decoder, "get_transfer_index_dynamic", observe):
        answer = backend.generate(path, prompt)["response"]
    if len(acoustic) != 1 or not history:
        raise ValueError("Expected one acoustic block and native dynamic decoder decisions.")
    return answer, history, acoustic[0]


def replay(backend, decoder, path, prompt, history, step, sites, donor=None, natural=None):
    """Force only *earlier* commits. At the target, measure the arm's own native choice."""
    select = decoder.get_transfer_index_dynamic
    measured = {}
    count = 0
    edits = 0

    def replace(module, args, output):
        nonlocal edits
        edits += 1
        if output.shape != donor.shape or output.dtype != donor.dtype or output.device != donor.device:
            raise ValueError("Mismatched acoustic connector blocks.")
        return donor

    def observe(logits, temperature, remasking, mask_index, x, *args, **kwargs):
        nonlocal count
        ref = history[count]
        offset = x.shape[1] - backend.budget
        if (x[0, offset:].tolist() != ref["buffer"]
                or mask_index[0, offset:].nonzero().flatten().tolist() != ref["eligible"]):
            raise ValueError("Counterfactual replay does not have the shared answer buffer/mask.")
        if count < step:
            # Native decoder will embed these IDs and advance its ordinary block schedule.
            ids = x.clone()
            chosen = torch.zeros_like(mask_index)
            for pos, token in ref["committed"].items():
                ids[0, offset + pos] = token
                chosen[0, offset + pos] = True
            count += 1
            return ids, chosen
        ids, chosen = select(logits, temperature, remasking, mask_index, x, *args, **kwargs)
        state = snapshot(ids, chosen, mask_index, x, backend.budget)
        if natural is not None and (state["committed"] != natural["committed"]
                                    or state["proposed"] != natural["proposed"]):
            raise ValueError("Natural replay failed to reproduce the original decision.")
        for pos, (n, a) in sites.items():
            scores = logits[0, offset + pos].float()
            token = state["proposed"][pos]
            measured[pos] = dict(token=token, committed=pos in state["committed"],
                                 confidence=float((scores[token] - scores.logsumexp(0)).exp()),
                                 angry_minus_neutral_logits=float(scores[a] - scores[n]))
        raise DecisionMeasured

    from contextlib import nullcontext
    hook = backend.model.acoustic_connector.register_forward_hook(replace) if donor is not None else nullcontext()
    with hook, patch.object(decoder, "get_transfer_index_dynamic", observe):
        try:
            backend.generate(path, prompt)
        except DecisionMeasured:
            if donor is not None and edits != 1:
                raise ValueError(f"Expected one replacement, got {edits}.")
            return measured
    raise ValueError("Native generation ended before the target decision.")


def diagnose(backend, decoder, paths, prompt, saved):
    traces, donors = {}, {}
    for arm in ("neutral", "angry"):
        response, traces[arm], donors[arm] = trace_natural(backend, decoder, paths[arm], prompt)
        if response != saved["responses"][arm]:
            raise ValueError(f"{arm} natural reply differs from saved swap-run reply.")
    n, a = traces["neutral"], traces["angry"]
    step = first_difference(n, a)
    if step is None:
        raise ValueError("Different saved texts without an observed divergent commitment.")
    nc, ac = n[step]["committed"], a[step]["committed"]
    sites = {p: (n[step]["proposed"][p], a[step]["proposed"][p])
             for p in sorted(nc.keys() | ac.keys()) if nc.get(p) != ac.get(p)}
    result = {}
    for arm, base, donor in [(ARMS[0], "neutral", None), (ARMS[1], "angry", None),
                             (ARMS[2], "neutral", donors["angry"]), (ARMS[3], "angry", donors["neutral"])]:
        result[arm] = replay(backend, decoder, paths[base], prompt, n, step, sites, donor,
                             natural=traces[base][step] if donor is None else None)
    return dict(forward=step + 1, sites=[dict(position=p, neutral_token=nt, angry_token=at,
                arms={arm: result[arm][p] for arm in ARMS}) for p, (nt, at) in sites.items()])


def run():
    plan_file = swap.PILOT / "plan.json"
    plan = json.loads(plan_file.read_text())
    spec = json.loads((swap.OUT / "run_config.json").read_text())
    if spec["plan_sha256"] != digest(plan_file) or len(plan["records"]) != 64:
        raise ValueError("Expected the frozen spoken IFEval swap cohort.")
    freeze(OUT / "config.json", dict(protocol="diffa-first-commit-v1", swap_config=spec))
    pending = []
    for record in plan["records"]:
        q = record["question_id"]
        source = swap.OUT / "answers" / f"{q}.json"
        saved = json.loads(source.read_text())
        identity = saved["identity"]
        paths = dict(neutral=clip_path(swap.PILOT, record["clip"]), angry=swap.OUT / "angry" / f"{q}.wav")
        if identity["question_id"] != q or any(digest(p) != identity[k+"_sha256"] for k, p in paths.items()):
            raise ValueError(f"Input WAV mismatch for {q}.")
        out = OUT / "answers" / f"{q}.json"
        checksum = digest(source)
        if out.exists():
            if json.loads(out.read_text())["source_sha256"] != checksum:
                raise ValueError(f"Saved decision belongs to a different swap run: {q}")
            continue
        row = dict(question_id=q, source_sha256=checksum,
                   strict={arm: saved["scores"][arm]["strict"]["prompt"] for arm in ("neutral", "angry")})
        if saved["responses"]["neutral"] == saved["responses"]["angry"]:
            write_json(out, dict(row, status="same_final_text"))
        else:
            pending.append((record, saved, paths, row, out))
    print(f"{len(pending)} changed-text prompts pending on GPU.", flush=True)
    if pending:
        with gpu(), torch.inference_mode():
            backend = swap.Diffa(plan["budget"])
            if backend.settings != spec["model"] or backend.model.stage != 2:
                raise ValueError("Model settings differ from the swap experiment.")
            import src.fast_dllm.diffa_generate as decoder
            for i, (record, saved, paths, row, out) in enumerate(pending, 1):
                decision = diagnose(backend, decoder, paths, record["prompt"], saved)
                write_json(out, dict(row, status="measured", **decision))
                print(f"{i}/{len(pending)} {row['question_id']} first difference at forward {decision['forward']}", flush=True)


def summary():
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "answers").glob("*.json"))]
    measured = [r for r in rows if r["status"] == "measured"]
    print(f"{len(rows)}/64 accounted for; {len(measured)} measured, {len(rows)-len(measured)} identical final texts skipped.")
    for label, group in [("all changed texts", measured),
                         ("strict angry rescues", [r for r in measured if r["strict"]["angry"] and not r["strict"]["neutral"]]),
                         ("strict angry breaks", [r for r in measured if r["strict"]["neutral"] and not r["strict"]["angry"]])]:
        if not group:
            continue
        print(f"{label} (N={len(group)} prompts)")
        margins = []
        for r in group:
            tokens = [s for s in r["sites"] if s["angry_token"] != s["neutral_token"]]
            if tokens:
                margins.append({arm: mean(s["arms"][arm]["angry_minus_neutral_logits"] for s in tokens) for arm in ARMS})
        print(f"  {len(margins)} with competing token IDs; {len(group)-len(margins)} differed only in which positions committed.")
        if margins:
            for arm in ARMS[1:]:
                gains = [m[arm] - m["neutral"] for m in margins]
                print(f"  {arm} vs neutral: mean margin shift {mean(gains):+.3f} logits, positive on {sum(v > 0 for v in gains)}/{len(gains)} prompts")
        for arm in ARMS[2:]:
            def matches(site, target):
                v, ref = site["arms"][arm], site["arms"][target]
                return (v["committed"] == ref["committed"]
                        and (not v["committed"] or v["token"] == ref["token"]))
            angry_fraction = [mean(matches(s, "angry") for s in r["sites"]) for r in group]
            neutral_fraction = [mean(matches(s, "neutral") for s in r["sites"]) for r in group]
            print(f"  {arm}: on differing sites, matches angry {mean(angry_fraction):.1%}, neutral {mean(neutral_fraction):.1%} (prompt-weighted)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary"))
    if parser.parse_args().action == "run":
        if Path("/workspace/.hf_home/hub").is_dir():
            os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
        with lock(OUT / ".lock"):
            run()
    summary()
