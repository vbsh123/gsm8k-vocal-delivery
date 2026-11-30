"""Measure the residual change induced by PBIF head steering against the original PBIF fit."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

import torch

import kimi_pbif_heads as heads
from winning_diffa_sweeps import digest, freeze

prior = heads.prior
OUT = Path("outputs/kimi-pbif-head-alignment")
READOUTS = (15, 27)


def geometry(shifts, original):
    """Each row is one matched request, averaged across its two orders."""
    moved = shifts.double().mean(0)
    target = original.double()
    norms = moved.norm(dim=-1) * target.norm(dim=-1)
    dots = (moved * target).sum(-1)
    return [dict(layer=layer, cosine=(dot / norm).item() if norm.item() else None,
                 shift_norm=step.norm().item(), angry_vector_norm=ref.norm().item())
            for layer, dot, norm, step, ref in zip(READOUTS, dots, norms, moved, target, strict=True)]


def inputs():
    base, controls, split = prior.inputs()
    original = prior.read_tensor(prior.vector_file())
    if (original["config_sha256"] != digest(prior.OUT/"run_config.json")
            or any(original.get(key) != value for key, value in split.items())
            or original["vector"].shape != (28, 3584) or not original["vector"].isfinite().all()):
        raise ValueError("Original spoken PBIF whole-answer vector does not match the frozen fit")
    reference = original["vector"][list(READOUTS)]
    root_plan = dict(protocol="kimi-pbif-head-alignment-v1", source_sha256=split["source_sha256"],
                     reference_sha256=digest(prior.vector_file()), readouts=list(READOUTS),
                     test_ids=split["test_ids"], orders=list(heads.ORDERS))
    return base, controls, split, root_plan, reference


def entries(base, controls, split):
    """Yield previously scored generations, their exact interventions, and provenance."""
    for whole in (False, True):
        folder = heads.OUT.with_name(heads.OUT.name+"-whole-answer") if whole else heads.OUT
        for stage in (("heldout", "heldout-first") if whole else ("heldout",)):
            path = folder/stage/"run_config.json"
            if not path.exists():
                continue
            plan = json.loads(path.read_text())
            if (plan["fit_config_sha256"] != digest(folder/"run_config.json")
                    or json.loads((folder/"run_config.json").read_text()) != heads.config(base, split, whole_answer=whole)
                    or set(plan["bank"]) != set(split["test_ids"])
                    or plan["vectors_sha256"] != digest(folder/"head-vectors.pt")
                    or (stage == "heldout-first") != (plan.get("edit_schedule") == "first prediction only")):
                raise ValueError(f"Incompatible held-out head run: {path}")
            groups = prior.read_tensor(folder/"head-vectors.pt")["groups"]
            key = ("whole" if whole else "original") + ("-first" if stage == "heldout-first" else "-every")
            rows = prior.saved(path.parent, plan)
            provenance = digest(path)
            for (q,_), row in rows.items():
                order, arm = row["order"], row["arm"]
                neutral = controls[q, f"{order}/neutral"]
                if row["audio_sha256"] != neutral["audio_sha256"]:
                    raise ValueError(f"Neutral audio mismatch: {q} {order}")
                yield "neutral", q, order, neutral, None, split["source_sha256"]
                group, strength = plan["arms"][arm]
                yield key+"-"+arm, q, order, row, (groups[group], strength, stage == "heldout-first"), provenance


def run(action):
    base, controls, split, root_plan, reference = inputs()
    jobs = {}
    for arm, q, order, row, edit, provenance in entries(base, controls, split):
        jobs[arm,q,order] = (row, edit, provenance)
    if not jobs:
        print("Awaiting held-out PBIF head responses.")
        return
    if action == "run":
        freeze(OUT/"run_config.json", root_plan)
    elif not (OUT/"run_config.json").exists():
        print("No alignment captures yet.")
        return
    elif json.loads((OUT/"run_config.json").read_text()) != root_plan:
        raise ValueError("Alignment reference or source split changed")
    paths = {k:OUT/k[0]/f"{k[1]}-{k[2]}.pt" for k in jobs}
    pending = [k for k,p in paths.items() if not p.exists()]
    receipt = digest(OUT/"run_config.json")
    if action == "run" and pending:
        with heads.fit.gpu_queue(), torch.inference_mode():
            model = heads.fit.kimi.load_model(Path("external/Kimi-Audio"))
            blocks = heads.fit.kimi.decoder_layers(model)
            readout_layers = [blocks[i] for i in READOUTS]
            projections = heads.projections(model)
            with heads.spoken.long_audio_guard(model, base):
                for i,k in enumerate(pending, 1):
                    row, edit, provenance = jobs[k]
                    if digest(row["audio_file"]) != row["audio_sha256"]:
                        raise ValueError(f"Recording changed: {k}")
                    context = nullcontext() if edit is None else heads.edit_heads(
                        projections, edit[0], edit[1], first_only=edit[2])
                    with context:
                        captured = heads.fit.capture(model, readout_layers, row, dict(base, layers=[0, 1]))
                    path = paths[k]
                    path.parent.mkdir(exist_ok=True)
                    heads.fit.kimi.atomic_save(path, dict(key=k, receipt=receipt, source=provenance,
                        response_sha256=sha256(captured["response"].encode()).hexdigest(),
                        means=captured["answer_means"], forwards=captured["forwards"]))
                    print(f"Captured {i}/{len(pending)} {k}", flush=True)
    means = {}
    mismatches = {}
    for k,path in paths.items():
        if path.exists():
            item = prior.read_tensor(path)
            row, _, source = jobs[k]
            if ((item["key"],item["receipt"],item["source"]) != (k,receipt,source)
                    or item["means"].shape != reference.shape or not item["means"].isfinite().all()):
                raise ValueError(f"Incompatible alignment capture: {path}")
            if item["response_sha256"] == sha256(row["response"].encode()).hexdigest():
                means[k] = item["means"]
            else:
                mismatches[k[0]] = mismatches.get(k[0], 0) + 1
    print(f"{len(means)}/{len(jobs)} available generation replays match saved text. Mismatches: {mismatches}")
    # Hold the prompt cohort fixed between selected and random for a given protocol.
    for mode in ("original-every", "whole-every", "whole-first"):
        arms = ("neutral", mode+"-selected", mode+"-random")
        ids = [q for q in split["test_ids"] if all((arm,q,o) in means for arm in arms for o in heads.ORDERS)]
        if not ids:
            continue
        for arm in arms[1:]:
            shifts = torch.stack([torch.stack([means[arm,q,o] - means["neutral",q,o] for o in heads.ORDERS]).mean(0)
                                  for q in ids])
            metrics = geometry(shifts, reference)
            print(f"{arm} · {len(ids)}/99 requests · " + " | ".join(
                f"L{m['layer']} cosine {m['cosine']:+.3f}, shift norm {m['shift_norm']:.2f}, angry norm {m['angry_vector_norm']:.2f}"
                if m["cosine"] is not None else f"L{m['layer']} cosine undefined (zero norm)" for m in metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary"))
    action = parser.parse_args().action
    if action == "run":
        with prior.job_lock(OUT):
            run(action)
    else:
        run(action)
