"""Find and intervene on behavior-linked Kimi audio subspaces in spoken PBIF."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch

import kimi_bbh_layer_diagnostic as kimi
from phi4_queued_workers import gpu_queue
from phi4_sweep import job_lock
from evaluate_kimi_audio import messages
from kimi_ifeval_audio_sweep import audio_mask
import kimi_pbif_spoken_steering as prior
import kimi_pbif_spoken as spoken
from kimi_spoken_ifeval import generate
from run_diffa_spoken_prompt import saved
from winning_diffa_sweeps import atomic_text, digest, freeze

OUT = Path("outputs/kimi-pbif-adaptive-audio")
TRAIN_STYLES = ("angry", "neutral", "happy", "terrified")
STYLES = (*TRAIN_STYLES, "sad")
LAYERS = (6, 15)
RANKS = (1, 4)
ORDERS = spoken.pbif.ORDERS
CONFIG = "run_config.json"


def sources():
    base, controls, split = prior.inputs()
    extra = json.loads((spoken.EXTRA / CONFIG).read_text())
    if {k: v for k, v in base.items() if k != "records"} != {
        k: v for k, v in extra.items() if k != "records"
    }:
        raise ValueError("Original PBIF runs differ in settings or question bank.")
    controls.update(saved(spoken.EXTRA, extra))
    records = {(r["question_id"], r["order"], r["style"]): r for r in base["records"] + extra["records"]}
    keys = {(q, order, style) for q in base["bank"] for order in ORDERS for style in STYLES}
    if records.keys() != keys or controls.keys() != {(q, f"{o}/{s}") for q, o, s in keys}:
        raise ValueError("Expected complete original answers and plans for all five spoken deliveries.")
    for (q, o, s), record in records.items():
        if record["condition"] != f"{o}/{s}" or record["spoken_prompt"] != base["bank"][q]["prompts"][o]:
            raise ValueError(f"Mismatched recording or baseline for {q}/{o}/{s}.")
    spec = dict(
        protocol="kimi-pbif-adaptive-prefill-v1",
        layers=list(LAYERS),
        ranks=list(RANKS),
        train_styles=list(TRAIN_STYLES),
        train=split["collection_ids"][:-19],
        validation=split["collection_ids"][-19:],
        test=split["test_ids"],
        sources=[digest(d / CONFIG) for d in (spoken.OUTPUT, spoken.EXTRA)],
        natural_answers=[digest(d / "deliveries.jsonl") for d in (spoken.OUTPUT, spoken.EXTRA)],
        fit_method="left singular vectors of paired activation/output-probability cross-products",
        fit_output="first native text prediction; 64 token IDs with greatest summed paired squared change",
        selection="largest mean reduction in squared first-token probability distance to natural angry",
        target="angry fitting mean projected into selected subspace; close the full projected gap once at prefill",
        heldout_diagnostic_requests=20,
    )
    return base, controls, records, spec


def edited_states(hidden, mask, basis, target, placebo=None, fixed_shift=None):
    """Move the recording mean to the source angry centroid within the fitted subspace."""
    slots = hidden[mask.bool()].float()
    basis = basis.to(slots)
    if fixed_shift is None:
        gap = target.to(slots) - slots.mean(0) @ basis
        delta = (basis if placebo is None else placebo.to(slots)) @ gap
    else:
        delta = fixed_shift.to(slots)
    result = hidden.clone()
    result[mask.bool()] = (slots + delta).to(hidden.dtype)
    return result


@contextmanager
def edit(model, layer, basis, target, placebo=None, fixed_shift=None):
    applied = 0
    with audio_mask(model) as state:

        def hook(module, args, outputs):
            nonlocal applied
            mask = state.get("mask")
            if mask is None:
                return
            if mask.shape != outputs[0].shape[:2] or applied:
                raise ValueError("Expected one native audio prefill.")
            applied += 1
            return (edited_states(outputs[0], mask, basis, target, placebo, fixed_shift), *outputs[1:])

        handle = kimi.decoder_layers(model)[layer].register_forward_hook(hook)
        try:
            yield
            if applied != 1:
                raise ValueError("Audio subspace edit did not run exactly once.")
        finally:
            handle.remove()


def prediction(model, record, base, intervention=None):
    from kimia_infer.utils.sampler import KimiASampler

    original = KimiASampler.sample_text_logits
    probs = []

    def observe(instance, logits, *args, **kwargs):
        values = logits.reshape(-1, logits.shape[-1])[-1].float().softmax(-1)
        if not values.isfinite().all():
            raise ValueError("Nonfinite native first-token distribution.")
        probs.append(values.cpu())
        return original(instance, logits, *args, **kwargs)

    if digest(record["audio_file"]) != record["audio_sha256"]:
        raise ValueError(f"Changed recording: {record['audio_file']}")
    kimi.seed()
    with patch.object(KimiASampler, "sample_text_logits", observe):
        if intervention is None:
            layers = [kimi.decoder_layers(model)[layer] for layer in LAYERS]
            with audio_mask(model) as state, kimi.capture_audio_means(layers, state) as captured:
                model.generate(
                    messages(record["audio_file"], base["prompt"]),
                    **dict(base["params"], max_new_tokens=1),
                )
            means = kimi.finish_audio(captured, len(LAYERS))
        else:
            with edit(model, **intervention):
                model.generate(
                    messages(record["audio_file"], base["prompt"]),
                    **dict(base["params"], max_new_tokens=1),
                )
            means = None
    if len(probs) != 1:
        raise ValueError("Expected a single native text prediction.")
    return means, probs[0]


def cached_capture(q, receipt):
    item = prior.read_tensor(OUT / "captures" / f"{q}.pt")
    if item["receipt"] != receipt or item["q"] != q:
        raise ValueError(f"Capture receipt mismatch for {q}")
    return item


def collect(model, base, records, ids, receipt):
    folder = OUT / "captures"
    folder.mkdir(exist_ok=True)
    for i, q in enumerate(ids, 1):
        if (folder / f"{q}.pt").exists():
            continue
        examples = [prediction(model, records[q, o, s], base) for o in ORDERS for s in TRAIN_STYLES]
        all_means, all_probs = zip(*examples)
        means = torch.stack(all_means).unflatten(0, (len(ORDERS), len(TRAIN_STYLES)))
        probs = torch.stack(all_probs).unflatten(0, (len(ORDERS), len(TRAIN_STYLES)))
        kimi.atomic_save(folder / f"{q}.pt", dict(q=q, receipt=receipt, means=means, probs=probs))
        print(f"Prefill captures {i}/{len(ids)} requests", flush=True)


def fit_spaces(ids, receipt):
    # X is the same-question angry-minus-other audio difference. Y is the matching
    # change in the first-token probability distribution. Leading left singular
    # vectors of X.T @ Y identify activation contrasts that covary with behavior.
    energy = 0
    for q in ids:
        p = cached_capture(q, receipt)["probs"]
        energy += (p[:, :1] - p[:, 1:]).square().sum((0, 1))
    tokens = energy.topk(min(64, energy.numel())).indices
    cross = None
    center = None
    for q in ids:
        row = cached_capture(q, receipt)
        h, p = row["means"].double(), row["probs"][:, :, tokens].double()
        x, y = h[:, :1] - h[:, 1:], p[:, :1] - p[:, 1:]
        product = torch.einsum("osld,ost->ldt", x, y)
        cross = product if cross is None else cross + product
        centroid = h[:, 0].mean(0)
        center = centroid if center is None else center + centroid
    center /= len(ids)
    candidates = {}
    for idx, layer in enumerate(LAYERS):
        u, singular, _ = torch.linalg.svd(cross[idx], full_matrices=False)
        for rank in RANKS:
            if rank > len(singular) or singular[rank - 1] <= max(float(singular[0]) * 1e-10, 1e-15):
                continue
            basis = u[:, :rank].contiguous().float()
            candidates[f"L{layer}-rank{rank}"] = dict(
                layer=layer, basis=basis, target=center[idx].float() @ basis
            )
    if not candidates:
        raise ValueError("No behavior-linked subspace identified in fitting data.")
    return candidates


def random_complement(basis):
    rng = torch.Generator().manual_seed(42)
    noise = torch.randn(basis.shape, generator=rng)
    return torch.linalg.qr(noise - basis @ (basis.T @ noise)).Q


def validate(model, base, records, ids, receipt, candidates):
    folder = OUT / "validation"
    folder.mkdir(exist_ok=True)
    totals = {}
    for i, q in enumerate(ids, 1):
        path = folder / f"{q}.json"
        if not path.exists():
            probs = cached_capture(q, receipt)["probs"]
            scores = {}
            for name, spec in candidates.items():
                for random_control in (False, True):
                    arm = dict(spec)
                    if random_control:
                        arm["placebo"] = random_complement(spec["basis"])
                    reduction = 0.0
                    for oi, o in enumerate(ORDERS):
                        angry = probs[oi, 0]
                        for si, s in enumerate(TRAIN_STYLES):
                            _, moved = prediction(model, records[q, o, s], base, arm)
                            # Positive means the actual edit brought the next-token
                            # distribution closer to natural angry. Angry checks drift.
                            reduction += float(
                                (probs[oi, si] - angry).square().sum() - (moved - angry).square().sum()
                            )
                    scores[name + ("-random" if random_control else "")] = reduction / (
                        len(ORDERS) * len(TRAIN_STYLES)
                    )
            freeze(path, dict(receipt=receipt, scores=scores))
            print(f"Intervention validation {i}/{len(ids)} requests", flush=True)
        row = json.loads(path.read_text())
        if row["receipt"] != receipt:
            raise ValueError(f"Validation receipt mismatch for {q}")
        for name, v in row["scores"].items():
            totals[name] = totals.get(name, 0.0) + v / len(ids)
    best = max(candidates, key=totals.__getitem__)
    freeze(OUT / "selection.json", dict(selected=best, mean_squared_distance_reduction=totals))
    return candidates[best]


def diagnostic(model, base, records, ids, receipt, winner):
    """Matched angry donors are available only for this held-out causal check."""
    folder = OUT / "donor-check"
    folder.mkdir(exist_ok=True)
    layer, basis = winner["layer"], winner["basis"]
    layer_index = LAYERS.index(layer)
    names = ("adaptive", "donor-subspace", "donor-complement", "donor-full-mean")
    for i, q in enumerate(ids, 1):
        path = folder / f"{q}.json"
        if path.exists():
            if json.loads(path.read_text())["receipt"] != receipt:
                raise ValueError(f"Donor diagnostic receipt mismatch for {q}")
            continue
        cases = []
        for order in ORDERS:
            donor, angry_probs = prediction(model, records[q, order, "angry"], base)
            donor_mean = donor[layer_index]
            for style in STYLES:
                if style == "angry":
                    continue
                record = records[q, order, style]
                start, probs = prediction(model, record, base)
                full_shift = donor_mean - start[layer_index]
                projected = basis @ (basis.T @ full_shift)
                interventions = (
                    winner,
                    dict(winner, fixed_shift=projected),
                    dict(winner, fixed_shift=full_shift - projected),
                    dict(winner, fixed_shift=full_shift),
                )
                before = float((probs - angry_probs).square().sum())
                reductions = {}
                for name, arm in zip(names, interventions, strict=True):
                    _, moved = prediction(model, record, base, arm)
                    reductions[name] = before - float((moved - angry_probs).square().sum())
                cases.append(
                    dict(order=order, style=style, baseline_distance=before, reductions=reductions)
                )
        freeze(path, dict(receipt=receipt, cases=cases))
        print(f"Held-out donor check {i}/{len(ids)} requests", flush=True)


def calibrate():
    base, _, records, spec = sources()
    freeze(OUT / "fit.json", spec)
    receipt = digest(OUT / "fit.json")
    artifact = OUT / "subspace.pt"
    check_ids = spec["test"][: spec["heldout_diagnostic_requests"]]
    if artifact.exists():
        vector_hash = digest(artifact)
        completed = [OUT / "donor-check" / f"{q}.json" for q in check_ids]
        if all(p.is_file() and json.loads(p.read_text())["receipt"] == vector_hash for p in completed):
            return
    ids = spec["train"] + spec["validation"]
    fit_rows = [records[q, o, s] for q in ids for o in ORDERS for s in TRAIN_STYLES]
    with gpu_queue(), torch.inference_mode():
        model = kimi.load_model(Path("external/Kimi-Audio"))
        if not artifact.exists():
            with spoken.long_audio_guard(model, dict(base, records=fit_rows)):
                collect(model, base, records, ids, receipt)
                candidates = fit_spaces(spec["train"], receipt)
                winner = validate(model, base, records, spec["validation"], receipt, candidates)
            kimi.atomic_save(artifact, dict(receipt=receipt, **winner))
        fitted = prior.read_tensor(artifact)
        if fitted.pop("receipt") != receipt:
            raise ValueError("Donor diagnostic and fit receipts differ.")
        check_rows = [records[q, o, s] for q in check_ids for o in ORDERS for s in STYLES]
        with spoken.long_audio_guard(model, dict(base, records=check_rows)):
            diagnostic(model, base, records, check_ids, digest(artifact), fitted)


def run():
    with job_lock(OUT):
        # Exit the calibration CUDA process before the generator acquires the shared GPU.
        subprocess.run([sys.executable, "-u", __file__, "calibrate"], check=True)
        base, _, records, spec = sources()
        if spec != json.loads((OUT / "fit.json").read_text()):
            raise ValueError("Calibration sources changed before generation.")
        receipt = digest(OUT / "fit.json")
        artifact = OUT / "subspace.pt"
        winner = prior.read_tensor(artifact)
        if winner.pop("receipt") != receipt:
            raise ValueError("Selected subspace does not match the frozen fit.")
        test_rows = [records[q, o, s] for q in spec["test"] for o in ORDERS for s in STYLES]
        plan = dict(
            base,
            protocol=spec["protocol"],
            records=test_rows,
            fit_sha256=receipt,
            vector_sha256=digest(artifact),
            test_ids=spec["test"],
        )
        folder = OUT / "heldout"
        freeze(folder / CONFIG, plan)
        print(
            f"Steering {len(test_rows)} recordings at L{winner['layer']}, rank {winner['basis'].shape[1]}.",
            flush=True,
        )
        generate(
            plan,
            folder,
            input_guard=spoken.long_audio_guard,
            response_guard=lambda model, record: edit(model, **winner),
        )


def summary():
    print(
        f"Prefill capture {len(list((OUT / 'captures').glob('*.pt')))}/99 requests. "
        f"Intervention validation {len(list((OUT / 'validation').glob('*.json')))}/19."
    )
    selection = OUT / "selection.json"
    if selection.exists():
        report = json.loads(selection.read_text())
        name = report["selected"]
        gains = report["mean_squared_distance_reduction"]
        print(
            f"{name} validation distance reduction vs natural angry: {gains[name]:+.6f}, "
            f"norm-matched random {gains[name + '-random']:+.6f} (higher is closer)."
        )
    checks = [json.loads(p.read_text()) for p in sorted((OUT / "donor-check").glob("*.json"))]
    print(f"Held-out donor check {len(checks)}/20 requests.")
    if checks:
        for style in STYLES:
            cases = [c for r in checks for c in r["cases"] if c["style"] == style]
            if cases:
                reductions = {
                    name: sum(c["reductions"][name] for c in cases) / len(cases)
                    for name in cases[0]["reductions"]
                }
                values = ", ".join(f"{name} {val:+.6f}" for name, val in reductions.items())
                baseline = sum(c["baseline_distance"] for c in cases) / len(cases)
                print(f"  {style} first-token distance {baseline:.6f} before editing. Reductions: {values}")
    folder = OUT / "heldout"
    if not (folder / CONFIG).exists():
        return
    plan = json.loads((folder / CONFIG).read_text())
    rows = saved(folder, plan)
    ids = [q for q in plan["test_ids"] if all((q, f"{o}/{s}") in rows for o in ORDERS for s in STYLES)]
    print(
        f"{len(rows)}/{len(plan['records'])} answers, {len(ids)} requests complete across styles and orders."
    )
    if not ids:
        return
    base, controls, _, spec = sources()
    if spec != json.loads((OUT / "fit.json").read_text()):
        raise ValueError("Natural reference sources changed.")
    verifier = spoken.pbif.registry(spoken.source_cache())
    scores = {}
    for q in ids:
        for o in ORDERS:
            for s in STYLES:
                key = q, f"{o}/{s}"
                scores[key] = [
                    spoken.pbif.checks(base["bank"][q], verifier, group[key]["response"])
                    for group in (controls, rows)
                ]
    report = {}
    for s in STYLES:
        good = bad = targets = recovered = 0
        changes = []
        for q in ids:
            net = 0
            for o in ORDERS:
                natural, edited = scores[q, f"{o}/{s}"]
                angry, _ = scores[q, f"{o}/angry"]
                for n, e, a in zip(natural, edited, angry, strict=True):
                    good += e and not n
                    bad += n and not e
                    targets += a and not n
                    recovered += a and not n and e
                net += sum(edited) - sum(natural)
            changes.append(net / (7 * len(ORDERS)))
        report[s] = dict(
            spoken.pbif.paired_mean(changes),
            rescued=good,
            broken=bad,
            angry_only_available=targets,
            angry_only_recovered=recovered,
        )
        print(
            f"{s} vs own natural: {report[s]['gain_pp']:+.2f} pp, p={report[s]['p']}, "
            f"{good} rescued / {bad} broken; angry-only {recovered}/{targets}"
            if s != "angry"
            else f"angry vs natural angry: {report[s]['gain_pp']:+.2f} pp, {good} rescued / {bad} broken."
        )
    if len(rows) == len(plan["records"]):
        atomic_text(
            folder / "summary.json", json.dumps(dict(requests=len(ids), styles=report), indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary", "calibrate"))
    {"run": run, "summary": summary, "calibrate": calibrate}[parser.parse_args().action]()
