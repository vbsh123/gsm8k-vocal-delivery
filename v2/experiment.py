"""The three model operations: generate natural answers, fit a direction, apply it."""

import json
import math
from collections import defaultdict
from contextlib import nullcontext
from hashlib import sha256

from .cohort import natural_records
from .recordings import clip_path
from .utils import digest, freeze, gpu, write_json


def backend(plan, group="answer", head=None, schedule="all"):
    if plan["model"] == "diffa":
        from .diffa import Diffa

        return Diffa(plan["budget"], group)
    from .kimi import Kimi

    if plan.get("kimi_audio_first"):
        return Kimi(plan["budget"], group, head, schedule, audio_first=True)
    return Kimi(plan["budget"], group, head, schedule)


def row_id(record):
    parts = [record["question_id"], record["order"], record["style"]]
    return sha256(json.dumps(parts).encode()).hexdigest()


def save_tensor(path, data):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def _check_reasoning_split(plan, fit, test):
    saved = plan.get("reasoning_split")
    if saved and (set(test) != set(saved["test_ids"]) or
                  (fit is not None and set(fit) != set(saved["collection_ids"]))):
        raise ValueError("Use the frozen split for this written reasoning bank.")


def _problem_hashes(plan, ids):
    # Same normalization as the paper's six-task transfer. Keep only fingerprints in the vector.
    for q in ids:
        item = plan["bank"][q]
        if "question" in item:
            text = "".join(item["question"].split("Let's think step by step")[0].casefold().split())
            yield sha256(text.encode()).hexdigest()


def validate_vector(fit, model):
    import torch

    v = fit["direction"]
    head = fit.get("head")
    kimi = model == "kimi"
    layers = 28 if kimi else 32
    groups = ("answer", "audio", "head") if kimi else ("answer", "audio", "acoustic", "semantic", "active")
    if (fit["model"] != model or fit["group"] not in groups
            or not isinstance(fit["layer"], int) or not 0 <= fit["layer"] < layers
            or (fit["group"] == "head") != (head is not None)
            or (head is not None and (not isinstance(head, int) or not 0 <= head < 28))):
        raise ValueError("Invalid vector model, layer, group or head")
    width = 128 if head is not None else (3584 if kimi else 4096)
    if (not isinstance(v, torch.Tensor) or v.shape != (width,) or not v.is_floating_point()
            or not v.isfinite().all() or not v.any()):
        raise ValueError(f"Expected a nonzero finite floating-point vector of width {width}")
    if set(fit.get("collection_ids", ())) & set(fit.get("test_ids", ())):
        raise ValueError("Vector fitting and test sets overlap")


def generate(run, plan, *, vector=None, strength=1.0, schedule="all", target_ids=None,
             second_vector=None, second_strength=1.0, audio_style="neutral"):
    import torch

    checksum = digest(run / "plan.json")
    records = natural_records(plan)
    receipt = {}
    folder = run / "natural"
    group, head = "answer", None
    if vector is not None:
        fit = torch.load(vector, map_location="cpu", weights_only=True)
        validate_vector(fit, plan["model"])
        if not math.isfinite(strength):
            raise ValueError("Use a finite steering strength")
        source = fit["benchmark"]
        if target_ids is None:
            if fit["plan_sha256"] != checksum:
                raise ValueError("For cross-benchmark steering, specify the target --transfer-split.")
            test = set(fit["test_ids"])
        else:
            if source == plan["benchmark"] or fit["model"] != plan["model"]:
                raise ValueError("Transfer requires different benchmarks and the same model.")
            test = set(target_ids)
        _check_reasoning_split(plan, None, test)
        if audio_style not in plan["styles"] or not math.isfinite(second_strength):
            raise ValueError("Use a prepared audio style and finite vector weights.")
        if second_vector is None and second_strength != 1:
            raise ValueError("A second strength requires --second-vector.")
        extra = {}
        suffix = ""
        direction = fit["direction"]
        if fit.get("method") == "divergence":
            extra["method"] = "divergence"
            if target_ids is not None:
                seen = set(fit["fit_text_hashes"])
                overlap = {q for q in test if seen.intersection(_problem_hashes(plan, [q]))}
                test -= overlap
                extra["excluded_overlap"] = sorted(overlap)
        if second_vector is not None:
            other = torch.load(second_vector, map_location="cpu", weights_only=True)
            validate_vector(other, plan["model"])
            keys = ("model", "checkpoint", "plan_sha256", "collection_ids", "test_ids",
                    "method", "layer", "group", "head")
            if any(fit.get(k) != other.get(k) for k in keys) or direction.shape != other["direction"].shape:
                raise ValueError("Compose directions fitted with the same model, protocol, split and layer.")
            direction = strength * direction + second_strength * other["direction"]
            if not direction.isfinite().all():
                raise ValueError("Non-finite combination")
            extra.update(second_vector_sha256=digest(second_vector), second_emotion=other["emotion"],
                         second_strength=second_strength)
            suffix = f"-plus-{other['emotion']}-x{second_strength:g}"
        if audio_style != "neutral":
            extra["audio_style"] = audio_style
            suffix += f"-audio-{audio_style}"
        group, head = fit["group"], fit["head"]
        if group == "audio" and schedule != "all":
            raise ValueError("Audio positions can only be steered during prefill on Kimi.")
        records = [r for r in records if r["question_id"] in test and r["style"] == audio_style]
        if not records or {r["question_id"] for r in records} != test:
            raise ValueError("Missing test questions or empty disjoint transfer.")
        prefix = "" if target_ids is None else f"from-{source}-"
        folder = run / "steered" / f"{prefix}{vector.parent.name}-{schedule}-x{strength:g}{suffix}"
        folder.mkdir(parents=True, exist_ok=True)
        freeze(
            folder / "intervention.json",
            dict(
                vector_sha256=digest(vector),
                source_benchmark=source,
                target_ids=sorted(test),
                emotion=fit["emotion"],
                layer=fit["layer"],
                group=group,
                head=head,
                strength=strength,
                schedule=schedule,
                **extra,
            ),
        )
        receipt["intervention_sha256"] = digest(folder / "intervention.json")
    pending = []
    clips = {}
    for record in records:
        target = folder / "answers" / f"{row_id(record)}.json"
        clip = record["clip"]
        if clip not in clips:
            path = clip_path(run, clip)
            clips[clip] = (path, digest(path))
        path, audio_hash = clips[clip]
        if target.exists():
            row = json.loads(target.read_text())
            if (
                row["record"] != record
                or row["audio_sha256"] != audio_hash
                or row["plan_sha256"] != checksum
                or row.get("intervention_sha256") != receipt.get("intervention_sha256")
            ):
                raise ValueError(f"Incompatible saved response: {target}")
        else:
            pending.append((record, target, path, audio_hash))
    if pending:
        with gpu(), torch.inference_mode():
            model = backend(plan, group, head, schedule)
            freeze(run / "model.json", model.settings)
            if vector is not None and fit["checkpoint"] != model.checkpoint:
                raise ValueError("The vector was fitted with a different model checkpoint.")
            complete = len(records) - len(pending)
            for record, target, path, audio_hash in pending:
                intervention = (
                    nullcontext()
                    if vector is None
                    else model.steer(fit["layer"], direction, strength if second_vector is None else 1.0)
                )
                with intervention:
                    answer = model.generate(path, record["prompt"])
                write_json(
                    target, dict(record=record, plan_sha256=checksum, audio_sha256=audio_hash, **receipt, **answer)
                )
                complete += 1
                print(f"{complete}/{len(records)} {record['question_id']} {record['style']}", flush=True)
    print(f"{len(records)} responses in {folder}.")


def collect(run, plan, fit_ids, test_ids, emotion, layer, group, head, *, method="mean"):
    import torch

    if emotion == "neutral" or emotion not in plan["styles"]:
        raise ValueError("Choose a prepared non-neutral style for the emotion-minus-neutral direction.")
    if "neutral" not in plan["styles"] or method not in ("mean", "divergence"):
        raise ValueError("Expected paired neutral inputs and a known fitting method.")
    if method == "divergence" and (group != "answer" or head is not None):
        raise ValueError("First divergence uses the answer group without a head.")
    _check_reasoning_split(plan, fit_ids, test_ids)
    folder = run / "vectors" / f"{emotion}-L{layer}-{group}"
    if method == "divergence":
        folder = folder.with_name(folder.name + "-divergence")
    if head is not None:
        folder = folder.with_name(f"{folder.name}-H{head}")
    folder.mkdir(parents=True, exist_ok=True)
    spec = dict(
        plan_sha256=digest(run / "plan.json"),
        benchmark=plan["benchmark"],
        model=plan["model"],
        emotion=emotion,
        layer=layer,
        group=group,
        head=head,
        collection_ids=fit_ids,
        test_ids=test_ids,
    )
    if method == "divergence":
        spec["method"] = method
        spec["fit_text_hashes"] = sorted(_problem_hashes(plan, fit_ids))
    freeze(folder / "fit.json", spec)
    records = defaultdict(dict)
    for row in plan["records"]:
        records[row["question_id"]][row["order"], row["style"]] = row
    totals = []
    model = None
    from contextlib import ExitStack

    with ExitStack() as stack:
        for i, qid in enumerate(fit_ids):
            pairs = records[qid]
            orders = [order for order, style in pairs if style == "neutral"]
            files = {}
            for order in orders:
                for style in ("neutral", emotion):
                    r = pairs[order, style]
                    files[order, style] = clip_path(run, r["clip"])
            hashes = [digest(p) for p in files.values()]
            checkpoint = folder / "pairs" / f"{i:05d}.pt"
            if checkpoint.exists():
                pair = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if pair["question_id"] != qid or pair["audio_sha256"] != hashes:
                    raise ValueError(f"Changed fitting pair: {qid}")
            else:
                if model is None:
                    stack.enter_context(gpu())
                    stack.enter_context(torch.inference_mode())
                    model = backend(plan, group, head)
                    freeze(run / "model.json", model.settings)
                events = []
                order_differences = []
                for order in orders:
                    if method == "divergence":
                        from .divergence import measure

                        prompt = pairs[order, "neutral"]["prompt"]
                        if prompt != pairs[order, emotion]["prompt"]:
                            raise ValueError("Divergence requires matching textual inputs.")
                        paths = {style: files[order, style] for style in ("neutral", emotion)}
                        event = measure(plan["model"], model, paths, prompt, emotion, layer)
                        delta = event.pop("delta")
                        events.append(dict(order=order, **event))
                        if delta is not None:
                            order_differences.append(delta.double())
                        continue
                    with model.capture(layer) as neutral_trace:
                        model.generate(files[order, "neutral"], pairs[order, "neutral"]["prompt"])
                    with model.capture(layer) as emotion_trace:
                        model.generate(files[order, emotion], pairs[order, emotion]["prompt"])

                    emotion_minus_neutral = model.difference(neutral_trace, emotion_trace)
                    order_differences.append(emotion_minus_neutral.double())
                delta = torch.stack(order_differences).mean(0) if order_differences else None
                if delta is not None and not torch.isfinite(delta).all():
                    raise ValueError(f"Non-finite direction on {qid}")
                pair = dict(question_id=qid, audio_sha256=hashes, delta=delta)
                if method == "divergence":
                    # Kimi counts each divergent order. DIFFA gives each request one vote.
                    pair.update(events=events, weight=len(order_differences) if plan["model"] == "kimi" else 1)
                save_tensor(checkpoint, pair)
                print(f"{i + 1}/{len(fit_ids)} fitting requests", flush=True)
            if pair["delta"] is not None:
                totals.extend([pair["delta"]] * pair.get("weight", 1))
    if not totals:
        raise ValueError("No divergent pairs in the fitting split.")
    if method == "divergence":
        spec["contributions"] = len(totals)
    path = folder / "direction.pt"
    settings = json.loads((run / "model.json").read_text())
    spec["checkpoint"] = settings["checkpoint"]
    direction = torch.stack(totals).mean(0).float()
    if method == "divergence" and (not direction.isfinite().all() or not direction.any()):
        raise ValueError("Degenerate first-divergence direction.")
    if path.exists():
        previous = torch.load(path, map_location="cpu", weights_only=True)
        if not torch.equal(previous["direction"], direction) or any(
            previous[k] != v for k, v in spec.items()
        ):
            raise ValueError(f"Saved direction differs from fitting pairs: {path}")
    else:
        save_tensor(path, dict(spec, direction=direction))
    print(path)
    return path
