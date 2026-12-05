"""The three model operations: generate natural answers, fit a direction, apply it."""

import json
from collections import defaultdict
from contextlib import nullcontext
from hashlib import sha256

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


def generate(run, plan, *, vector=None, strength=1.0, schedule="all", target_ids=None):
    import torch

    checksum = digest(run / "plan.json")
    records = plan["records"]
    folder = run / "natural"
    group, head = "answer", None
    if vector is not None:
        fit = torch.load(vector, map_location="cpu", weights_only=True)
        source = fit["benchmark"]
        if target_ids is None:
            if fit["plan_sha256"] != checksum:
                raise ValueError("For cross-benchmark steering, specify the target --transfer-split.")
            test = set(fit["test_ids"])
        else:
            if source == plan["benchmark"] or fit["model"] != plan["model"]:
                raise ValueError("Transfer requires different benchmarks and the same model.")
            test = set(target_ids)
        group, head = fit["group"], fit["head"]
        if group == "audio" and schedule != "all":
            raise ValueError("Audio positions can only be steered during prefill on Kimi.")
        records = [r for r in records if r["question_id"] in test and r["style"] == "neutral"]
        prefix = "" if target_ids is None else f"from-{source}-"
        folder = run / "steered" / f"{prefix}{vector.parent.name}-{schedule}-x{strength:g}"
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
            ),
        )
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
                    else model.steer(fit["layer"], fit["direction"], strength)
                )
                with intervention:
                    answer = model.generate(path, record["prompt"])
                write_json(
                    target, dict(record=record, plan_sha256=checksum, audio_sha256=audio_hash, **answer)
                )
                complete += 1
                print(f"{complete}/{len(records)} {record['question_id']} {record['style']}", flush=True)
    print(f"{len(records)} responses in {folder}.")


def collect(run, plan, fit_ids, test_ids, emotion, layer, group, head):
    import torch

    if emotion == "neutral" or emotion not in plan["styles"]:
        raise ValueError("Choose a prepared non-neutral style for the emotion-minus-neutral direction.")
    folder = run / "vectors" / f"{emotion}-L{layer}-{group}"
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
                differences = []
                for order in orders:
                    traces = []
                    for style in ("neutral", emotion):
                        with model.capture(layer) as trace:
                            model.generate(files[order, style], pairs[order, style]["prompt"])
                        traces.append(trace)
                    differences.append(model.difference(*traces).double())
                delta = torch.stack(differences).mean(0)
                if not torch.isfinite(delta).all():
                    raise ValueError(f"Non-finite direction on {qid}")
                pair = dict(question_id=qid, audio_sha256=hashes, delta=delta)
                save_tensor(checkpoint, pair)
                print(f"{i + 1}/{len(fit_ids)} fitting requests", flush=True)
            totals.append(pair["delta"])
    path = folder / "direction.pt"
    settings = json.loads((run / "model.json").read_text())
    spec["checkpoint"] = settings["checkpoint"]
    direction = torch.stack(totals).mean(0).float()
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
