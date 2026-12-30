"""Map benchmark items to exact written prompts, Azure requests, and paired conditions."""

import json
from hashlib import sha256

from .azure import azure_ssml
from .cohort import natural_records
from .benchmarks.written import SIZES, half_split
from .utils import ROOT, digest, freeze, read_rows, unique

CARRIER = "Complete the task provided in the text."


def prepare(benchmark, name, args):
    if name in SIZES and (args.placement != "flipped" or args.model != "diffa"):
        raise ValueError("The written reasoning protocols use --model diffa --placement flipped.")
    if args.bank is None:
        bank = (
            benchmark.examples(args.run / "release", args.objects)
            if name == "bbh"
            else benchmark.examples(args.run / "release")
        )
    elif args.bank.suffix == ".jsonl":
        bank = unique(read_rows(args.bank), lambda r: r["question_id"])
    else:
        supplied = json.loads(args.bank.read_text())
        bank = supplied.get("bank", supplied)
    if not isinstance(bank, dict) or not bank:
        raise ValueError("Expected a nonempty question bank indexed by question ID.")
    if name == "bbh":
        task = f"logical_deduction_{args.objects}_objects"
        for qid, item in bank.items():
            if "source_task" not in item:
                if not qid.startswith(f"bbh_logical_{args.objects}_"):
                    raise ValueError("A custom BBH bank must identify its source_task.")
                item["source_task"] = task
    if name == "ifeval" and args.placement == "spoken" and not args.bank and not args.ids:
        split = json.loads((ROOT / "configs/ifeval-spoken508-split.json").read_text())
        cohort = set(split["collection_ids"] + split["test_ids"])
        if len(cohort) != 508 or not cohort <= bank.keys():
            raise ValueError("The frozen spoken IFEval cohort differs from the release.")
        bank = {q: item for q, item in bank.items() if q in cohort}
    if args.ids:
        ids = json.loads(args.ids.read_text())
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
            raise ValueError("--ids expects a JSON list of distinct question IDs.")
        bank = {qid: bank[qid] for qid in ids}
    if args.limit is not None:
        if not 1 <= args.limit <= len(bank):
            raise ValueError("--limit must be between 1 and the bank size.")
        bank = dict(list(bank.items())[: args.limit])

    instruction = args.instruction or (
        benchmark.instruction(args.objects) if name == "bbh" else benchmark.INSTRUCTION
    )
    if args.placement == "spoken" and not instruction:
        raise ValueError("Supply the written --instruction used for this benchmark.")
    if len(set(args.styles)) != len(args.styles):
        raise ValueError("Use distinct delivery styles.")
    if "neutral" not in args.styles and not getattr(args, "unpaired", False):
        raise ValueError("Use distinct styles including neutral for paired comparisons.")
    if not 0.01 <= args.intensity <= 2:
        raise ValueError("Azure intensity must be between 0.01 and 2.")
    budget = benchmark.BUDGET if args.budget is None else args.budget
    if budget <= 0 or (args.model == "diffa" and (budget % 32 or 128 % (budget // 32))):
        raise ValueError("Invalid token budget for the selected decoder.")
    if args.placement == "flipped" and args.instruction:
        raise ValueError("For flipped runs, use --carrier to set the spoken instruction.")
    requests, records = {}, []
    for qid, item in bank.items():
        for order, task in benchmark.prompts(item).items():
            written, spoken = (instruction, task) if args.placement == "spoken" else (task, args.carrier)
            for style in args.styles:
                ssml = azure_ssml(spoken, style, args.voice, args.intensity)
                audio_id = (f"{qid}/{order}" if order else qid) if args.placement == "spoken" else None
                clip = sha256(json.dumps([audio_id, ssml]).encode()).hexdigest()
                requests[clip] = dict(text=spoken, style=style, ssml=ssml, audio_id=audio_id)
                records.append(dict(question_id=qid, order=order, style=style, prompt=written, clip=clip))
    provenance = {
        field: getattr(benchmark, field)
        for field in ("REVISION", "REV", "CODE_REV", "DATA_REV", "HF_REV", "SOURCE_REVISION")
        if hasattr(benchmark, field)
    }
    if args.bank:
        provenance["supplied_bank_sha256"] = digest(args.bank)
    plan = dict(
        version=1,
        benchmark=name,
        model=args.model,
        placement=args.placement,
        seed=42,
        budget=budget,
        voice=args.voice,
        intensity=args.intensity,
        rate_offset=0,
        styles=args.styles,
        provenance=provenance,
        bank=bank,
        requests=requests,
        records=records,
    )
    if name in SIZES:
        fit, test = half_split(bank)
        if not args.bank and not args.ids and args.limit is None and len(bank) != SIZES[name]:
            raise ValueError(f"Unexpected paper cohort size for {name}.")
        plan["reasoning_split"] = dict(collection_ids=fit, test_ids=test)
        if getattr(args, "full_delivery", False):
            # Prompts were built from questions only. Retain references for natural scoring.
            plan["full_delivery"] = True
        else:
            for q in fit:
                bank[q].pop("answer", None)
    if getattr(args, "kimi_audio_first", False):
        if args.model != "kimi":
            raise ValueError("Audio-first order is an option for Kimi only.")
        plan["kimi_audio_first"] = True
    freeze(args.run / "plan.json", plan)
    natural = len(natural_records(plan))
    print(f"{len(bank)} questions, {len(requests)} distinct WAVs, {natural} natural responses planned.")


def split_ids(path, bank, name):
    split = json.loads(path.read_text())
    fit, test = split["collection_ids"], split["test_ids"]
    if (
        not fit
        or not test
        or len(set(fit + test)) != len(fit) + len(test)
        or not set(fit + test) <= bank.keys()
    ):
        raise ValueError(
            "Expected disjoint, nonempty collection_ids and test_ids from the prepared bank."
        )
    if name == "mathif":
        text = lambda q: " ".join(bank[q]["question"].split())
        if set(map(text, fit)) & set(map(text, test)):
            raise ValueError("MathIF split leaks repeated question text across fit and test.")
    return fit, test


def canonical_split(run, plan, *, paper=False):
    """Recover the published steering cohorts from question IDs, before any model work."""
    import random

    bank, name = plan["bank"], plan["benchmark"]
    extra = {}
    if "reasoning_split" in plan:
        freeze(run / "split.json", plan["reasoning_split"])
        print(f"Saved written reasoning split in {run / 'split.json'}")
        return
    if name == "ifeval":
        original = json.loads((ROOT / "configs/ifeval-spoken508-split.json").read_text())
        fit, test = original["collection_ids"], original["test_ids"]
        extras = sorted(bank.keys() - set(fit + test))
        if len(bank) not in (508, 541) or not set(fit + test) <= bank.keys():
            raise ValueError("For a custom cohort, pass its split directly to collect.")
        random.Random(42).shuffle(extras)
        half = len(extras) // 2
        fit, test = fit + extras[:half], test + extras[half:]
        if paper and plan["model"] == "kimi" and plan["placement"] == "spoken":
            pool = sorted(fit)
            dev = set(random.Random(42).sample(pool, 64))
            fit, test = [q for q in pool if q not in dev], sorted(test)
            extra["dev_ids"] = sorted(dev)
    elif name == "pbif" and len(bank) == 198:
        ids = sorted(bank)
        random.Random(42).shuffle(ids)
        fit, test = ids[:99], ids[99:]
    elif (name, len(bank)) in [("ifbench", 300), ("mathif", 420)]:
        fit, test = task_split(name, bank)
    else:
        raise ValueError("Use the original split JSON with collect --split for this cohort.")
    path = run / "split.json"
    freeze(path, dict(collection_ids=fit, test_ids=test, **extra))
    print(f"{len(fit)} fit, {len(test)} held out: {path}")


def task_split(task, bank):
    import random
    from collections import defaultdict

    rng = random.Random(42)
    if task == "ifbench":
        ids = sorted(bank)
        rng.shuffle(ids)
        return ids[: len(ids) // 2], ids[len(ids) // 2 :]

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
    if {" ".join(bank[q]["question"].split()) for q in fit} & {
        " ".join(bank[q]["question"].split()) for q in test
    }:
        raise ValueError("MathIF question overlaps fit and test across sources")
    return fit, test
