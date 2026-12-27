"""Compare L18 and L31 on matched DIFFA-2 written transfer examples."""

import argparse
import gzip
import json
import random
import re
import unicodedata
from math import comb
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from .experiment import row_id
from .experiment import save_tensor as save
from .utils import ROOT as REPO
from .utils import digest, freeze, gpu, lock, write_json

ROOT = REPO / "outputs/diffa-l18-pilot"
MIX = REPO.parent / "diffa-mix"
OLD = MIX / "outputs/diffa-mix-1024"
LAYERS = (18, 31)
CASES = {"math500": "ifeval", "mathif": "tracking3", "temporal": "tracking3", "gsm8k": "tracking3"}
N = 25


def read(path):
    return json.loads(path.read_text())


def prepare():
    """Rebuild the split on the composition host using its verified carriers and controls."""
    from diffa_ifeval_pilots import REFERENCE, carriers

    from .benchmarks import gsm8k_full, math500, mathif, temporal_sequences
    from .benchmarks import tracking_shuffled_objects_three_objects as tracking
    from .benchmarks.written import half_split

    packet = read(OLD / "inputs.json")
    if packet["version"] != 1 or packet["settings"]["budget"] != 1024:
        raise ValueError("Unexpected DIFFA mix protocol")
    for name, sha in packet["files"].items():
        if digest((MIX if name.startswith("outputs/") else REPO) / name) != sha:
            raise ValueError(f"Wrong mix file {name}")
    with gzip.open(REFERENCE, "rt") as f:
        ref = json.load(f)
    paths = carriers()
    audio = {s: paths[s] for s in ("neutral", "angry")}
    release = ROOT / "release"
    sources = {}
    for name, module in [
        ("math500", math500),
        ("temporal", temporal_sequences),
        ("gsm8k", gsm8k_full),
        ("mathif", mathif),
    ]:
        if name == "mathif":
            bank = module.examples(OLD / "release/mathif")
            ids = ref[name]["split"]["collection_ids"]
            if len(set(ids)) != 210 or set(ids) & set(ref[name]["split"]["test_ids"]):
                raise ValueError("Wrong MathIF fitting split")
        else:
            bank = module.examples(release / module.__name__.split(".")[-1])
            ids, _ = half_split(bank)
        sources[name] = {"budget": module.BUDGET, "fit": [[q, module.prompts(bank[q])[""]] for q in ids]}
    sources["mathif"]["original31"] = packet["tasks"]["mathif"]["vectors"]["angry"]["values"]

    data = packet["tasks"]["ifeval"]
    test = ref["ifeval"]["split"]["test_ids"]
    if (
        ref["ifeval"]["checkpoint"] != packet["settings"]["checkpoint"]
        or len(set(test)) != 271
        or [r["question_id"] for r in data["rows"]] != test
    ):
        raise ValueError("Wrong IFEval split or checkpoint")
    items = []
    for i in random.Random(42).sample(range(len(test)), N):
        q = test[i]
        r = data["rows"][i]
        control = data["controls"]["neutral"][i]
        if (
            r["style"] != "neutral"
            or r["prompt"] != data["bank"][q]["prompt"]
            or control != ref["ifeval"]["scores"][row_id(r)]
        ):
            raise ValueError("Wrong IFEval control")
        items.append({"question_id": q, "prompt": r["prompt"], "doc": data["bank"][q], "neutral": control})
    bank = tracking.examples(release / tracking.TASK)
    choices = []
    for q in random.Random(42).sample(half_split(bank)[1], N):
        item = bank[q]
        choices.append(
            {
                "question_id": q,
                "prompt": tracking.prompts(item)[""],
                "doc": {"input": item["question"], "target": item["answer"]},
            }
        )
    targets = {
        "ifeval": {"budget": 1024, "examples": items},
        "tracking3": {"budget": 512, "examples": choices},
    }
    plan = {
        "settings": packet["settings"],
        "sources": sources,
        "targets": targets,
        "audio": {k: digest(p) for k, p in audio.items()},
    }
    freeze(ROOT / "plan.json", plan)
    print(
        "Verified recordings, 25 saved IFEval controls and seed-42 splits. Tracking 3 shares 25 new neutral controls."
    )
    return plan, audio


# Portable equivalent of the BBH-CoT zero-shot Tracking 3 filters for the mix
# environment, which has no lm_eval installation. Only three choices are valid.
def clean(s):
    return "".join(x for x in s.lower() if not unicodedata.category(x).startswith("P"))


def tracking(doc, text):
    gold = doc["target"]
    strict = re.search(r"(?:The answer is |the answer is |The answer: |The final answer: )(.*)(?=.)", text)
    result = strict[1].strip() if strict else ""
    for regex in (r"\.$", ",", r"\\", "\n", '"'):
        result = re.sub(regex, "", result)
    matches = re.findall(r"\([A-Z]\)", text)
    if not matches:
        options = re.findall(r"\([A-Z]\)([^\n^(]*)", doc["input"])
        mapping = {clean(x.strip()): "(" + chr(65 + i) + ")" for i, x in enumerate(options)}
        choices = "|".join(sorted(map(re.escape, mapping), key=len, reverse=True))
        matches = [mapping[m] for m in re.findall(choices, clean(text)) if m]
        if not matches:
            matches = ["(" + x + ")" for x in re.findall(r":\s*([ABC])", text)]
    return {
        "strict-match": result.lower() == gold.lower(),
        "flexible-extract": bool(matches and matches[-1] == gold),
    }


def score(target, samples, responses):
    if target == "tracking3":
        return [tracking(x["doc"], r) for x, r in zip(samples, responses, strict=True)]
    assert target == "ifeval"
    from v2.benchmarks import ifeval

    return ifeval.score(
        OLD / "release/ifeval",
        {x["question_id"]: x["doc"] for x in samples},
        [{"question_id": x["question_id"], "response": r} for x, r in zip(samples, responses, strict=True)],
    )


def fit(src, model, decoder, plan, audio):
    import torch

    from v2.divergence import diffa_pair

    spec = plan["sources"][src]
    model.budget = spec["budget"]
    data = spec["fit"]
    changes = []
    for i, (qid, prompt) in enumerate(data, 1):
        path = ROOT / src / "pairs" / f"{i}.pt"
        if not path.exists():
            event = diffa_pair(model, decoder, audio, prompt, "angry", LAYERS)
            save(path, dict(question_id=qid, **event))
        event = torch.load(path, map_location="cpu", weights_only=True)
        if event["question_id"] != qid:
            raise ValueError("Pair id mismatch")
        if event["delta"] is not None:
            v = event["delta"]
            if v.shape != (len(LAYERS), 4096) or not v.isfinite().all():
                raise ValueError("Invalid paired contrast")
            changes.append(v.double())
        if i % 25 == 0 or i == len(data):
            print(f"{src} fit {i}/{len(data)}, {len(changes)} divergent")
    if not changes:
        raise ValueError("No divergent pairs for " + src)
    directions = torch.stack(changes).mean(0).float().unbind(0)
    if any(v.norm() == 0 for v in directions):
        raise ValueError("Zero direction")
    info = {"divergent": len(changes), "fit": len(data), "norms": [v.norm().item() for v in directions]}
    if "original31" in spec:
        ref = torch.tensor(spec["original31"])
        info["cosine_original31"] = torch.cosine_similarity(ref, directions[1], dim=0).item()
        info["relative_error31"] = ((directions[1] - ref).norm() / ref.norm()).item()
        print(src, info)
        if info["cosine_original31"] < 0.99 or info["relative_error31"] > 0.1:
            raise RuntimeError("L31 mismatch, inspect the logged cosine and relative error")
    freeze(ROOT / src / "fit.json", info)
    result = dict(zip(LAYERS, directions))
    save(ROOT / src / "vectors.pt", result)
    return result


def paired(a, b):
    wins = sum(y and not x for x, y in zip(a, b, strict=True))
    losses = sum(x and not y for x, y in zip(a, b, strict=True))
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return {"gain_pp": 100 * (wins - losses) / len(a), "wins": wins, "losses": losses, "p": p}


def report(src, plan):
    path = ROOT / src / "report.json"
    if not path.exists():
        fits = len(list((ROOT / src / "pairs").glob("*.pt")))
        count = len(list((ROOT / src / "answers").glob("*.json")))
        print(
            f"{src} -> {CASES[src]} fit {fits}/{len(plan['sources'][src]['fit'])}, answers {count}/{N * len(LAYERS)}"
        )
        return
    for metric, row in read(path)["metrics"].items():
        print(
            f"{src} -> {CASES[src]} {metric}", " / ".join(f"{k} {v:.1f}%" for k, v in row["rates"].items())
        )
        for name, d in row["pairs"].items():
            print(
                f"  {name} {d['gain_pp']:+.2f} pp, {d['wins']}/{d['losses']} rescued/broken, p={d['p']:.4g}"
            )


def apply(src, model, vectors, plan, audio):
    target = CASES[src]
    data = plan["targets"][target]
    model.budget = data["budget"]
    xs = data["examples"]
    rows = []
    for i, x in enumerate(xs, 1):
        if "neutral" in x:
            neutral = {"metrics": x["neutral"]}
        else:
            path = ROOT / "neutral" / target / f"{i}.json"
            if not path.exists():
                result = model.generate(audio["neutral"], x["prompt"])
                metrics = score(target, [x], [result["response"]])[0]
                write_json(path, dict(question_id=x["question_id"], metrics=metrics, **result))
            neutral = read(path)
            if neutral["question_id"] != x["question_id"]:
                raise ValueError("Neutral control id mismatch")
        row = {"question_id": x["question_id"], "prompt": x["prompt"], "neutral": neutral}
        for l in LAYERS:
            path = ROOT / src / "answers" / f"{i}-L{l}.json"
            if not path.exists():
                with model.steer(l, vectors[l], 1.0):
                    result = model.generate(audio["neutral"], x["prompt"])
                write_json(path, dict(question_id=x["question_id"], layer=l, **result))
            entry = read(path)
            if entry["question_id"] != x["question_id"] or entry["layer"] != l:
                raise ValueError("Answer id mismatch")
            row[f"L{l}"] = entry
        rows.append(row)
        print(f"{src} -> {target} {i}/{len(xs)} paired")
    for label in ("L18", "L31"):
        metrics = score(target, xs, [r[label]["response"] for r in rows])
        for row, m in zip(rows, metrics, strict=True):
            row[label]["metrics"] = m
    stats = {}
    for key in (
        ("strict_prompt", "loose_prompt") if target == "ifeval" else ("flexible-extract", "strict-match")
    ):
        vals = {k: [r[k]["metrics"][key] for r in rows] for k in ("neutral", "L18", "L31")}
        stats[key] = {
            "rates": {k: 100 * mean(v) for k, v in vals.items()},
            "pairs": {
                f"{a} vs {b}": paired(vals[b], vals[a])
                for a, b in [("L18", "neutral"), ("L31", "neutral"), ("L18", "L31")]
            },
        }
    write_json(
        ROOT / src / "report.json",
        {"source": src, "target": target, "n": len(xs), "metrics": stats, "examples": rows},
    )
    report(src, plan)


def geometry():
    import torch

    vs = {
        s: torch.load(ROOT / s / "vectors.pt", map_location="cpu", weights_only=True)
        for s in CASES
        if (ROOT / s / "vectors.pt").exists()
    }
    out = []
    for i, s in enumerate(vs):
        for t in list(vs)[:i]:
            out.append(
                dict(
                    first=t,
                    second=s,
                    **{f"L{l}": torch.cosine_similarity(vs[s][l], vs[t][l], dim=0).item() for l in LAYERS},
                )
            )
    write_json(ROOT / "cosines.json", out)


def run():
    import torch
    from src.fast_dllm import diffa_generate as decoder

    from v2.diffa import Diffa

    with lock(ROOT / "pilot.lock"):
        plan, audio = prepare()
        files = [Path(__file__), REPO / "v2/divergence.py", REPO / "v2/diffa.py", ROOT / "plan.json"]
        freeze(
            ROOT / "protocol.json",
            {
                "seed": 42,
                "style": "angry",
                "strength": 1,
                "layers": list(LAYERS),
                "cases": CASES,
                "files": {str(p.relative_to(REPO)): digest(p) for p in files},
            },
        )
        pending = [s for s in CASES if not (ROOT / s / "report.json").exists()]
        if pending:
            print("Waiting for GPU")
            with (
                lock(OLD / "worker.lock", wait=True),
                gpu(),
                lock(MIX / "outputs/jenny-task-vectors.lock", wait=True),
                torch.inference_mode(),
            ):
                with patch("v2.diffa.model_revisions", return_value=plan["settings"]["checkpoint"]):
                    model = Diffa(1024, "answer")
                if model.settings != plan["settings"]:
                    raise ValueError("Unexpected DIFFA settings")
                for src in pending:
                    directions = fit(src, model, decoder, plan, audio)
                    geometry()
                    apply(src, model, directions, plan, audio)
        print("All four layer comparisons complete.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "summary", "check"])
    arg = p.parse_args()
    print("DIFFA-2 written Angry +1, seed 42. Matched 25 per case, exploratory exact McNemar, unadjusted.")
    if arg.mode == "summary":
        if not (ROOT / "plan.json").exists():
            raise SystemExit("No layer pilot prepared yet.")
        plan = read(ROOT / "plan.json")
        for src in CASES:
            report(src, plan)
        if (ROOT / "cosines.json").exists():
            for row in read(ROOT / "cosines.json"):
                print(row)
    elif arg.mode == "check":
        prepare()
    else:
        run()
