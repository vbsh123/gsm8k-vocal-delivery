"""Finish spoken delivery and run Kimi L22 steering on DIFFA's 270/271 IFEval split."""
import argparse
from contextlib import nullcontext
import fcntl
from hashlib import sha256
import json
import os
import subprocess
import tarfile

import kimi_ifeval_refit as prior
from . import kimi_spoken_remaining as extra
from .benchmarks import ifeval
from .evaluation import paired_instructions
from .examples import canonical_split
from .experiment import row_id, save_tensor
from .kimi_written_ifeval import METRICS, STYLES_ALL
from .scoring import paired
from .utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/kimi-spoken-ifeval-541-L22"
ARCHIVE = ROOT.parent / "kimi-spoken-ifeval-541-L22.tar.gz"
MODULE = "v2.kimi_ifeval_541"
# Sorted fit/test IDs from the archived DIFFA-2 written IFEval split.json.
SPLIT_SHA = "1299ca650096c2881641001cf6e72a781887cca529d6a974215965a203606f0c"
read = prior.read


def split_ids(bank, original):
    canonical_split(OUT, dict(benchmark="ifeval", bank=bank))
    split = read(OUT / "split.json")
    fit, test = split["collection_ids"], split["test_ids"]
    payload = json.dumps([sorted(fit), sorted(test)]).encode()
    if (sha256(payload).hexdigest() != SPLIT_SHA or len(set(fit + test)) != 541
            or set(original["fit"]) != set(fit[:254]) or set(original["test"]) != set(test[:254])):
        raise ValueError("Incompatible DIFFA or historical Kimi partition")
    # Keep the original accumulation order for the first 254 pairs.
    return original["fit"] + fit[254:], original["test"] + test[254:]


def prepare():
    original, inputs, receipt = prior.prepare()
    plan = read(extra.OUT / "plan.json")
    bank = ifeval.examples(extra.OUT / "release")
    fit, test = split_ids(bank, original)
    if set(plan["bank"]) != set(fit[254:] + test[254:]) or plan["budget"] != 1024:
        raise ValueError("Wrong additional spoken prompts")
    for r in plan["records"]:
        inputs[r["question_id"], "", r["style"]] = dict(
            record=r, audio_sha256=plan["audio"][r["clip"]])
    for q in fit + test:
        for style in STYLES_ALL:
            r = inputs[q, "", style]["record"]
            if r["prompt"] != ifeval.INSTRUCTION:
                raise ValueError(f"Unexpected spoken instruction for {q}/{style}")
    spec = dict(original, fit=fit, test=test, refit254=receipt, extra=digest(extra.OUT / "plan.json"),
                layer=22, strength=1)
    freeze(OUT / "protocol.json", spec)
    return spec, inputs, digest(OUT / "protocol.json")


def original_sum(style, spec, inputs, layer=22):
    """Recover the exact sum, never multiply a rounded direction by its count."""
    import torch
    source = prior.OUT / "ifeval" / style
    load = prior.sweep.overnight.tensor
    partial, saved = load(source / "partial.pt"), load(source / "vectors.pt")
    ids = [row_id(inputs[q, "", "neutral"]["record"]) for q in spec["fit"][:254]]
    count, total = partial["count"], partial["total"]
    for state in (partial, saved):
        if (state["style"] != style or state["protocol"] != spec["refit254"]
                or state["ids"] != ids or state["count"] != count):
            raise ValueError(f"Incompatible 254-prompt checkpoint for {style}")
    if (not 0 < count <= 254 or total.dtype != torch.float64 or total.shape != (28, 3584)
            or not total.isfinite().all() or not torch.equal((total / count).float(), saved["vectors"])):
        raise ValueError(f"Invalid 254-prompt sum for {style}")
    return total[layer].clone(), count


def clip(q, style, inputs, new):
    root = extra.OUT if q in new else prior.spoken.RUNS / "ifeval"
    return prior.old.checked_input(root, inputs[q, "", style])


def direction(model, sampler, style, spec, inputs, token, *, out=None):
    import torch
    layer = spec.get("layer", 22)
    root = OUT if out is None else out
    if layer not in (22, 26) or (layer == 26 and root == OUT):
        raise ValueError("Use a separate directory for the L26 fit")
    total, count = original_sum(style, spec, inputs, layer)
    path = root / style / "direction.pt"
    metadata = dict(protocol=token, style=style, layer=layer, fit=spec["fit"], initial_count=count)
    for q in spec["fit"][254:]:
        pair = root / style / "fit" / (q + ".pt")
        if not pair.exists():
            clips = [clip(q, s, inputs, {q}) for s in ("neutral", style)]
            row, delta = prior.sweep.collect(model, sampler, clips)
            save_tensor(pair, dict(protocol=token, style=style, question=q, trace=row,
                                   delta=None if delta is None else delta[layer].clone()))
        data = prior.sweep.overnight.tensor(pair)
        if (data["protocol"], data["style"], data["question"]) != (token, style, q):
            raise ValueError(f"Incompatible fit pair {pair}")
        if data["delta"] is not None:
            if data["delta"].shape != total.shape or not data["delta"].isfinite().all():
                raise ValueError(f"Invalid contribution {pair}")
            total += data["delta"].double()
            count += 1
    vector = (total / count).float()
    if not vector.isfinite().all() or not vector.any():
        raise ValueError(f"Invalid L{layer} vector")
    metadata["count"] = count
    if path.exists():
        saved = prior.sweep.overnight.tensor(path)
        if not torch.equal(saved.pop("direction"), vector) or saved != metadata:
            raise ValueError(f"Saved vector differs for {style}")
    else:
        save_tensor(path, dict(metadata, direction=vector))
    print(style, "270 fitted,", count, "divergent")
    return vector


def answer_path(style, q):
    return OUT / style / "answers" / (q + ".json")


def stamp(style, token, *, out=None):
    root = OUT if out is None else out
    return dict(protocol=token, style=style, vector=None if style == "neutral" else
                digest(root / style / "direction.pt"))


def check_answer(path, q, expected):
    row = read(path)
    if (row["question_id"] != q or row["settings"] != expected
            or not isinstance(row["response"], str)):
        raise ValueError(f"Stale answer {path}")
    return row


def generate():
    spec, inputs, token = prepare()
    model = prior.sweep.fit.Kimi(1024)
    from kimia_infer.utils.sampler import KimiASampler
    if model.settings != spec["model"] or len(model.layers) != 28:
        raise ValueError("Kimi settings differ from the 254-prompt run")
    new = set(spec["test"][254:])
    for style in STYLES_ALL:
        if style != "neutral":
            vector = direction(model, KimiASampler, style, spec, inputs, token)
            vector = vector.to(next(model.layers[22].parameters()).device)
        settings = stamp(style, token)
        for i, q in enumerate(spec["test"], 1):
            path = answer_path(style, q)
            if path.exists():
                check_answer(path, q, settings)
                continue
            source = clip(q, "neutral", inputs, new)
            with (nullcontext() if style == "neutral" else
                  prior.sweep.intervention(model, ("all", 22, 1), vector)):
                answer = model.generate(*source)
            write_json(path, dict(question_id=q, settings=settings, **answer))
            print(style, i, "/ 271", q)
        if style != "neutral":
            subprocess.run([extra.GRADE, "-u", "-m", MODULE, "score", "--style", style], check=True)


def score(style, *, out=None):
    root = OUT if out is None else out
    spec = read(root / "protocol.json")
    token = digest(root / "protocol.json")
    release = extra.OUT / "release"
    bank = ifeval.examples(release)
    rows = []
    for label in ("neutral", style):
        settings = stamp(label, token, out=root)
        rows.extend(check_answer(root / label / "answers" / (q + ".json"), q, settings)
                    for q in spec["test"])
    scores = ifeval.score(release, bank, rows)
    n = len(spec["test"])
    pairs = list(zip(scores[:n], scores[n:], strict=True))
    results = {}
    for name in METRICS:
        values = [(a[name], b[name]) for a, b in pairs]
        results[name] = paired(values) if name.endswith("_prompt") else paired_instructions(values)
    write_json(root / style / "paired.json", dict(settings=settings, results=results,
               scores={q: dict(neutral=a, edited=b) for q, (a,b) in zip(spec["test"], pairs, strict=True)}))
    if root == OUT:
        summary()


def summary():
    extra.summary(extra.OUT, extra.ARCHIVE, "Spoken delivery remaining", 33)
    print("Spoken Kimi L22 +1, 270 fit / 271 evaluation, seed 42")
    for style in STYLES_ALL:
        path = OUT / style
        result = path / "paired.json"
        if not result.exists():
            print(style, len(list((path / "answers").glob("*.json"))), "/ 271 generated")
            continue
        for name, r in read(result)["results"].items():
            n = r.get("instructions", r["pairs"])
            p = r.get("mcnemar_exact_p", r.get("paired_swap_p"))
            print(f'{style} {name} {r["baseline_correct"]/n:.2%} -> {r["steered_correct"]/n:.2%} '
                  f'({r["gain_pp"]:+.2f} pp, p={p:.5g})')
    print(OUT / "run.log")
    if ARCHIVE.exists():
        print("Download", ARCHIVE)


def worker():
    # If the separate 33-prompt job is already running, let it finish first.
    with lock(extra.OUT / "worker.lock", wait=True):
        import nltk
        plan = extra.prepare()
        ifeval.official_scorer(extra.OUT / "release")
        try:
            nltk.word_tokenize("Test.")
        except LookupError:
            nltk.download("punkt_tab", download_dir=str(extra.OUT / "nltk"), raise_on_error=True)
            nltk.word_tokenize("Test.")
        print("Completing spoken delivery on the 33 additional prompts")
        subprocess.run([extra.KIMI, "-u", "-m", "v2.kimi_spoken_remaining", "generate"], check=True)
        extra.score(plan, extra.OUT, extra.ARCHIVE)
    print("Waiting for Kimi steering queue")
    subprocess.run([extra.KIMI, "-u", "-m", MODULE, "generate"], check=True)
    tmp = ARCHIVE.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        for name in ("protocol.json", "split.json", *STYLES_ALL):
            tar.add(OUT / name, arcname=name)
        for name in ("plan.json", "model.json", "scores.jsonl", "summary.json"):
            tar.add(extra.OUT / name, arcname="delivery33/" + name)
    tmp.replace(ARCHIVE)
    summary()


def start():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "worker.lock").open("a") as lease, (OUT / "run.log").open("a") as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already queued.", OUT / "run.log")
            return
        if ARCHIVE.exists():
            summary()
            return
        for p in (extra.SOURCE, extra.GRADE, extra.KIMI, prior.OUT / "protocol.json",
                  *(prior.OUT / "ifeval" / s / f for s in prior.STYLES for f in ("partial.pt","vectors.pt"))):
            if not p.is_file():
                raise SystemExit(f"Missing {p}")
        env = dict(os.environ, HF_HOME=str(ROOT.parent / ".hf_home"), HF_HUB_DISABLE_XET="1")
        env.pop("TRANSFORMERS_CACHE", None)
        env["NLTK_DATA"] = os.pathsep.join([str(ROOT/"outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk"),
                                            str(extra.OUT/"nltk"), env.get("NLTK_DATA","")])
        proc = subprocess.Popen([extra.GRADE, "-u", "-m", MODULE, "worker"], cwd=ROOT, env=env,
                                pass_fds=(lease.fileno(),), start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("Queued spoken Kimi IFEval PID", proc.pid, OUT / "run.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("start", "summary", "worker", "generate", "score"))
    p.add_argument("--style", choices=prior.STYLES)
    args = p.parse_args()
    if args.action == "generate":
        import torch
        with lock(extra.LEASE, wait=True), gpu(), torch.inference_mode():
            generate()
    elif args.action == "score":
        if not args.style:
            p.error("score requires --style")
        score(args.style)
    else:
        {"start": start, "summary": summary, "worker": worker}[args.action]()
