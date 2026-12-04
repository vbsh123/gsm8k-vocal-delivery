"""Identify angry delivery across tasks using the first native DIFFA forward."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import torch

from v2.benchmarks import ifeval, multiarith
from v2.diffa import Diffa
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, write_json

PLAN = ROOT / "data/diffa_style_probe/plan.json"
OUT = ROOT / "outputs/diffa-angry-style-probe"
LAYERS = (0, 8, 16, 31)
TASKS = {"ifeval": ifeval, "multiarith": multiarith}
CONTROLS = ("neutral", "sad", "happy", "terrified")
RIDGE = 0.01


def files(plan):
    for task, questions in plan["tasks"].items():
        for q, recordings in questions.items():
            for style, (member, checksum) in recordings.items():
                yield task, q, style, member, checksum


def prepare(plan):
    # Phi can have extracted WAVs, the original Jenny archives, or both.
    freeze(OUT / "config.json", dict(protocol="spoken-angry-probe-v1", manifest=digest(PLAN),
           layers=list(LAYERS), ridge=RIDGE, train="ifeval", test="multiarith",
           budgets={t: b.BUDGET for t,b in TASKS.items()}, prompts={t: b.INSTRUCTION for t,b in TASKS.items()}))
    stage_recordings(plan, OUT / "audio")
    print("Verified 2,720 WAVs: 254 IFEval and 290 MultiArith questions, five styles each.", flush=True)


def stage_recordings(plan, destination):
    roots = [ROOT, ROOT.parent, ROOT / "outputs", Path.home()]
    extra = os.environ.get("DIFFA_STYLE_AUDIO_DIR")
    if extra:
        roots.insert(0, Path(extra))
    # Older Phi migrations used nested extraction directories and renamed archives.
    # Index once on a miss; WAV names recur across datasets, so always verify bytes.
    index = None
    opened = {}
    with ExitStack() as stack:
        for task, q, style, member, checksum in files(plan):
            path = destination / task / f"{q}-{style}.wav"
            if path.exists() and digest(path) == checksum:
                continue
            rel = Path(member)
            def read_sources(paths):
                for source in paths:
                    if not source.is_file():
                        continue
                    if source.suffix == ".zip":
                        if source not in opened:
                            opened[source] = stack.enter_context(ZipFile(source))
                        archive = opened[source]
                        if member not in archive.NameToInfo:
                            continue
                        raw = archive.read(member)
                    else:
                        raw = source.read_bytes()
                    if sha256(raw).hexdigest() == checksum:
                        return raw
                return None
            pattern = "jenny-terrified-math-ifeval.zip" if style == "terrified" else "jenny-six-datasets-audio-*.zip"
            direct = [base / item for base in roots for item in
                      (rel, rel.relative_to("outputs"), Path(task)/path.name, "diffa-style-probe-inputs.zip")]
            if extra and Path(extra).is_file():
                direct.insert(0, Path(extra))
            direct += [z for base in roots for z in sorted(base.glob(pattern))]
            raw = read_sources(direct)
            if raw is None:
                if index is None:
                    index = defaultdict(list)
                    names = {Path(m).name for _,_,_,m,_ in files(plan)}
                    names.update(f"{q1}-{s1}.wav" for _,q1,s1,_,_ in files(plan))
                    scan = [Path(extra)] if extra and Path(extra).is_dir() else []
                    if Path("/workspace").is_dir():
                        scan.append(Path("/workspace"))
                    for base in scan:
                        for directory, dirs, filenames in os.walk(base):
                            dirs[:] = [d for d in dirs if not d.startswith((".", "__pycache__"))]
                            for filename in filenames:
                                if filename in names:
                                    index[filename].append(Path(directory)/filename)
                                elif filename.endswith(".zip") and ("jenny" in filename.lower() or filename == "diffa-style-probe-inputs.zip"):
                                    index["archives"].append(Path(directory)/filename)
                raw = read_sources(index[rel.name] + index[path.name] + index["archives"])
            if raw is None:
                raise FileNotFoundError(f"Missing verified {member}. Put diffa-style-probe-inputs.zip in /workspace and rerun.")
            atomic_bytes(path, raw)



class FirstForwardComplete(Exception):
    pass


def first_forward(model, path, prompt):
    def stop(module, args, output):
        raise FirstForwardComplete
    with ExitStack() as hooks:
        traces = [hooks.enter_context(model.capture(layer)) for layer in LAYERS]
        # Registered after the L31 capture, so all four observations are available.
        hooks.enter_context(model.layers[LAYERS[-1]].register_forward_hook(stop))
        try:
            model.generate(path, prompt)
        except FirstForwardComplete:
            pass
        else:
            raise ValueError("First-forward capture did not fire.")
    if any(len(v) != 1 for v in traces):
        raise ValueError("Expected one semantic-position mean per layer.")
    states = torch.stack([v[0] for v in traces])
    if states.shape != (len(LAYERS), 4096) or not states.isfinite().all():
        raise ValueError("Invalid semantic captures.")
    return states


def state_file(task, q, style):
    return OUT / "states" / task / f"{q}-{style}.pt"


def save_tensor(path, value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    atomic_bytes(path, buffer.getvalue())


def capture(plan):
    pending = [(t,q,s) for t,q,s,_,_ in files(plan) if not state_file(t,q,s).is_file()]
    if not pending:
        return
    print(f"{len(pending)} first forwards pending. Waiting for shared GPU.", flush=True)
    with gpu(), torch.inference_mode():
        model = Diffa(ifeval.BUDGET, group="semantic")
        if model.checkpoint != plan["checkpoint"]:
            raise ValueError("Model revision differs from the historical fit.")
        for i,(t,q,s) in enumerate(pending, 1):
            model.budget = TASKS[t].BUDGET
            h = first_forward(model, OUT / "audio" / t / f"{q}-{s}.wav", TASKS[t].INSTRUCTION)
            save_tensor(state_file(t,q,s), h)
            if i == 1 or i % 10 == 0 or i == len(pending):
                print(f"{i}/{len(pending)} pending captures saved ({t} {q} {s}).", flush=True)


def load_states(plan, task):
    ids = sorted(plan["tasks"][task])
    return ids, torch.stack([torch.stack([torch.load(state_file(task,q,s), map_location="cpu",
        weights_only=True) for s in ("angry", *CONTROLS)]) for q in ids])


def fit_axes(states):
    # Input dimensions: question, style, layer, hidden coordinate.
    diff = states[:, :1] - states[:, 1:]
    layers = []
    for layer in range(states.shape[2]):
        d = diff[:, :, layer].double()
        x = d.flatten(0, 1)
        scale = x.square().sum(1).mean().sqrt()
        if scale <= 0:
            raise ValueError("No style contrast in the fitting set.")
        x = x / scale
        # Solve mean((w dot (angry - other) - 1)^2) + ridge * ||w||^2.
        gram = x @ x.T
        gram.diagonal().add_(RIDGE * len(x))
        pairwise = x.T @ torch.linalg.solve(gram, torch.ones_like(gram[:, 0]))
        axes = torch.stack([d[:,0].mean(0), d.mean((0,1)), pairwise])
        norms = axes.norm(dim=1, keepdim=True)
        if (norms <= 0).any() or not axes.isfinite().all():
            raise ValueError("Invalid fitting direction.")
        layers.append(axes / norms)
    return torch.stack(layers)


def metrics(scores):
    angry = scores[:, :1]
    others = scores[:, 1:]
    tied = (others == angry).sum(1)
    top = ((others <= angry).all(1).double() / (1 + tied)).mean()
    pair = ((angry > others).double() + 0.5 * (angry == others)).mean(0)
    return dict(top1=float(top), by_style=dict(zip(CONTROLS, pair.tolist(), strict=True)))


def contrast_alignment(states):
    # Estimate the two sides on different questions so they cannot share an angry recording.
    order = torch.randperm(len(states), generator=torch.Generator().manual_seed(42))
    blocks = []
    for half in order.tensor_split(2):
        means = states[half].double().mean(0)
        contrasts = means[:1] - means[1:]
        norms = contrasts.norm(dim=-1, keepdim=True)
        if (norms == 0).any():
            raise ValueError("A split has a zero style contrast.")
        blocks.append((contrasts / norms).transpose(0, 1))
    cos = blocks[0] @ blocks[1].transpose(1, 2)
    cos = (cos + cos.transpose(1, 2)) / 2
    return dict(controls=CONTROLS, layers=LAYERS, halves="seed 42; cross-half cosine, symmetric",
                cosines=cos.tolist())


def fit_source(plan):
    # Fit is frozen to disk before reading target activations.
    train_ids, train = load_states(plan, "ifeval")
    write_json(OUT / "ifeval-contrast-alignment.json", contrast_alignment(train))
    axes = fit_axes(train)
    save_tensor(OUT / "axes.pt", dict(axes=axes, layers=LAYERS, ids=train_ids, plan=digest(PLAN),
                methods=["angry-neutral", "angry-rest", "paired-ridge"]))
    return train_ids, train, axes


def evaluate_target(plan, axes):
    test_ids, test = load_states(plan, "multiarith")
    result, per_question = [], {}
    for j, layer in enumerate(LAYERS):
        for k, name in enumerate(("angry-neutral", "angry-rest", "paired-ridge")):
            scores = test[:,:,j].double() @ axes[j,k]
            row = dict(layer=layer, method=name, n=len(test_ids), **metrics(scores))
            result.append(row)
            per_question[f"L{layer}-{name}"] = dict(zip(test_ids, scores.tolist(), strict=True))
    write_json(OUT / "question-scores.json", dict(styles=["angry", *CONTROLS], scores=per_question))
    write_json(OUT / "summary.json", result)


def analyze(plan):
    _, train, axes = fit_source(plan)
    del train
    evaluate_target(plan, axes)


def summary(plan):
    for t in TASKS:
        n = sum(state_file(t,q,s).is_file() for q in plan["tasks"][t] for s in plan["styles"])
        print(f"{t}: {n}/{len(plan['tasks'][t])*5} first forwards saved.")
    path = OUT / "summary.json"
    if path.exists():
        print("MultiArith identification. Top-1 chance 20%; pairwise chance 50%.")
        for row in json.loads(path.read_text()):
            pairs = " ".join(f"{s} {p:.1%}" for s,p in row["by_style"].items())
            print(f"L{row['layer']:02} {row['method']:14} top-1 {row['top1']:.1%}; {pairs}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "summary"])
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    if args.action == "summary":
        summary(plan)
    else:
        if (ROOT.parent / ".hf_home/hub").is_dir():
            os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
        with lock(OUT / ".lock"):
            prepare(plan)
            if args.action == "run":
                capture(plan)
                torch.set_num_threads(min(4, torch.get_num_threads()))
                analyze(plan)
                summary(plan)
