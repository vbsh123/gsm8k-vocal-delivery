"""Spoken Qwen IFEval, neutral inputs steered away from terrified, one layer and group per arm."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import qwen_ifeval as natural
import qwen_omni_text as qwen
from v2.benchmarks import ifeval
from v2.experiment import save_tensor
from v2.utils import ROOT, digest, freeze, gpu, lock, read_rows, write_json

SOURCE = natural.OUT / "spoken"
OUT = ROOT / "outputs/qwen-spoken-ifeval-1k-away-terrified"
GROUPS = ("answer", "audio")
LAYERS = tuple(range(28))
STRENGTH = -1
SCORER = ROOT / ".venv-diffa/bin/python"


def read(path):
    return json.loads(path.read_text())


def split(ids):
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError("Expected 200 distinct natural spoken IFEval questions")
    shuffled = sorted(ids)
    random.Random(42).shuffle(shuffled)
    return shuffled[:100], shuffled[100:]


def prepare():
    natural.prepare(natural.OUT)
    source = read(SOURCE / "plan.json")
    clips = natural.verified_audio(SOURCE, source, natural.SPOKEN)
    fit, test = split(source["bank"])
    checksum = digest(SOURCE / "plan.json")
    expected = {(r["question_id"], r["style"]): r for r in source["records"] if r["style"] in ("neutral", "terrified")}
    controls = {}
    scores_path = SOURCE / "natural/scores.jsonl"
    for row in read_rows(scores_path):
        r = row["record"]
        if r["style"] not in ("neutral", "terrified"):
            continue
        key = r["question_id"], r["style"]
        if (key in controls or expected.get(key) != r or row["plan_sha256"] != checksum
                or row["audio_sha256"] != clips[r["clip"]][1]):
            raise ValueError(f"Incompatible natural control {key}")
        controls[key] = row
    if set(controls) != set(expected):
        raise ValueError("Spoken neutral and terrified controls are incomplete")
    plan = dict(version=1, fit=fit, test=test, vector="terrified-minus-neutral", start="neutral",
                layers=list(LAYERS), groups=list(GROUPS), strength=STRENGTH, budget=natural.BUDGET,
                source_plan=checksum, model=digest(SOURCE / "model.json"), scores=digest(scores_path))
    freeze(OUT / "protocol.json", plan)
    return plan, clips, controls


def audio_mask(model, inputs):
    mask = inputs.input_ids == model.config.thinker_config.audio_token_index
    if mask.shape[0] != 1 or not mask.any() or mask[0, -1]:
        raise ValueError("Expected audio slots preceding the answer prediction position")
    return mask


def check_shape(hidden, mask, first):
    expected = mask.shape if first else (1, 1)
    if hidden.shape[:2] != expected:
        raise ValueError(f"Unexpected decoder positions: {hidden.shape[:2]} vs {expected}")


def capture(model, processor, inputs, layers, *, budget=natural.BUDGET):
    import torch
    mask = audio_mask(model, inputs)
    counts = [0] * len(layers)
    audio = {}
    answer = {}

    def hook(index):
        def observe(module, args, outputs):
            h = outputs[0]
            first = counts[index] == 0
            check_shape(h, mask, first)
            state = h[0, -1].detach().float()
            if first:
                audio[index] = h[mask].detach().float().mean(0)
                answer[index] = state.clone()
            else:
                answer[index].add_(state)
            counts[index] += 1
        return observe

    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            stack.callback(layer.register_forward_hook(hook(i)).remove)
        text, tokens = qwen.generate_prepared(model, processor, inputs, budget)
    if tokens < 1 or any(c != tokens for c in counts):
        raise ValueError("Decoder hook count differs from generated tokens")
    return text, dict(answer=torch.stack([answer[i]/tokens for i in range(len(layers))]).cpu(),
                      audio=torch.stack([audio[i] for i in range(len(layers))]).cpu())


@contextmanager
def edit(layer, group, vector, mask, strength=STRENGTH):
    first = True
    def apply(module, args, outputs):
        nonlocal first
        hidden = outputs[0]
        check_shape(hidden, mask, first)
        prefill, first = first, False
        if group == "audio" and not prefill:
            return
        h = hidden.clone()
        if group == "audio":
            h[mask] += strength * vector.to(h)
        elif group == "answer":
            h[:, -1] += strength * vector.to(h)
        else:
            raise ValueError(group)
        return (h, *outputs[1:])
    handle = layer.register_forward_hook(apply)
    try:
        yield
    finally:
        handle.remove()


def fitted(model, processor, layers, plan, controls, make_inputs):
    import torch
    totals = {}
    receipt = digest(OUT / "protocol.json")
    for i, q in enumerate(plan["fit"], 1):
        path = OUT / "pairs" / f"{q}.pt"
        if not path.is_file():
            means = {}
            for style in ("neutral", "terrified"):
                text, means[style] = capture(model, processor, make_inputs(q, style), layers)
                if text != controls[q,style]["response"]:
                    raise ValueError(f"Natural replay mismatch: {q}/{style}")
            save_tensor(path, dict(q=q, protocol=receipt, **{
                g: means["terrified"][g] - means["neutral"][g] for g in GROUPS}))
            print(f"Fit {i}/100 paired questions: {q}", flush=True)
        pair = torch.load(path, map_location="cpu", weights_only=True)
        for group in GROUPS:
            v = pair[group]
            if (pair["q"] != q or pair["protocol"] != receipt or not v.isfinite().all()
                    or v.shape != (len(layers), model.thinker.config.text_config.hidden_size)):
                raise ValueError(f"Invalid cached fit pair {path}")
            totals[group] = totals.get(group, 0) + v.double()
    vectors = {g: (v / len(plan["fit"])).float() for g,v in totals.items()}
    path = OUT / "vectors.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if any(not torch.equal(v, saved[g]) for g,v in vectors.items()):
            raise ValueError("Frozen vectors differ from the fitted pairs")
    else:
        save_tensor(path, vectors)
    return vectors


def run():
    import torch
    plan, clips, controls = prepare()
    receipt = digest(OUT / "protocol.json")
    if all((OUT / "answers" / f"{group}-L{layer:02}" / f"{q}.json").is_file()
           for q in plan["test"] for group in GROUPS for layer in LAYERS):
        return
    with gpu(), torch.inference_mode():
        if ROOT.parent == Path("/workspace"):
            from run_queues.qwen_after_kimi import HUB, disk_target, release_kimi_weights
            from run_queues.kimi_phi_space import wait_for_space
            needed = disk_target(HUB, True)
            release_kimi_weights(needed)
            wait_for_space(ROOT, needed)
        model, processor = qwen.load_model()
        layers = model.thinker.model.layers
        if len(layers) != len(LAYERS):
            raise ValueError("Qwen decoder depth differs from the pinned sweep")
        def make_inputs(q, style):
            row = controls[q,style]["record"]
            text = processor.apply_chat_template(qwen.conversation(row["prompt"]), tokenize=False, add_generation_prompt=True)
            return qwen.prepare_inputs(model, processor, clips[row["clip"]][0], text)
        vectors = fitted(model, processor, layers, plan, controls, make_inputs)
        for i, q in enumerate(plan["test"], 1):
            inputs = make_inputs(q, "neutral")
            mask = audio_mask(model, inputs)
            replay = OUT / "replay" / f"{q}.json"
            if not replay.exists():
                text, _ = qwen.generate_prepared(model, processor, inputs, natural.BUDGET)
                if text != controls[q,"neutral"]["response"]:
                    raise ValueError(f"Held-out neutral replay mismatch: {q}")
                write_json(replay, dict(q=q, protocol=receipt))
            for index in LAYERS:
                for group in GROUPS:
                    path = OUT / "answers" / f"{group}-L{index:02}" / f"{q}.json"
                    if path.exists():
                        continue
                    with edit(layers[index], group, vectors[group][index], mask):
                        text, tokens = qwen.generate_prepared(model, processor, inputs, natural.BUDGET)
                    write_json(path, dict(q=q, group=group, layer=index, protocol=receipt, response=text, tokens=tokens))
            print(f"{i}/100 questions complete across {len(layers)*len(GROUPS)} arms", flush=True)


def summary():
    files = list((OUT / "answers").glob("*/*.json"))
    print(f"{sum(1 for _ in (OUT / 'pairs').glob('*.pt'))}/100 fitting pairs; {len(files)}/5600 edited answers.", flush=True)
    if not files:
        return
    plan = read(OUT / "protocol.json")
    bank = read(SOURCE / "plan.json")["bank"]
    path = SOURCE / "natural/scores.jsonl"
    if digest(path) != plan["scores"]:
        raise ValueError("Natural scores changed since preparation")
    controls = {(a["record"]["question_id"], a["record"]["style"]): a["metrics"]
                for a in read_rows(path)}
    for style in ("neutral", "terrified"):
        reference = [controls[q, style] for q in plan["test"]]
        passes = sum(r["strict_prompt"] for r in reference)
        loose = sum(r["loose_prompt"] for r in reference)
        print(f"Natural {style} on the full 100-question screen: {passes} strict, {loose} loose passes.")
    receipt = digest(OUT / "protocol.json")
    by_arm = {}
    cache = {}
    for p in files:
        row = read(p)
        arm = f"{row['group']}-L{row['layer']:02}"
        if (p.stem != row["q"] or p.parent.name != arm or row["protocol"] != receipt
                or row["q"] not in plan["test"] or row["group"] not in GROUPS or row["layer"] not in LAYERS):
            raise ValueError(f"Invalid saved answer {p}")
        key = (row["q"], row["response"])
        by_arm.setdefault(arm, []).append(key)
        cache[key] = None
    rows = [dict(question_id=q, response=t) for q,t in cache]
    cache.update(zip(list(cache), ifeval.score(SOURCE / "release", bank, rows), strict=True))
    print("Arm          N   strict neutral -> edited   rescued / broken   gain pp   loose neutral -> edited")
    for arm, keys in sorted(by_arm.items()):
        base = [controls[q,"neutral"] for q,_ in keys]
        edited = [cache[k] for k in keys]
        rescues = sum(e["strict_prompt"] and not b["strict_prompt"] for e,b in zip(edited,base))
        breaks = sum(b["strict_prompt"] and not e["strict_prompt"] for e,b in zip(edited,base))
        counts = [sum(m[metric] for m in group) for metric in ("strict_prompt","loose_prompt") for group in (base,edited)]
        print(f"{arm:11} {len(keys):3}   {counts[0]:3} -> {counts[1]:3}              {rescues:3} / {breaks:<3} "
              f"    {100*(rescues-breaks)/len(keys):+6.2f}       {counts[2]:3} -> {counts[3]:3}")

    if len(files) == len(plan["test"]) * len(GROUPS) * len(LAYERS):
        write_json(OUT / "scored.json", dict(protocol=receipt, answers=len(files)))


def queue():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "queue.lock").open("a") as lease, (OUT / "run.log").open("ab") as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Already queued. Log: {OUT/'run.log'}")
            return
        proc = subprocess.Popen([sys.executable, "-u", __file__, "worker"], stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True,
                                pass_fds=(lease.fileno(),))
        print(f"Queued PID {proc.pid}. Log: {OUT/'run.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start","worker","run","summary"))
    action = parser.parse_args().action
    if action == "start":
        queue()
    elif action == "worker":
        print("Waiting for the Qwen natural evaluation worker.", flush=True)
        with lock(natural.OUT / "after-kimi.lock", wait=True):
            pass
        if (ROOT.parent / ".hf_home").is_dir():
            os.environ.update(HF_HOME=str(ROOT.parent / ".hf_home"), HF_HUB_CACHE=str(ROOT.parent / ".hf_home/hub"),
                              HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
        subprocess.run(["conda", "run", "--no-capture-output", "-n", "qwen-omni", "python", "-u", __file__, "run"], check=True)
        subprocess.run([SCORER, "-u", __file__, "summary"], check=True)
    elif action == "run":
        with lock(OUT / "worker.lock"):
            run()
    else:
        summary()


if __name__ == "__main__":
    main()
