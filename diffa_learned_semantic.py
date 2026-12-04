"""Rank-four DAS and LoReFT connector edits, trained on spoken IFEval and tested on MultiArith."""

import argparse
from contextlib import ExitStack, contextmanager
import json
import os
import random
from unittest.mock import patch
from zipfile import ZipFile

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import diffa_ifeval_semantic_replay as replay
import diffa_multiarith_neutral_semantic_swap as swap
import diffa_style_probe_recovery as recovery
from v2.benchmarks import ifeval, multiarith
from v2.diffa import Diffa
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

pilot = recovery.pilot
source = pilot.probe
OUT = ROOT / "outputs/diffa-learned-semantic"
METHODS = ("das", "loreft")
RANK, BINS = 4, 32


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def audio(task, q, style):
    return source.OUT / "audio" / task / f"{q}-{style}.wav"


def prepare():
    manifest = read(source.PLAN)
    order = sorted(manifest["tasks"]["ifeval"])
    random.Random(42).shuffle(order)
    train, valid = order[:96], order[96:120]
    if len(valid) != 24:
        raise ValueError("Missing IFEval pairs")
    selected = read(recovery.OUT / "cohort.json")
    selected["neutral"] = sorted(read(swap.OUT / "plan.json")["cases"])
    bank = read(recovery.DATA)["bank"]
    random_bank = read(pilot.BANK)
    with ZipFile(swap.pilot.DATA / "angry-gap-pilot.zip") as z:
        for r in json.loads(z.read("plan.json"))["tests"]:
            if r["style"] == "neutral":
                bank[r["id"]] = r["example"]
    bank.update(random_bank)
    cases = {}
    needed = {("ifeval", q, s) for q in train + valid for s in ("neutral", "angry")}
    for s in recovery.STYLES:
        if len(set(selected[s])) != 10 or len(random_bank) != 30:
            raise ValueError("Unexpected target cohort")
        for q in sorted(set(selected[s]) | random_bank.keys()):
            cases[f"{q}-{s}"] = dict(
                q=q, style=s, selected=q in selected[s], random=q in random_bank
            )
            needed.update([("multiarith", q, s), ("multiarith", q, "angry")])
    for task, q, s in sorted(needed):
        if digest(audio(task, q, s)) != manifest["tasks"][task][q][s][1]:
            raise ValueError(f"Changed recording {task}/{q}/{s}")
    plan = dict(
        version=1,
        train=train,
        valid=valid,
        checkpoint=manifest["checkpoint"],
        source_manifest=digest(source.PLAN),
        fit_budget=ifeval.BUDGET,
        fit_prompt=ifeval.INSTRUCTION,
        prompt=multiarith.INSTRUCTION,
        budget=multiarith.BUDGET,
        rank=RANK,
        bins=BINS,
        epochs=2,
        lr=0.0005,
        seed=42,
        cases=cases,
        bank={
            q: {k: bank[q][k] for k in ("question", "answer")}
            for q in sorted({r["q"] for r in cases.values()})
        },
    )
    freeze(OUT / "plan.json", plan)
    return plan


class Edit(nn.Module):
    def __init__(self, method, center, rank=RANK):
        super().__init__()
        self.method = method
        self.basis = nn.Parameter(torch.linalg.qr(torch.randn(center.size(-1), rank)).Q)
        self.register_buffer("center", center.float())
        if method == "loreft":
            self.target = nn.Linear(center.size(-1), rank)
            with torch.no_grad():
                self.target.weight.copy_(self.basis.T)
                self.target.bias.zero_()

    def forward(self, semantic, donor=None):
        x = semantic.float()
        basis, r = torch.linalg.qr(self.basis)
        basis = basis * torch.where(r.diag() < 0, -1.0, 1.0)
        if self.method == "das":
            ref = self.center if donor is None else donor
            target = replay.resize(ref.float(), x.size(1)) @ basis
        else:
            target = self.target(x)
        return (x + (target - x @ basis) @ basis.T).to(semantic.dtype)


def source_path(q, out=OUT):
    return out / "source" / f"{q}.pt"


def collect(model, plan, *, out=OUT, target="angry"):
    for i, q in enumerate(plan["train"] + plan["valid"], 1):
        if source_path(q, out).exists():
            continue
        pair = {}
        for s in ("neutral", target):
            args = replay.inputs(model, audio("ifeval", q, s), plan["fit_prompt"])
            if args["gen_length"] != model.budget or args["block_length"] != 32:
                raise ValueError("Unexpected native buffer")
            pair[s] = {
                k: args[k].detach().cpu()
                for k in ("ids", "audio_info_lengths", "speech_embeds")
            }
            pair[s]["mask_id"] = int(args.get("mask_id", 126336))
        if not all(
            torch.equal(pair["neutral"][k], pair[target][k])
            for k in ("ids", "audio_info_lengths")
        ):
            raise ValueError(f"Mismatched prompt for {q}")
        source.save_tensor(source_path(q, out), pair)
        if i % 8 == 0:
            print(f"Source pairs {i}/120", flush=True)


def first(model, rec, speech):
    from src.fast_dllm.diffa_generate import insert_audio_embedding

    llm = model.model.llm_model
    ids = rec["ids"].to(speech.device)
    masks = ids.new_full((1, model.budget), rec["mask_id"])
    text = llm.get_input_embeddings()(torch.cat((ids, masks), 1))
    inputs = insert_audio_embedding(
        text, speech, rec["audio_info_lengths"].to(ids.device)
    )
    return (
        llm(inputs_embeds=inputs.to(torch.bfloat16))
        .logits[:, -model.budget :][:, :32]
        .float()
    )


def check_native(model, q, rec):
    from src.fast_dllm import diffa_generate as decoder

    # Audio encoding uses inference_mode. Stop before the decoder runs there:
    # its rotary cache is reused by the differentiable training forwards.
    args = replay.inputs(model, audio("ifeval", q, "neutral"), ifeval.INSTRUCTION)
    native = {
        key: value.clone()
        if torch.is_tensor(value) and torch.is_inference(value)
        else value
        for key, value in args.items()
    }
    ids = native.pop("ids")
    speech = rec["speech_embeds"].to(native["speech_embeds"].device)
    captured = []

    def stop(logits, *args, **kwargs):
        captured.append(logits[:, -model.budget :][:, :32].detach().float().clone())
        raise replay.CapturedInputs

    with (
        torch.no_grad(),
        patch.object(decoder, "get_transfer_index_dynamic", stop),
        patch.object(decoder, "get_transfer_index", stop),
    ):
        try:
            decoder.generate(model.model, ids, **native)
        except replay.CapturedInputs:
            pass
        if len(captured) != 1:
            raise ValueError("Native first step missing")
        torch.testing.assert_close(
            first(model, rec, speech), captured[0], atol=0, rtol=0
        )


@contextmanager
def checkpoint_blocks(model):
    with ExitStack() as stack:
        for block in model.layers:
            original = block.forward

            def call(*args, _original=original, **kwargs):
                if torch.is_grad_enabled():
                    return checkpoint(_original, *args, use_reentrant=False, **kwargs)
                return _original(*args, **kwargs)

            stack.enter_context(patch.object(block, "forward", call))
        yield


def loss(logits, teacher):
    return F.kl_div(
        logits.log_softmax(-1), teacher.softmax(-1), reduction="sum"
    ) / logits.size(1)


def fit(model, plan, *, out=OUT, target="angry"):
    count = model.model.config.prompt_size
    q0 = plan["train"][0]
    check_native(model, q0, load(source_path(q0, out))["neutral"])
    center = torch.stack(
        [
            replay.resize(
                load(source_path(q, out))[target]["speech_embeds"][:, count:].float(),
                BINS,
            )
            for q in plan["train"]
        ]
    ).mean(0)
    for m in METHODS:
        result = out / f"{m}.pt"
        if result.exists():
            continue
        torch.manual_seed(plan["seed"])
        edit = Edit(m, center).cuda()
        opt = torch.optim.Adam(edit.parameters(), lr=plan["lr"])
        progress = out / f"{m}-progress.pt"
        start = 0
        if progress.exists():
            state = load(progress)
            edit.load_state_dict(state["edit"])
            opt.load_state_dict(state["optimizer"])
            start = state["step"]
        schedule = []
        for epoch in range(plan["epochs"]):
            ids = list(plan["train"])
            random.Random(plan["seed"] + epoch).shuffle(ids)
            schedule.extend(ids)
        with checkpoint_blocks(model):
            for i, q in enumerate(schedule[start:], start):
                pair = load(source_path(q, out))
                n, a = (pair[s]["speech_embeds"].cuda() for s in ("neutral", target))
                with torch.no_grad():
                    teacher = first(model, pair[target], a)
                # Interchange the matched donor, then train the same basis with its deployable target.
                donor = a[:, count:] if m == "das" and i < len(plan["train"]) else None
                edited = torch.cat((n[:, :count], edit(n[:, count:], donor)), 1)
                objective = loss(first(model, pair["neutral"], edited), teacher)
                opt.zero_grad()
                objective.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    edit.parameters(), 1.0, error_if_nonfinite=True
                )
                if i == 0 and float(norm) == 0:
                    raise RuntimeError("No gradient reached the connector edit")
                opt.step()
                if (i + 1) % 8 == 0:
                    source.save_tensor(
                        progress,
                        dict(
                            step=i + 1,
                            edit=edit.state_dict(),
                            optimizer=opt.state_dict(),
                        ),
                    )
                    print(
                        f"{m} fit {i + 1}/{len(schedule)} KL {objective.detach().item():.6f}",
                        flush=True,
                    )
        rows = []
        with torch.no_grad():
            for q in plan["valid"]:
                pair = load(source_path(q, out))
                n, a = (pair[s]["speech_embeds"].cuda() for s in ("neutral", target))
                teacher = first(model, pair[target], a)
                before = first(model, pair["neutral"], n)
                after = first(
                    model,
                    pair["neutral"],
                    torch.cat((n[:, :count], edit(n[:, count:])), 1),
                )
                rows.append(
                    dict(
                        q=q,
                        baseline=loss(before, teacher).item(),
                        edited=loss(after, teacher).item(),
                    )
                )
        write_json(out / f"{m}-validation.json", rows)
        source.save_tensor(
            result, dict(plan=digest(out / "plan.json"), edit=edit.cpu().state_dict())
        )


@contextmanager
def intervention(edit, count):
    import src.modeling_DIFFA as modeling

    original = modeling.fast_dllm_generate
    calls = 0

    def generate(*args, speech_embeds, **kwargs):
        nonlocal calls
        calls += 1
        edited = torch.cat(
            (speech_embeds[:, :count], edit(speech_embeds[:, count:])), 1
        )
        return original(*args, speech_embeds=edited, **kwargs)

    with patch.object(modeling, "fast_dllm_generate", generate):
        yield
    if calls != 1:
        raise RuntimeError(f"Expected one native decoder call, got {calls}")


def steer(model, plan):
    edits = {}
    for m in METHODS:
        saved = load(OUT / f"{m}.pt")
        if saved["plan"] != digest(OUT / "plan.json"):
            raise ValueError("Fit and steering plan differ")
        edit = Edit(m, saved["edit"]["center"])
        edit.load_state_dict(saved["edit"])
        edits[m] = edit.cuda().eval()
    for key, r in sorted(
        plan["cases"].items(), key=lambda item: not item[1]["selected"]
    ):
        q, s = r["q"], r["style"]
        for arm, style in (
            ("native", s),
            ("native", "angry"),
            *((m, s) for m in METHODS),
        ):
            path = OUT / "answers" / arm / f"{q}-{style}.json"
            if path.exists():
                continue
            with ExitStack() as stack:
                if arm in edits:
                    stack.enter_context(
                        intervention(edits[arm], model.model.config.prompt_size)
                    )
                answer = model.generate(audio("multiarith", q, style), plan["prompt"])
            (score,) = multiarith.score(
                pilot.OUT / "harness",
                plan["bank"],
                [dict(question_id=q, response=answer["response"])],
            )
            write_json(path, dict(answer=answer, score=score))
        print(f"{key} scored", flush=True)


def summary():
    if not (OUT / "plan.json").exists():
        print("Awaiting preparation.")
        return
    plan = read(OUT / "plan.json")
    print(f"{len(list((OUT / 'source').glob('*.pt')))}/120 source pairs cached.")
    for m in METHODS:
        valid = OUT / f"{m}-validation.json"
        if valid.exists():
            rows = read(valid)
            print(
                f"{m} held-out first-block KL to angry (baseline / edited)",
                *(
                    round(sum(r[k] for r in rows) / len(rows), 5)
                    for k in ("baseline", "edited")
                ),
            )
        for cohort in ("selected", "random"):
            for style in recovery.STYLES:
                rows = []
                expected = 0
                for key, r in plan["cases"].items():
                    if not r[cohort] or r["style"] != style:
                        continue
                    expected += 1
                    paths = [
                        OUT / "answers" / arm / (k + ".json")
                        for arm, k in (
                            ("native", key),
                            (m, key),
                            ("native", r["q"] + "-angry"),
                        )
                    ]
                    if all(p.exists() for p in paths):
                        rows.append(
                            tuple(read(p)["score"][recovery.METRIC] for p in paths)
                        )
                print(
                    f"{m} {cohort} {style} {len(rows)}/{expected}: "
                    f"{sum(a and not n and e for n, e, a in rows)}/{sum(a and not n for n, e, a in rows)} angry wins recovered, "
                    f"{sum(not n and e for n, e, a in rows)} rescued / {sum(n and not e for n, e, a in rows)} broken."
                )


def run():
    plan = prepare()
    if (OUT / "complete.json").exists():
        return
    with gpu():
        if not all((OUT / f"{m}.pt").exists() for m in METHODS):
            model = Diffa(plan["fit_budget"])
            if model.checkpoint != plan["checkpoint"]:
                raise ValueError("Changed fit checkpoint")
            collect(model, plan)
            fit(model, plan)
            del model
            torch.cuda.empty_cache()
        model = Diffa(plan["budget"])
        if model.checkpoint != plan["checkpoint"]:
            raise ValueError("Changed evaluation checkpoint")
        with torch.inference_mode():
            steer(model, plan)
    freeze(
        OUT / "complete.json",
        dict(recordings=len(plan["cases"]), methods=list(METHODS)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    action = parser.parse_args().action
    if action == "summary":
        summary()
    elif action == "prepare":
        prepare()
    else:
        with lock(OUT / ".lock"):
            run()
        summary()
