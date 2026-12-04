"""Fit an angry semantic-connector subspace and move neutral/sad spoken IFEval recordings into it."""

import argparse
from contextlib import contextmanager
import json
import os
from statistics import mean
from unittest.mock import patch

import torch

import diffa_angry_style_probe as source
import diffa_ifeval_angry_gap as gap
import diffa_ifeval_semantic_replay as replay
import diffa_style_probe_overnight as pilot_math
from v2.benchmarks import multiarith
from v2.benchmarks import ifeval
from v2.scoring import instruction_score
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/diffa-ifeval-angry-subspace"
STYLES = ("angry", "neutral", "happy", "terrified")
TEST = ("neutral", "sad")


def fit_space(states):
    """Regularized discriminant directions from same-word, different-style pairs."""
    h = states.double()
    differences = h[:, :1] - h[:, 1:]
    contrasts = differences.mean(0)
    residuals = (differences - contrasts).flatten(0, 1)
    # Woodbury form of (covariance + ridge I)^-1 times the three mean contrasts.
    gram = residuals @ residuals.T
    ridge = gram.diag().mean() * 0.01
    if ridge <= 0 or not h.isfinite().all():
        raise ValueError("Degenerate or nonfinite paired training activations")
    gram.diagonal().add_(ridge)
    w = contrasts.T - residuals.T @ torch.linalg.solve(gram, residuals @ contrasts.T)
    basis, singular, _ = torch.linalg.svd(w, full_matrices=False)
    basis = basis[:, singular > singular[0] * 1e-8].float().contiguous()
    if not basis.shape[1]:
        raise ValueError("No independent paired contrasts")
    return basis, h[:, 0].mean(0).float()


def move(speech, count, basis, center):
    """Translate only the semantic positions so their mean reaches the angry coordinates."""
    if not 0 < count < speech.shape[1] or speech.shape[0] != 1:
        raise ValueError("Expected acoustic and semantic connector positions for one recording")
    semantic = speech[:, count:].float()
    basis = basis.to(semantic)
    shift = ((center.to(semantic) - semantic.mean(1)) @ basis) @ basis.T
    return torch.cat((speech[:, :count], (semantic + shift[:, None]).to(speech.dtype)), dim=1)


def collect(model, bank, ids):
    rows = []
    for i, q in enumerate(ids, 1):
        path = OUT / "captures" / f"{q}.pt"
        if not path.exists():
            means = []
            for s in STYLES:
                audio = source.OUT / "audio" / "ifeval" / f"{q}-{s}.wav"
                if digest(audio) != bank[q][s][1]:
                    raise ValueError(f"Changed fit recording {q}/{s}")
                speech = replay.inputs(model, audio, ifeval.INSTRUCTION)["speech_embeds"]
                means.append(speech[0, model.model.config.prompt_size :].float().mean(0).cpu())
            source.save_tensor(path, torch.stack(means))
            if i % 10 == 0 or i == len(ids):
                print(f"Connector fit captures {i}/{len(ids)}", flush=True)
        rows.append(torch.load(path, map_location="cpu", weights_only=True))
    return torch.stack(rows)


def select_rank(model, records, tests, basis, center, *, folder=OUT):
    """Select dimension using actual neutral-to-angry commitment changes on separate requests."""
    from src.fast_dllm import diffa_generate as decoder

    by_rank = {r: [] for r in range(1, basis.size(1) + 1)}
    for record in records:
        q = record["question_id"]
        if q in tests:
            continue
        measured = json.loads((replay.OUT / "answers" / f"{q}.json").read_text())
        if measured["status"] != "measured":
            continue
        out = folder / "selection" / f"{q}.json"
        if not out.exists():
            neutral = replay.clip_path(replay.swap.PILOT, record["clip"])
            identity = json.loads((replay.swap.OUT / "answers" / f"{q}.json").read_text())["identity"]
            if digest(neutral) != identity["neutral_sha256"]:
                raise ValueError(f"Changed rank-selection audio {q}")
            inputs = replay.inputs(model, neutral, record["prompt"])
            speech = inputs["speech_embeds"]
            runner = replay.DecoderInput(model, decoder, inputs)
            step = measured["forward"] - 1
            history = replay.neutral_history(runner, speech, step)
            sites = {s["position"]: (s["neutral_token"], s["angry_token"]) for s in measured["sites"]}
            scores = {}
            for r in by_rank:
                edited = move(speech, model.model.config.prompt_size, basis[:, :r], center)
                result = replay.first.replay(runner, decoder, edited, "", history, step, sites)

                def agrees(site):
                    actual = result[site["position"]]
                    angry = site["arms"]["angry"]
                    return actual["committed"] == angry["committed"] and (
                        not angry["committed"] or actual["token"] == angry["token"]
                    )

                scores[str(r)] = mean(agrees(site) for site in measured["sites"])
            write_json(out, scores)
            print(f"Checked adaptive ranks on {q}", flush=True)
        scores = json.loads(out.read_text())
        for r in by_rank:
            by_rank[r].append(scores[str(r)])
    rates = {r: mean(values) for r, values in by_rank.items()}
    rank = max(rates, key=rates.get)
    freeze(
        folder / "selection.json",
        dict(requests=len(by_rank[rank]), agreement={str(k): v for k, v in rates.items()}, rank=rank),
    )
    return rank


@contextmanager
def intervene(model, basis, center):
    import src.modeling_DIFFA as modeling

    original = modeling.fast_dllm_generate
    calls = 0

    def decoder(*args, speech_embeds, **kwargs):
        nonlocal calls
        calls += 1
        return original(
            *args,
            speech_embeds=move(speech_embeds, model.model.config.prompt_size, basis, center),
            **kwargs,
        )

    with patch.object(modeling, "fast_dllm_generate", decoder):
        yield
    if calls != 1:
        raise ValueError("Expected one connector edit per recording")


def setup():
    manifest = json.loads(source.PLAN.read_text())
    pilot, _ = gap.prepare()
    controls = [r for r in pilot["tests"] if r["style"] in TEST]
    pilot_path = replay.swap.PILOT / "plan.json"
    selection = json.loads(pilot_path.read_text())
    tests = {r["id"] for r in controls}
    selection_ids = {r["question_id"] for r in selection["records"]}
    bank = manifest["tasks"]["ifeval"]
    ids = sorted(set(bank) - selection_ids - tests)
    if not ids or selection["budget"] != pilot["budget"] or pilot["prompt"] != ifeval.INSTRUCTION:
        raise ValueError("Incompatible IFEval cohorts or decoding recipe")
    freeze(
        OUT / "plan.json",
        dict(
            protocol="diffa-connector-angry-subspace-v1",
            training=ids,
            training_styles=list(STYLES),
            pilot=digest(pilot_path),
            sources=digest(source.PLAN),
            test_bundle=digest(gap.BUNDLE),
            selection_ids=sorted(selection_ids - tests),
            tests=[[r["id"], r["style"]] for r in controls],
            ridge_fraction=0.01,
        ),
    )
    return manifest, pilot, controls, selection, ids


def transfer(model, fit, manifest, *, folder=OUT):
    bank = json.loads(pilot_math.BANK.read_text())
    model.budget = multiarith.BUDGET
    for q in bank:
        for style in TEST:
            result = folder / "transfer" / f"{q}-{style}.json"
            if result.exists():
                continue
            audio = source.OUT / "audio" / "multiarith" / f"{q}-{style}.wav"
            if digest(audio) != manifest["tasks"]["multiarith"][q][style][1]:
                raise ValueError(f"Changed MultiArith audio {q}/{style}")
            baseline = json.loads(
                (pilot_math.OUT / "answers" / q / style / "unsteered.json").read_text()
            )
            with intervene(model, fit["basis"], fit["center"]):
                answer = model.generate(audio, multiarith.INSTRUCTION)["response"]
            scores = multiarith.score(
                pilot_math.OUT / "harness",
                bank,
                [dict(question_id=q, response=x) for x in (baseline["response"], answer)],
            )
            write_json(
                result, dict(id=q, style=style, response=answer, baseline=scores[0], score=scores[1])
            )
            print(f"Transfer {q} {style} scored", flush=True)


def evaluate_ifeval(model, fit, pending, pilot, evaluator, folder):
    for r in pending:
        baseline = json.loads(gap.result_path(r).read_text())
        if (
            not baseline["baseline_text_reproduced"]
            or digest(gap.OUT / "audio" / r["file"]) != r["sha256"]
        ):
            raise ValueError("Baseline or audio differs from the original held-out failure")
        with intervene(model, fit["basis"], fit["center"]):
            answer = model.generate(gap.OUT / "audio" / r["file"], pilot["prompt"])["response"]
        score = instruction_score(r["example"], answer, evaluator)
        write_json(
            folder / "answers" / f"{r['id']}-{r['style']}.json",
            dict(
                id=r["id"],
                style=r["style"],
                response=answer,
                score=score,
                baseline=baseline["scores"]["unsteered"],
                prior_adaptive=baseline["scores"]["adaptive"],
            ),
        )
        print(f"{r['id']} {r['style']} strict pass {score['strict']['prompt']}", flush=True)


def run():
    manifest, pilot, controls, selection, ids = setup()
    pending = [r for r in controls if not (OUT / "answers" / f"{r['id']}-{r['style']}.json").exists()]
    if not pending and (OUT / "complete.json").is_file():
        return
    evaluator = ifeval.official_scorer(replay.swap.PILOT / "release")
    with gpu(), torch.inference_mode():
        model = replay.swap.Diffa(pilot["budget"])
        if model.checkpoint != manifest["checkpoint"] or model.settings != json.loads(
            (replay.swap.PILOT / "model.json").read_text()
        ):
            raise ValueError("DIFFA differs from frozen source runs")
        artifact = OUT / "subspace.pt"
        if not artifact.exists():
            states = collect(model, manifest["tasks"]["ifeval"], ids)
            basis, center = fit_space(states)
            rank = select_rank(model, selection["records"], {r["id"] for r in controls}, basis, center)
            source.save_tensor(
                artifact,
                dict(basis=basis[:, :rank].contiguous(), center=center, plan=digest(OUT / "plan.json")),
            )
        fit = torch.load(artifact, map_location="cpu", weights_only=True)
        if fit["plan"] != digest(OUT / "plan.json"):
            raise ValueError("Subspace does not match run plan")
        evaluate_ifeval(model, fit, pending, pilot, evaluator, OUT)
        transfer(model, fit, manifest)
    freeze(OUT / "complete.json", dict(ifeval=len(controls), multiarith=60))


def summary():
    print(f"{len(list((OUT / 'captures').glob('*.pt')))} source questions captured.")
    selection = OUT / "selection.json"
    if selection.exists():
        print("Rank selection:", json.loads(selection.read_text()))
    rows = [json.loads(p.read_text()) for p in (OUT / "answers").glob("*.json")]
    for style in TEST:
        group = [r for r in rows if r["style"] == style]
        wins = sum(r["score"]["strict"]["prompt"] for r in group)
        prior = sum(r["prior_adaptive"]["strict"]["prompt"] for r in group)
        print(
            f"{style}: {len(group)}/10 scored, subspace rescued {wins}, prior L0 adaptive rescued {prior}."
        )

    transfers = [json.loads(p.read_text()) for p in (OUT / "transfer").glob("*.json")]
    for style in TEST:
        group = [r for r in transfers if r["style"] == style]
        pairs = [(r["baseline"]["flexible-numeric"], r["score"]["flexible-numeric"]) for r in group]
        print(
            f"MultiArith {style}: {len(group)}/30, {sum(not n and e for n, e in pairs)} rescued / "
            f"{sum(n and not e for n, e in pairs)} broken."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "summary":
        summary()
    elif action == "prepare":
        setup()
    else:
        with lock(OUT / ".lock"):
            run()
        summary()
