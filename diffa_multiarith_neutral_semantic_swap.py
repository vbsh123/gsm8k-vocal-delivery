"""Test native-length angry semantic connector sequences on the ten neutral L0 steering cases."""

import argparse
import json
import os
from hashlib import sha256
from unittest.mock import patch

import torch

import diffa_angry_style_probe as source
import diffa_ifeval_semantic_replay as replay
import diffa_multiarith_angry_gap as pilot
from v2.benchmarks import multiarith
from v2.diffa import Diffa
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = pilot.OUT / "neutral-angry-semantic-swap"


def prepare():
    plan, fit = pilot.prepare()
    rows = [r for r in plan["tests"] if r["style"] == "neutral"]
    bank = json.loads(source.PLAN.read_text())["tasks"]["multiarith"]
    donors = {}
    receipts = {}
    for r in rows:
        q = r["id"]
        if bank[q]["neutral"][1] != r["sha256"]:
            raise ValueError(
                f"Neutral receiver differs from the saved steering case {q}"
            )
        donors[q] = {"angry": bank[q]["angry"]}
        path = pilot.answer_path(r)
        neutral = json.loads(path.read_text())["unsteered"]
        if sha256(neutral.encode()).hexdigest() != r["natural_answer_sha256"]:
            raise ValueError(f"Natural neutral baseline was not reproduced for {q}")
        receipts[q] = dict(
            neutral=r["sha256"], angry=donors[q]["angry"][1], controls=digest(path)
        )
    source.stage_recordings(dict(tasks={"multiarith": donors}), source.OUT / "audio")
    freeze(
        OUT / "plan.json",
        dict(
            protocol="multiarith-neutral-angry-semantic-native-v1",
            bundle=digest(pilot.DATA / "angry-gap-pilot.zip"),
            prompt=plan["prompt"],
            budget=plan["budget"],
            checkpoint=fit["checkpoint"],
            cases=receipts,
        ),
    )
    return plan, rows, fit["checkpoint"]


def generate_swap(backend, neutral, angry, prompt):
    import src.modeling_DIFFA as modeling

    donor = replay.inputs(backend, angry, prompt)
    native = modeling.fast_dllm_generate
    lengths = {}
    count = backend.model.config.prompt_size

    def swap(model, ids, **kwargs):
        if (
            lengths
            or model is not backend.model
            or kwargs["gen_length"] != backend.budget
            or not torch.equal(ids, donor["ids"])
            or not torch.equal(
                kwargs["audio_info_lengths"], donor["audio_info_lengths"]
            )
        ):
            raise ValueError("Changed decoder inputs or extra replacement")
        receiver, other = kwargs["speech_embeds"], donor["speech_embeds"]
        if (
            receiver.ndim != 3
            or other.ndim != 3
            or receiver.shape[0] != 1
            or other.shape[0] != 1
            or receiver.shape[-1] != other.shape[-1]
            or receiver.dtype != other.dtype
            or receiver.device != other.device
            or not 0 < count < min(receiver.size(1), other.size(1))
        ):
            raise ValueError("Unexpected connector shapes, dtype or device")
        lengths.update(neutral=receiver.size(1) - count, angry=other.size(1) - count)
        kwargs["speech_embeds"] = torch.cat(
            (receiver[:, :count], other[:, count:]), dim=1
        )
        return native(model, ids, **kwargs)

    with patch.object(modeling, "fast_dllm_generate", swap):
        answer = backend.generate(neutral, prompt)
    if not lengths:
        raise ValueError("Decoder ran without a semantic swap")
    return answer["response"], lengths


def run():
    plan, rows, checkpoint = prepare()
    pending = [r for r in rows if not (OUT / "answers" / (r["id"] + ".json")).exists()]
    if pending:
        print(f"{len(pending)} neutral semantic swaps pending.", flush=True)
        with gpu(), torch.inference_mode():
            model = Diffa(plan["budget"])
            if model.checkpoint != checkpoint or model.model.stage != 2:
                raise ValueError(
                    "Expected the same two-connector DIFFA checkpoint as the controls"
                )
            for r in pending:
                q = r["id"]
                donor = source.OUT / "audio" / "multiarith" / f"{q}-angry.wav"
                text, lengths = generate_swap(
                    model, pilot.OUT / "audio" / r["file"], donor, plan["prompt"]
                )
                controls = json.loads(pilot.answer_path(r).read_text())
                arms = {
                    key: controls[key] for key in ("unsteered", "fixed", "adaptive")
                }
                arms["swap"] = text
                scores = multiarith.score(
                    pilot.OUT / "harness",
                    {q: r["example"]},
                    [dict(question_id=q, response=t) for t in arms.values()],
                )
                by_arm = dict(zip(arms, scores, strict=True))
                if by_arm["unsteered"][pilot.PRIMARY]:
                    raise ValueError(f"Neutral was expected to fail on {q}")
                write_json(
                    OUT / "answers" / f"{q}.json",
                    dict(
                        id=q,
                        response=text,
                        semantic_lengths=lengths,
                        scores=by_arm,
                        angry=r["natural_angry_scores"],
                    ),
                )
                print(
                    f"{q}: swap numeric pass={by_arm['swap'][pilot.PRIMARY]}",
                    flush=True,
                )
    freeze(OUT / "complete.json", dict(cases=len(rows)))


def summary():
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "answers").glob("*.json"))]
    print(f"{len(rows)}/10 matched neutral-fail / angry-pass MultiArith cases.")
    if not rows:
        return
    for metric in (pilot.PRIMARY, "strict-match"):
        wins = {
            arm: {r["id"] for r in rows if r["scores"][arm][metric]}
            for arm in ("unsteered", "fixed", "adaptive", "swap")
        }
        print(
            f"{metric}: neutral {len(wins['unsteered'])}, fixed L0 {len(wins['fixed'])}, "
            f"adaptive L0 {len(wins['adaptive'])}, semantic swap {len(wins['swap'])}, "
            f"natural angry {sum(r['angry'][metric] for r in rows)}."
        )
        print("  Swap passes: " + (", ".join(sorted(wins["swap"])) or "none"))
        for arm in ("fixed", "adaptive"):
            print(
                f"  Swap and {arm}: {len(wins['swap'] & wins[arm])}; "
                f"swap only {len(wins['swap'] - wins[arm])}; {arm} only {len(wins[arm] - wins['swap'])}."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "prepare":
        prepare()
    elif action == "summary":
        summary()
    else:
        with lock(OUT / ".lock"):
            run()
        summary()
