"""Replace neutral acoustic connector output with the same prompt's angry output."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import torch

from v2.benchmarks import ifeval
from v2.diffa import Diffa
from v2.experiment import row_id
from v2.recordings import clip_path
from v2.scoring import instruction_score, paired
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, write_json

PILOT = ROOT / "outputs/v2/ifeval-spoken-acoustic-pilot"
OUT = ROOT / "outputs/diffa-ifeval-connector-swap"
BUNDLE = ROOT / "data/diffa-spoken-ifeval-connector-angry64.zip"
ARMS = ("neutral", "angry", "swap")


def generate_pair(backend, angry_path, neutral_path, prompt):
    """Capture during natural angry generation and replay once during neutral generation."""
    acoustic = backend.model.acoustic_connector
    donor = None
    edits = 0

    def capture(module, args, output):
        nonlocal donor
        if donor is not None or output.ndim != 3 or output.shape[:2] != (1, backend.model.config.prompt_size):
            raise ValueError("Expected one full acoustic token block on the angry pass.")
        donor = output.detach().clone()

    def replace(module, args, output):
        nonlocal edits
        if (donor is None or output.shape != donor.shape or output.dtype != donor.dtype
                or output.device != donor.device):
            raise ValueError("Angry and neutral acoustic connector outputs are incompatible.")
        edits += 1
        return donor

    with acoustic.register_forward_hook(capture):
        angry = backend.generate(angry_path, prompt)
    with acoustic.register_forward_hook(replace):
        swap = backend.generate(neutral_path, prompt)
    if edits != 1:
        raise ValueError(f"Expected exactly one neutral acoustic replacement, got {edits}.")
    return angry, swap


def run():
    plan_path = PILOT / "plan.json"
    if not (PILOT / "model.json").exists():
        raise SystemExit("This run uses the completed spoken IFEval pilot and its 64 neutral controls on Phi.")
    plan = json.loads(plan_path.read_text())
    checksum = digest(plan_path)
    settings = json.loads((PILOT / "model.json").read_text())
    with ZipFile(BUNDLE) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        records = plan["records"]
        if (manifest["plan_sha256"] != checksum or len(records) != 64
                or {r["question_id"] for r in records} != manifest["pairs"].keys()):
            raise ValueError("The pilot plan differs from the donor bundle.")
        spec = dict(protocol="diffa-spoken-ifeval-post-acoustic-connector-swap-v1",
                    plan_sha256=checksum, donor_bundle_sha256=digest(BUNDLE), model=settings)
        pending = []
        for r in records:
            q = r["question_id"]
            hashes = manifest["pairs"][q]
            neutral_path = clip_path(PILOT, r["clip"])
            control = PILOT / "natural/answers" / (row_id(r) + ".json")
            baseline = json.loads(control.read_text())
            if (r["style"] != "neutral" or baseline["record"] != r or baseline["plan_sha256"] != checksum
                    or baseline["audio_sha256"] != hashes["neutral_sha256"]
                    or digest(neutral_path) != hashes["neutral_sha256"]):
                raise ValueError(f"Pilot baseline mismatch at {q}.")
            angry_path = OUT / "angry" / f"{q}.wav"
            if not angry_path.exists():
                data = archive.read(f"{q}.wav")
                if sha256(data).hexdigest() != hashes["angry_sha256"]:
                    raise ValueError(f"Donor WAV mismatch at {q}.")
                atomic_bytes(angry_path, data)
            if digest(angry_path) != hashes["angry_sha256"]:
                raise ValueError(f"Cached donor WAV mismatch at {q}.")
            identity = dict(question_id=q, neutral_answer_sha256=digest(control),
                            angry_sha256=hashes["angry_sha256"], neutral_sha256=hashes["neutral_sha256"])
            target = OUT / "answers" / f"{q}.json"
            if target.exists():
                if json.loads(target.read_text())["identity"] != identity:
                    raise ValueError(f"Saved swap uses different inputs at {q}.")
            else:
                pending.append((q, r["prompt"], angry_path, neutral_path, baseline, target, identity))
        freeze(OUT / "run_config.json", spec)
    print(f"{64-len(pending)}/64 pairs complete.", flush=True)
    if not pending:
        return
    evaluator = ifeval.official_scorer(PILOT / "release")
    with gpu(), torch.inference_mode():
        backend = Diffa(plan["budget"])
        if backend.settings != settings or backend.model.stage != 2:
            raise ValueError("Expected the pilot's model and decoding settings and both DIFFA connectors.")
        for i, (q, prompt, angry_path, neutral_path, baseline, target, identity) in enumerate(pending, 1):
            angry, swap = generate_pair(backend, angry_path, neutral_path, prompt)
            answers = dict(neutral=baseline["response"], angry=angry["response"], swap=swap["response"])
            scores = {arm: instruction_score(plan["bank"][q], text, evaluator) for arm, text in answers.items()}
            write_json(target, dict(identity=identity, responses=answers, scores=scores))
            print(f"{64-len(pending)+i}/64 {q}", flush=True)


def summary():
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "answers").glob("*.json"))]
    print(f"{len(rows)}/64 matched prompts.")
    if not rows:
        return
    for mode in ("strict", "loose"):
        passed = {arm: {r["identity"]["question_id"] for r in rows if r["scores"][arm][mode]["prompt"]}
                  for arm in ARMS}
        for arm in ("angry", "swap"):
            effect = paired([(r["scores"]["neutral"][mode]["prompt"], r["scores"][arm][mode]["prompt"])
                             for r in rows])
            print(f"{mode} {arm} vs neutral: {effect['baseline_correct']} -> {effect['steered_correct']}, "
                  f"{effect['wins']} rescued / {effect['losses']} broken, {effect['gain_pp']:+.2f} pp, "
                  f"exact p={effect['mcnemar_exact_p']:.4g}")
        angry_only = passed["angry"] - passed["neutral"]
        print(f"  swap recovered {len(angry_only & passed['swap'])}/{len(angry_only)} angry-only passes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary"))
    args = parser.parse_args()
    if args.action == "run":
        if Path("/workspace/.hf_home/hub").is_dir():
            os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
        with lock(OUT / ".lock"):
            run()
    summary()
