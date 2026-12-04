"""Swap only the level of the two default-rate flipped IFEval carrier WAVs."""

import argparse
import io
import json
import os
import random
import wave

import numpy as np

from v2.experiment import generate, row_id
from v2.flipped_budget import RUNS, WAV_HASHES
from v2.natural_summary import snapshot_scores
from v2.recordings import clip_path
from v2.scoring import paired
from v2.utils import ROOT, atomic_bytes, digest, freeze, lock

SOURCE = RUNS / "ifeval"
OUT = ROOT / "outputs/v2/diffa-ifeval-loudness-swap"
# FFmpeg integrated loudness (LUFS) for the hash-pinned original WAVs.
LEVEL = {"angry": -20.95, "sad": -23.90}
PARTNER = {"angry": "sad", "sad": "angry"}


def scaled_wav(path, db):
    with wave.open(str(path)) as wav:
        if (wav.getsampwidth(), wav.getnchannels(), wav.getframerate()) != (
            2,
            1,
            24000,
        ):
            raise ValueError("Expected 24 kHz mono PCM16")
        params = wav.getparams()
        samples = np.frombuffer(wav.readframes(params.nframes), dtype="<i2")
    values = np.rint(samples * 10 ** (db / 20))
    if values.min() < -32768 or values.max() > 32767:
        raise ValueError("Level swap would clip")
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams(params)
        wav.writeframes(values.astype("<i2").tobytes())
    return out.getvalue()


def prepare(source):
    if (
        source["model"],
        source["benchmark"],
        source["placement"],
        source["budget"],
    ) != ("diffa", "ifeval", "flipped", 2048):
        raise ValueError("Expected the original DIFFA flipped IFEval 2048 run")
    ids = set(random.Random(42).sample(sorted(source["bank"]), 100))
    records = [
        r for r in source["records"] if r["question_id"] in ids and r["style"] in LEVEL
    ]
    if (
        len(records) != 200
        or len({(r["question_id"], r["style"]) for r in records}) != 200
    ):
        raise ValueError("Incomplete crossover cohort")
    for style, level in LEVEL.items():
        (key,) = {r["clip"] for r in records if r["style"] == style}
        path = clip_path(SOURCE, key)
        if digest(path) != WAV_HASHES[style]:
            raise ValueError(f"Unexpected original {style} carrier")
        db = LEVEL[PARTNER[style]] - level
        data = scaled_wav(path, db)
        target = OUT / "audio" / f"{key}.wav"
        atomic_bytes(target, data)
        freeze(
            target.with_suffix(".json"),
            dict(
                clip_id=key,
                audio_sha256=digest(target),
                original_sha256=digest(path),
                gain_db=db,
            ),
        )
    plan = dict(
        model="diffa",
        benchmark="ifeval",
        budget=2048,
        placement="flipped",
        records=records,
        bank={q: source["bank"][q] for q in sorted(ids)},
        source_plan=digest(SOURCE / "plan.json"),
        protocol="angry-sad-loudness-crossover-v1",
        original_lufs=LEVEL,
    )
    freeze(OUT / "plan.json", plan)
    freeze(OUT / "model.json", json.loads((SOURCE / "model.json").read_text()))
    for r in records:
        path = SOURCE / "natural/answers" / f"{row_id(r)}.json"
        if (
            not path.is_file()
            or json.loads(path.read_text())["audio_sha256"] != WAV_HASHES[r["style"]]
        ):
            raise ValueError(f"Missing matching original baseline: {path}")
    return plan


def summary():
    if not (OUT / "plan.json").exists():
        print("Awaiting preparation.")
        return
    plan = json.loads((OUT / "plan.json").read_text())
    files = sorted((OUT / "natural/answers").glob("*.json"))
    print(f"{len(files)}/200 amplitude-edited answers.")
    if not files:
        return
    source = json.loads((SOURCE / "plan.json").read_text())
    if digest(SOURCE / "plan.json") != plan["source_plan"]:
        raise ValueError("Baseline plan changed")
    originals = [SOURCE / "natural/answers" / p.name for p in files]
    before = snapshot_scores(SOURCE, source, originals)
    after = snapshot_scores(OUT, plan, files)
    for metric in ("strict_prompt", "loose_prompt"):
        for style in LEVEL:
            values = [
                (before[k][metric], after[k][metric]) for k in after if k[1] == style
            ]
            if values:
                s = paired(values)
                print(
                    f"{metric} {style} at {PARTNER[style]} level, N={s['pairs']}: "
                    f"{s['baseline_correct']} -> {s['steered_correct']}, {s['gain_pp']:+.2f} pp, "
                    f"{s['wins']} rescued / {s['losses']} broken, exact p={s['mcnemar_exact_p']:.4g}"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    action = parser.parse_args().action
    if action != "summary":
        if (ROOT.parent / ".hf_home/hub").is_dir():
            os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
        with lock(OUT / ".lock"):
            plan = prepare(json.loads((SOURCE / "plan.json").read_text()))
            # Use the same pinned checker as the 2048-token baseline.
            release = OUT / "release"
            if not release.exists():
                release.symlink_to(
                    (SOURCE / "release").resolve(strict=True), target_is_directory=True
                )
            if action == "prepare":
                print("Verified the original baseline and the two level-swapped WAVs.")
            else:
                generate(OUT, plan)
    if action != "prepare":
        summary()
