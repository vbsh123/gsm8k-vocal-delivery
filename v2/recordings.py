"""Materialize, verify and optionally classify each distinct WAV once."""

import io
import json
import wave
from contextlib import ExitStack
from hashlib import sha256

from . import azure
from .utils import atomic_bytes, digest, gpu, read_rows, write_json


def audio(run, plan, manifest=None):
    imports = {}
    if manifest:
        lookup = {(v["audio_id"], v["ssml"]): key for key, v in plan["requests"].items()}
        for row in read_rows(manifest):
            if row["provider"] == "azure":
                audio_id = row["question_id"] if plan["placement"] == "spoken" else None
                key = lookup.get((audio_id, row["request"]))
                if key in plan["requests"]:
                    src = manifest.parent / row["audio_path"]
                    if key in imports and digest(imports[key]) != digest(src):
                        raise ValueError(f"Multiple different recordings for identical SSML: {src}")
                    imports[key] = src
    for key, request in plan["requests"].items():
        wav = run / "audio" / f"{key}.wav"
        receipt = wav.with_suffix(".json")
        if receipt.exists():
            current = clip_path(run, key)
            if manifest and key in imports and digest(imports[key]) != digest(current):
                raise ValueError(f"Existing WAV differs from requested import: {current}")
            continue
        if manifest and key not in imports:
            raise ValueError(
                f"Manifest is missing an exact SSML match for {request['style']}: {request['text'][:80]}"
            )
        data = imports[key].read_bytes() if manifest else azure.synthesize(request["ssml"])
        with wave.open(io.BytesIO(data)) as stream:
            frames = stream.getnframes()
            if stream.getframerate() != 24000 or stream.getnchannels() != 1 or stream.getsampwidth() != 2:
                raise ValueError("Expected Azure mono, 24 kHz, 16-bit PCM.")
            if not frames or len(stream.readframes(frames)) != frames * 2:
                raise ValueError("Empty or incomplete Azure WAV.")
        atomic_bytes(wav, data)
        write_json(
            receipt, dict(clip_id=key, audio_sha256=sha256(data).hexdigest(), seconds=frames / 24000)
        )
    print(f"{len(plan['requests'])} verified WAVs.")


def clip_path(run, key):
    path = run / "audio" / f"{key}.wav"
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt["clip_id"] != key or digest(path) != receipt["audio_sha256"]:
        raise ValueError(f"Audio differs from its frozen receipt: {path}")
    return path


def classify(run, plan, device, classifier):
    from .classify import MODELS, classify_file, load_predictor

    predict = None
    with ExitStack() as resources:
        for key, request in plan["requests"].items():
            path = clip_path(run, key)
            output = run / "classification" / classifier / f"{key}.json"
            identity = dict(
                audio_sha256=digest(path), requested_style=request["style"], model=MODELS[classifier]
            )
            if output.exists():
                previous = json.loads(output.read_text())
                if any(previous[k] != v for k, v in identity.items()):
                    raise ValueError(f"Classification receipt differs: {output}")
                continue
            if predict is None:
                if device.startswith("cuda"):
                    resources.enter_context(gpu())
                predict = load_predictor(device, classifier)
            write_json(output, dict(identity, **classify_file(path, predict)))
    print(f"{len(plan['requests'])} classified WAVs.")
