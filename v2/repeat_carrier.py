"""Repeat the written-task Jenny SSML with fresh Azure calls. No inference."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import wave

from . import azure
from .examples import CARRIER
from .utils import atomic_bytes, freeze, lock, write_json

# Decoded PCM, excluding WAV headers, from the five paper clips in diffa-reasoning-transfer.zip.
ORIGINAL = {
    "neutral": "9c488c66bd43f559ea2951a4cbf4f4b8184343f475688021571516633a293c09",
    "angry": "c09e963514f8560ecfd305a8d2125c23e81ba50ef430a60f544f2163d3446015",
    "happy": "58e77787d8df426bd4ebb994c59ad35f0b06df53ae18e64480fc41d8382e4ae0",
    "sad": "3b198e4139b17de76b2d2f777fb7a1b8250e807adc2c945944eceeff1e3b2c0b",
    "terrified": "aea4a2f1d903c311f0bcd013e559888161c956b6b84e5dc101448242fd082a44",
}
OUT = Path("/dev/shm/jenny-repeat")
N = 10


def pcm_hash(data):
    with wave.open(BytesIO(data)) as w:
        frames = w.getnframes()
        pcm = w.readframes(frames)
        if (w.getnchannels(), w.getframerate(), w.getsampwidth()) != (1, 24000, 2):
            raise ValueError("Expected mono 24 kHz 16-bit PCM")
        if not frames or len(pcm) != frames * 2:
            raise ValueError("Empty or truncated audio")
        return sha256(pcm).hexdigest()


def run(out, generate):
    with lock(out / "worker.lock"):
        requests = {s: azure.azure_ssml(CARRIER, s, "en-US-JennyNeural", 1.5) for s in ORIGINAL}
        if generate:
            if not all(os.getenv("AZURE_SPEECH_" + k) for k in ("REGION", "KEY")):
                raise SystemExit("Set AZURE_SPEECH_REGION and AZURE_SPEECH_KEY in this shell.")
            freeze(out / "plan.json", dict(region=os.environ["AZURE_SPEECH_REGION"],
                                          requests=requests, repeats=N, original=ORIGINAL))
        else:
            plan = json.loads((out / "plan.json").read_text())
            if plan["requests"] != requests or plan["original"] != ORIGINAL or plan["repeats"] != N:
                raise ValueError("Different saved protocol")
        results = {s: [] for s in ORIGINAL}
        for i in range(N):
            for style, ssml in requests.items():
                path = out / f"{style}-{i+1:02d}.wav"
                if not path.exists():
                    if not generate:
                        continue
                    data = azure.synthesize(ssml)
                    pcm_hash(data)
                    atomic_bytes(path, data)
                data = path.read_bytes()
                results[style].append(dict(file=path.name, pcm=pcm_hash(data),
                                           wav=sha256(data).hexdigest(),
                                           utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()))
            if generate:
                print(f"Round {i+1}/{N} saved", flush=True)
        for style, rows in results.items():
            hashes = [r["pcm"] for r in rows]
            print(f"{style}: {len(rows)}/{N} clips, {len(set(hashes))} distinct waveforms,"
                  f" {hashes.count(ORIGINAL[style])} matching the paper clip")
        if generate:
            write_json(out / "results.json", results)
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summary"))
    args = parser.parse_args()
    run(OUT, args.action == "run")
