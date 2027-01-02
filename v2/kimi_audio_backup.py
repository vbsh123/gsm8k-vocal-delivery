"""Run from the repo root. Wait for spoken Kimi reasoning and archive its WAVs.

Standalone so an older worker can finish without updating its checkout.
The default destination is temporary. Download the archive before host shutdown.
"""
import argparse
import fcntl
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile


EXPECTED = {
    "bbh_multistep": 1250,
    "gsm8k": 6595,
    "tracking_shuffled_objects_three_objects": 1250,
    "temporal_sequences": 1250,
}


def add(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def backup(root, output, *, gsm_only=False):
    if output.exists():
        raise FileExistsError(output)
    print("Waiting for the spoken reasoning worker", flush=True)
    with (root / "worker.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        plans = {}
        for task, expected in EXPECTED.items():
            if gsm_only and task != "gsm8k":
                continue
            plans[task] = (root / task / "plan.json").read_bytes()
            plan = json.loads(plans[task])
            if (plan["benchmark"] != task or plan["placement"] != "spoken"
                    or plan["model"] != "kimi" or len(plan["requests"]) != expected):
                raise ValueError(f"Unexpected spoken plan for {task}")
            keys = set(plan["requests"])
            if not all(re.fullmatch("[0-9a-f]{64}", k) for k in keys):
                raise ValueError(f"Unexpected clip ID for {task}")
            for ext in ("wav", "json"):
                found = {p.stem for p in (root / task / "audio").glob("*." + ext)}
                if found != keys:
                    raise ValueError(f"{task} {ext}: {len(keys-found)} missing, "
                                     f"{len(found-keys)} unexpected. Check the run log.")

        with tempfile.NamedTemporaryFile(dir=output.parent) as tmp:
            with tarfile.open(fileobj=tmp, mode="w:gz", compresslevel=1) as archive:
                for task, data in plans.items():
                    add(archive, task + "/plan.json", data)
                    for key in sorted(json.loads(data)["requests"]):
                        base = f"{task}/audio/{key}"
                        raw = (root / (base + ".json")).read_bytes()
                        receipt = json.loads(raw)
                        wav = (root / (base + ".wav")).read_bytes()
                        if (receipt["clip_id"] != key or not wav
                                or receipt["audio_sha256"] != sha256(wav).hexdigest()):
                            raise ValueError(f"Recording differs from receipt: {base}")
                        add(archive, base + ".json", raw)
                        add(archive, base + ".wav", wav)
                    print(task, EXPECTED[task], "verified", flush=True)
            tmp.flush()
            # Publish only a complete archive, never replace a previous backup.
            os.link(tmp.name, output)
    print("Download", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/kimi-spoken-reasoning-L22"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gsm-only", action="store_true")
    args = parser.parse_args()
    name = "kimi-gsm8k-audio.tar.gz" if args.gsm_only else "kimi-audio.tar.gz"
    backup(args.root, args.output or Path("/dev/shm")/name, gsm_only=args.gsm_only)
