"""Reclaim backed-up transfers and, only after handoff, downloadable checkpoint weights."""

import hashlib
import json
import shutil
import time
from urllib.request import urlopen

from v2.utils import ROOT, gpu

GIB = 2**30
WORKSPACE = ROOT.parent
HUB = WORKSPACE / ".hf_home/hub"
# Pinned Kimi text/input snapshots total 22.43 GiB. The fresh-install estimate also
# allows for the isolated Torch environment, wheel staging, imported WAVs and answers.
KIMI = {
    "moonshotai--Kimi-Audio-7B-Instruct": "9a82a84c37ad9eb1307fb6ed8d7b397862ef9e6b",
    "THUDM--glm-4-voice-tokenizer": "a5f2404e63c84e92f5238908e1706316324ebafa",
}


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def clear_transfers():
    receipts = json.loads((ROOT / "data/phi-transfer-backups.json").read_text())
    for name, (size, expected) in receipts.items():
        path = WORKSPACE / name
        if path.is_file() and not path.is_symlink() and path.stat().st_size == size:
            if checksum(path) == expected:
                path.unlink()
                print(
                    f"Reclaimed {size / GIB:.2f} GiB from backed-up {name}", flush=True
                )


def space_needed(cache, installed):
    present = set()
    for model, rev in KIMI.items():
        snapshot = cache / "hub" / ("models--" + model) / "snapshots" / rev
        for path in snapshot.rglob("*"):
            if path.is_file() and path.relative_to(snapshot).parts[0] not in (
                "audio_detokenizer",
                "vocoder",
            ):
                present.add(path.resolve())
    cached = min(sum(p.stat().st_size for p in present), 22.43 * GIB)
    return (22.43 + (0 if installed else 13) + 5) * GIB - cached


def reclaim_weights(repo, required):
    """Remove only locally verified, publicly available weight blobs from named models."""
    folder = HUB / ("models--" + repo.replace("/", "--"))
    snapshots = folder / "snapshots"
    if not snapshots.is_dir():
        return
    for snapshot in sorted(snapshots.iterdir()):
        rev = snapshot.name
        if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
            continue
        url = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
        with urlopen(url, timeout=40) as stream:
            info = json.load(stream)
        if info["sha"] != rev:
            raise ValueError(f"Unexpected upstream revision for {repo}")
        for item in info["siblings"]:
            if shutil.disk_usage(WORKSPACE).free >= required:
                return
            name = item["rfilename"]
            if not name.endswith((".safetensors", ".bin", ".pt", ".pth")):
                continue
            digest = item.get("lfs", {}).get("sha256", "")
            if len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
                continue
            blob = folder / "blobs" / digest
            link = snapshot / name
            if (
                blob.is_symlink()
                or not blob.is_file()
                or not link.is_symlink()
                or link.resolve() != blob.resolve()
                or blob.stat().st_size != item["size"]
            ):
                continue
            if checksum(blob) == digest:
                blob.unlink()
                print(
                    f"Evicted {repo}/{name} ({item['size'] / GIB:.2f} GiB).", flush=True
                )


def reserve(cache, installed, evict):
    needed = space_needed(cache, installed)
    free = shutil.disk_usage(WORKSPACE).free
    if free < needed and evict:
        with gpu():
            for repo in (
                "microsoft/Phi-4-multimodal-instruct",
                "zhoujiaming777/DIFFA-2",
                "openai/whisper-large-v3",
            ):
                if shutil.disk_usage(WORKSPACE).free < needed:
                    reclaim_weights(repo, needed)
    free = shutil.disk_usage(WORKSPACE).free
    if free < needed:
        print(
            f"{free / GIB:.1f} GiB free; estimated {needed / GIB:.1f} GiB needed. "
            "Queue will wait for more space.",
            flush=True,
        )

    while shutil.disk_usage(WORKSPACE).free < needed:
        time.sleep(60)
