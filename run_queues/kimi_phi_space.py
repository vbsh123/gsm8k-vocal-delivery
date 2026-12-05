"""Reclaim backed-up transfers and, only after handoff, downloadable checkpoint weights."""

import hashlib
import json
import shutil
import time
import stat
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

from v2.utils import ROOT, gpu

GIB = 2**30
ANSWER_HEADROOM = GIB // 2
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


def extracted_copy_exists(path):
    """Conservatively require a complete byte-identical local copy in one extraction root."""
    roots = [ROOT, WORKSPACE, ROOT / path.stem, WORKSPACE / path.stem]
    # Ignore directory entries. Unsupported entries or changed files keep the archive.
    if path.suffix == ".zip":
        archive = zipfile.ZipFile(path)
    elif path.suffix == ".tar":
        archive = tarfile.open(path)
    else:
        return False
    checked = 0
    with archive:
        members = (
            archive.infolist() if isinstance(archive, zipfile.ZipFile) else archive
        )
        for member in members:
            if isinstance(member, zipfile.ZipInfo):
                if member.is_dir():
                    continue
                if stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFREG):
                    return False
                name, size = member.filename, member.file_size
            else:
                if member.isdir():
                    continue
                if not member.isfile():
                    return False
                name, size = member.name, member.size
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                return False
            candidates = [
                r
                for r in roots
                if (r / rel).is_file() and (r / rel).stat().st_size == size
            ]
            if not candidates:
                return False
            stream = (
                archive.open(member)
                if isinstance(archive, zipfile.ZipFile)
                else archive.extractfile(member)
            )
            h = hashlib.sha256()
            with stream:
                for block in iter(lambda: stream.read(4 * 1024**2), b""):
                    h.update(block)
            roots = [r for r in candidates if checksum(r / rel) == h.hexdigest()]
            if not roots:
                return False
            checked += 1
    return checked > 0


def clear_transfers(*, audit=False):
    receipts = json.loads((ROOT / "data/phi-transfer-backups.json").read_text())
    for name, (size, expected) in receipts.items():
        path = WORKSPACE / name
        if not path.is_file() or path.is_symlink():
            continue
        if (
            path.stat().st_size != size
            or checksum(path) != expected
            or not extracted_copy_exists(path)
        ):
            print(
                f"Keep {name}: backup and complete local extraction could not both be verified.",
                flush=True,
            )
            continue
        if audit:
            print(
                f"Verified on Phi and laptop: {name} ({size / GIB:.2f} GiB)", flush=True
            )
        else:
            path.unlink()
            print(
                f"Reclaimed {size / GIB:.2f} GiB from verified duplicate {name}",
                flush=True,
            )


def space_needed(cache, installed, *, missing_emotions=False):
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
    # For the missing-style queue, download first and budget real WAV bytes as they arrive.
    headroom = ANSWER_HEADROOM if missing_emotions else 5 * GIB
    return (22.43 + (0 if installed else 13)) * GIB - cached + headroom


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


def wait_for_space(path, needed):
    free = shutil.disk_usage(path).free
    if free < needed:
        print(
            f"Waiting for disk: {free / GIB:.2f} GiB free, {needed / GIB:.2f} GiB needed on {path}.",
            flush=True,
        )
        while shutil.disk_usage(path).free < needed:
            time.sleep(60)


def reserve(cache, installed, evict, *, missing_emotions=False):
    needed = space_needed(cache, installed, missing_emotions=missing_emotions)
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
    wait_for_space(WORKSPACE, needed)


if __name__ == "__main__":
    clear_transfers(audit=True)
