"""Pack research files from the Kimi workspace and verify the delta against local copies."""
import argparse
import gzip
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from v2.utils import ROOT

CATALOG = ROOT / "data/kimi-shutdown-local.sha256.gz"
SWEEP = Path("outputs/kimi-pbif-all-heads-recovery-x1")
RECEIPT = "KIMI-SHUTDOWN-MANIFEST.json"
SKIP_DIRS = {".git", ".cache", "__pycache__", "node_modules", "site-packages", ".hf_home",
             "hf-cache", "hf_cache", "huggingface_cache", ".venv", "venv", "miniconda3",
             "miniforge3", ".ssh", ".aws", ".gnupg", ".config", ".azure", ".nv",
             ".conda", ".mamba", ".local", "lost+found"}
PRIVATE_FILES = {".git-credentials", ".netrc", ".npmrc", ".pypirc", ".bash_history",
                 "id_ed25519", "id_rsa", "credentials.json", "token", "stored_tokens"}


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(2**20), b""):
        h.update(block)
    return h.hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return digest(stream)


def check_sweep(repo):
    base = repo / SWEEP
    missing = [name for name in ("run_config.json", "all-head-vectors.pt", "deliveries.jsonl", "head-results.csv")
               if not (base/name).is_file() or not (base/name).stat().st_size]
    lines = 0
    if (base / "deliveries.jsonl").is_file():
        with (base / "deliveries.jsonl").open("rb") as f:
            lines = sum(1 for line in f if line.strip())
    return dict(missing=missing, generations=lines, expected=15680,
                trio_saved=(base / "best-three.json").is_file())


def workspace_files(workspace, skipped, links):
    def fail(err):
        raise err

    for directory, dirs, files in os.walk(workspace, onerror=fail):
        base = Path(directory)
        regular = set(files)
        for name in sorted(dirs + files):
            path = base / name
            rel = path.relative_to(workspace).as_posix()
            if (name in SKIP_DIRS or name.startswith((".venv-", "models--", "datasets--"))
                    or name in PRIVATE_FILES or name == ".env" or name.startswith(".env.")
                    or name.endswith((".pyc", ".pem", ".key"))
                    or (base == workspace and name.startswith("kimi-shutdown-"))):
                if name in dirs:
                    dirs.remove(name)
                skipped.append(rel)
                continue
            if path.is_symlink():
                links[rel] = os.readlink(path)
                if name in dirs:
                    dirs.remove(name)
                # The target is included at its normal path when inside the workspace.
                if not path.exists() or not path.resolve().is_relative_to(workspace):
                    skipped.append(rel)
                elif path.is_file():
                    yield path, rel
                continue
            if name in regular:
                if path.is_file():
                    yield path, rel
                else:
                    skipped.append(rel)


def referenced_audio(path):
    # Run plans contain both nested experimental records and their audio provenance.
    def refs(obj):
        if isinstance(obj, dict):
            for k,v in obj.items():
                if k == "audio_sha256" and isinstance(v,str) and len(v) == 64:
                    yield v
                elif isinstance(v, (list,dict)):
                    yield from refs(v)
        elif isinstance(obj, list):
            for item in obj:
                yield from refs(item)
    with path.open() as f:
        if path.suffix == ".jsonl":
            for line in f:
                if line.strip():
                    yield from refs(json.loads(line))
        else:
            yield from refs(json.load(f))


def archived_audio(workspace, entries, missing):
    """Resolve any remaining references whose only copy is inside a transfer bundle."""
    found, seen = {}, set()
    extensions = (".wav", ".flac", ".mp3", ".m4a", ".ogg")
    for rel, (sha, _, _) in entries.items():
        if not missing:
            break
        if sha in seen or not rel.lower().endswith((".zip", ".tar", ".tgz", ".tar.gz")):
            continue
        seen.add(sha)
        if rel.lower().endswith(".zip"):
            with zipfile.ZipFile(workspace / rel) as arc:
                for item in arc.infolist():
                    if item.filename.lower().endswith(extensions):
                        with arc.open(item) as stream:
                            h = digest(stream)
                        if h in missing:
                            found[h] = [rel, item.filename]
                            missing.pop(h)
                    if not missing:
                        break
        else:
            with tarfile.open(workspace / rel, "r|*") as arc:
                for item in arc:
                    if item.isfile() and item.name.lower().endswith(extensions):
                        h = digest(arc.extractfile(item))
                        if h in missing:
                            found[h] = [rel, item.name]
                            missing.pop(h)
                    if not missing:
                        break
    return found


def snapshot_stat(path):
    s = path.stat()
    return s.st_ino, s.st_size, s.st_mtime_ns


def environment(repo):
    versions = {}
    for python in {Path(sys.executable), repo / ".venv-diffa/bin/python", Path("/venv/kimi-audio/bin/python")}:
        if python.is_file():
            result = subprocess.run([str(python), "-m", "pip", "--disable-pip-version-check",
                                     "list", "--format=json"], text=True, capture_output=True)
            versions[str(python)] = json.loads(result.stdout) if result.returncode == 0 else result.stderr
    return versions


def pack(workspace, repo, known):
    workspace = workspace.resolve()
    repo = repo.resolve()
    if repo == workspace or not repo.is_relative_to(workspace):
        raise ValueError("Expected the research checkout inside /workspace.")
    sweep_status = check_sweep(repo)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = workspace / f"kimi-shutdown-{stamp}.tar.gz"
    tmp = archive.with_suffix(".partial")
    entries, stored, skipped, links, audio = {}, {}, [], {}, {}
    sweep = (repo / SWEEP).relative_to(workspace).as_posix() + "/"
    stamps = {}
    packages = environment(repo)
    try:
        with tarfile.open(tmp, "x:gz", compresslevel=1, dereference=True) as output:
            for path, rel in workspace_files(workspace, skipped, links):
                before = snapshot_stat(path)
                sha = file_sha(path)
                # Keep all final sweep files directly accessible in the archive.
                if rel.startswith(sweep) or (sha not in known and sha not in stored):
                    output.add(path, arcname=rel, recursive=False)
                    stored[sha] = rel
                    location = rel
                else:
                    location = stored.get(sha, "@local")
                entries[rel] = [sha, before[1], location]
                if repo in path.parents and path.name in {"run_config.json", "plan.json", "plan.jsonl"}:
                    for h in referenced_audio(path):
                        audio.setdefault(h, rel)
                stamps[rel] = before
                if snapshot_stat(path) != before:
                    raise RuntimeError(f"File changed during backup: {rel}. Retry after writes finish.")
                if len(entries) % 1000 == 0:
                    print(f"Checked {len(entries):,} files.", flush=True)
            recorded = {r[0] for r in entries.values()}
            missing = {h:p for h,p in audio.items() if h not in recorded and h not in known}
            in_archives = archived_audio(workspace, entries, missing)
            final_links = {}
            if ({rel:snapshot_stat(path) for path,rel in workspace_files(workspace, [], final_links)} != stamps
                    or final_links != links):
                raise RuntimeError("Workspace files changed during export. Finish active writes and retry.")
            receipt = dict(version=1, sweep=sweep_status, packages=packages, hostname=socket.gethostname(), workspace=str(workspace),
                           repo=repo.relative_to(workspace).as_posix(),
                           commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip(),
                           files=entries, links=links, excluded=skipped, unresolved_audio=missing,
                           audio_in_archives=in_archives, audio_local_only=sorted((set(audio) & known) - recorded))
            buf = json.dumps(receipt).encode()
            info = tarfile.TarInfo(RECEIPT)
            info.size = len(buf)
            output.addfile(info, io.BytesIO(buf))
        tmp.rename(archive)
    finally:
        tmp.unlink(missing_ok=True)
    checksum = file_sha(archive)
    sidecar = archive.with_name(archive.name + ".sha256")
    sidecar.write_text(f"{checksum}  {archive.name}\n")
    print(f"{len(entries):,} workspace files indexed. {len(missing)} unresolved referenced audio hashes.")
    print(f"Download {archive}\nDownload {sidecar}\nSHA-256 {checksum}")
    if missing:
        print("Review unresolved_audio in the manifest before retiring the pod.")


def verify(archive, downloads):
    sidecar = archive.with_name(archive.name + ".sha256")
    if file_sha(archive) != sidecar.read_text().split()[0]:
        raise ValueError("Downloaded archive SHA-256 mismatch.")
    packed = {}
    manifest = None
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if not member.isfile() or member.name in packed:
                raise ValueError(f"Unexpected archive entry: {member.name}")
            source = stream.extractfile(member)
            if member.name == RECEIPT:
                manifest = json.load(source)
            else:
                packed[member.name] = (digest(source), member.size)
    if not manifest:
        raise ValueError("Missing shutdown manifest.")
    local_map = downloads / "emotional-audio/10-instruction-following/04-provenance/kimi-shutdown-local-files.json"
    local = json.loads(local_map.read_text())
    cached = set()
    needed = set(manifest["audio_local_only"])
    for name,(sha,size,location) in manifest["files"].items():
        if location == "@local":
            needed.add(sha)
        elif packed.get(location) != (sha,size):
            raise ValueError(f"Archive payload mismatch: {name}")
    for sha in sorted(needed):
        p = downloads / local[sha]
        if file_sha(p) != sha:
            raise ValueError(f"Local dependency changed: {p}")
        cached.add(sha)
    print(f"Verified {len(manifest['files']):,} indexed paths, {len(packed):,} payloads, "
          f"{len(cached):,} existing local hashes.")
    sweep = manifest["sweep"]
    if sweep["missing"] or sweep["generations"] != sweep["expected"]:
        raise ValueError(f"Incomplete ×1 sweep in archive: {sweep}")
    if manifest["unresolved_audio"]:
        print("First missing hashes and their referring plans:", list(manifest["unresolved_audio"].items())[:8])
        raise ValueError(f"{len(manifest['unresolved_audio'])} unresolved audio references. Keep the pod available.")
    print("Archive and indexed local dependencies verified; zero unresolved plan audio hashes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    pack_args = subs.add_parser("pack")
    pack_args.add_argument("--workspace", type=Path, default=Path("/workspace"))
    check_args = subs.add_parser("verify")
    check_args.add_argument("archive", type=Path, nargs="?", help="Default: most recent shutdown archive in Downloads")
    check_args.add_argument("--downloads", type=Path, default=Path("/mnt/c/users/user/Downloads"))
    args = parser.parse_args()
    if args.action == "pack":
        with gzip.open(CATALOG, "rt") as f:
            pack(args.workspace, ROOT, set(f.read().splitlines()))
    else:
        archive = args.archive
        if archive is None:
            archives = sorted(args.downloads.glob("kimi-shutdown-*.tar.gz"))
            if not archives:
                parser.error(f"No downloaded Kimi shutdown archive in {args.downloads}.")
            archive = archives[-1]
        print(f"Checking {archive}", flush=True)
        verify(archive, args.downloads)
