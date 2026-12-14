"""Take a portable snapshot of saved answers, scores and run metadata, without GPU locks."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import zipfile

RESERVE = 1024 ** 3
SKIP_DIRS = {'__pycache__', 'node_modules', 'checkpoints', 'huggingface', 'blobs', 'snapshots'}
REFERENCES = (
    'configs/ifeval-spoken508-split.json',
    'data/diffa-flipped-1k/reference.json.gz', 'data/diffa-flipped-1k/directions.npz',
    'data/diffa-flipped-2048-reference.json.gz', 'data/kimi-spoken-if-source.json.gz',
    'data/kimi-spoken-ifeval-1k-layer-pilot.json.gz', 'data/kimi-spoken-missing-emotions-controls.json',
    'data/ifeval_spoken508_natural_baseline.json',
)
VECTORS = {'direction.pt', 'vectors.pt', 'style-vectors.pt', 'divergence.pt', 'directions.npz'}


def fail(error):
    raise error


def files(root):
    for parent, dirs, names in os.walk(root / 'outputs', onerror=fail):
        base = Path(parent)
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d not in SKIP_DIRS
                         and not (base / d).is_symlink())
        for name in sorted(names):
            if name.startswith('.') or re.search(r'credential|secret|api[-_]?key|access[-_]?token', name, re.I):
                continue
            if not (name.lower().endswith(('.json', '.jsonl', '.json.gz', '.jsonl.gz', '.csv', '.tsv'))
                    or name in VECTORS):
                continue
            path = base / name
            if not path.is_symlink() and path.is_file():
                yield path
    for ref in REFERENCES:
        path = root / ref
        if path.is_file() and not path.is_symlink():
            yield path


def snapshot(path, notes, name, size):
    # Bound reads of append-only files. Atomic replacements keep the opened inode intact.
    with path.open('rb') as src:
        # A replacement between stat and open must not truncate a new JSON file.
        current = os.fstat(src.fileno()).st_size
        if current != size and (path.suffix != '.jsonl' or current < size):
            raise RuntimeError(f'{name} changed size before reading. Retry the snapshot.')
        data = src.read(size)
    if len(data) != size:
        raise RuntimeError(f'{name} changed size while reading. Retry the snapshot.')
    if path.suffix == '.jsonl' and data and not data.endswith(b'\n'):
        tail = data.rsplit(b'\n', 1)[-1]
        if tail.strip():
            try:
                json.loads(tail)
            except (ValueError, UnicodeError):
                notes.append(f'{name} omitted unfinished last line ({len(tail)} bytes)')
                data = data[:-len(tail)]
    return data


def verify(path):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read('snapshot.json'))
        members = archive.infolist()
        if len(members) != len(manifest['sha256']) + 1:
            raise ValueError('Unexpected archive member count')
        for name, digest in manifest['sha256'].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f'Checksum mismatch for {name}')
    return manifest


def backup(root, destination, label):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    label = re.sub(r'[^A-Za-z0-9_.-]', '_', label)
    target = destination / f'if-results-{label}-{stamp}.zip'
    destination.mkdir(parents=True, exist_ok=True)
    rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True)
    notes, hashes, counts = [], {}, Counter()
    manifest = dict(label=label, started_utc=stamp, commit=rev.stdout.strip(), notes=notes,
                    files_by_run=counts, sha256=hashes)
    # Keep the incomplete file out of the download list and never modify experiment files.
    with tempfile.TemporaryDirectory(dir=destination, prefix='.if-results-') as tmp:
        part = Path(tmp) / target.name
        with zipfile.ZipFile(part, 'x', zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            headroom = 0
            for path in files(root):
                rel = path.relative_to(root)
                name = rel.as_posix()
                size = path.stat().st_size
                # Account for the closing ZIP directory and manifest, and periodically
                # recheck available disk while other workers are writing.
                cost = size + size // 100 + 1024 + 2 * len(name.encode())
                if len(hashes) % 128 == 0 or headroom < cost:
                    overhead = part.stat().st_size // 100 + len(hashes) * 1024 + 1024 ** 2
                    headroom = shutil.disk_usage(destination).free - RESERVE - overhead
                if headroom < cost:
                    raise RuntimeError('Stopping to leave 1 GiB for generation. Use --destination on a larger disk.')
                headroom -= cost
                data = snapshot(path, notes, name, size)
                archive.writestr(name, data)
                hashes[name] = hashlib.sha256(data).hexdigest()
                if rel.parts[0] == 'outputs':
                    counts['/'.join(rel.parts[:3 if rel.parts[1] == 'v2' else 2])] += 1
                if len(hashes) % 10000 == 0:
                    print(f'{len(hashes):,} files packed', flush=True)
            if not counts:
                raise RuntimeError('No results found under outputs/')
            archive.writestr('snapshot.json', json.dumps(manifest, indent=1))
        print(f'Verifying {len(hashes):,} files...', flush=True)
        verify(part)
        part.rename(target)
    return target, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', default=socket.gethostname())
    parser.add_argument('--destination', type=Path, default=Path.cwd().parent)
    parser.add_argument('--verify', nargs='+', type=Path, metavar='ZIP')
    args = parser.parse_args()
    if args.verify:
        for path in args.verify:
            print(f"Verified {len(verify(path)['sha256']):,} files in {path}")
        return
    path, manifest = backup(Path.cwd(), args.destination, args.label)
    for note in manifest['notes']:
        print('Warning:', note)
    print(f"Verified {len(manifest['sha256']):,} files across {len(manifest['files_by_run'])} output folders.")
    print(f'Download {path} ({path.stat().st_size / 1024**2:.1f} MiB)')


if __name__ == '__main__':
    main()
