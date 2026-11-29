"""Export instruction-following experiment evidence missing from the local archive."""
import argparse
import csv
import hashlib
import json
import os
import socket
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
import importlib.metadata as meta
from contextlib import ExitStack
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('machine', choices=['original', 'phi', 'kimi'])
ap.add_argument('--destination', type=Path, default=Path('/workspace'))
ap.add_argument('--inventory-only', action='store_true')
args = ap.parse_args()
root = Path.cwd().resolve()
if not (root / 'pbif.sh').is_file():
    sys.exit('Run from the gsm8k-vocal-delivery repository.')
tags = ('ifeval', 'pbif', 'ifbench', 'mathif', 'collie')
skip = {'.git', '__pycache__', '.venv', 'site-packages', 'node_modules', 'wandb', '.cache'}
exts = set('.json .jsonl .ndjson .yaml .yml .toml .txt .md .csv .tsv .pt .pth .npz .npy .pkl .safetensors .wav .flac .mp3 .ogg .m4a .sha256 .patch .log .py .sh .parquet .jsonlines .jinja .jinja2'.split())
audio = set('.wav .flac .mp3 .ogg .m4a'.split())
inventory = Path(__file__).resolve().parent / 'data' / 'instruction-following-archive.sha256'
known = set(inventory.read_text().splitlines())
stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
dest = args.destination / f'if-evidence-{args.machine}-{stamp}'
dest.mkdir(parents=True, exist_ok=False)

def visit(p):
    if p.is_file():
        yield p
        return
    if not p.is_dir():
        return
    for d, dirs, fs in os.walk(p):
        dirs[:] = [n for n in dirs if n not in skip and (not n.startswith('.')) and (not (Path(d) / n).is_symlink())]
        for n in fs:
            f = Path(d) / n
            if f.suffix.lower() in exts and (not n.startswith('.')):
                yield f

def relevant(n):
    return any((x in n.lower() for x in tags))
targets = set()
roots = []

def include(p):
    if p.exists():
        roots.append(str(p))
        targets.update(visit(p))
for p in Path('outputs').glob('*'):
    if relevant(p.name) and (not p.name.startswith(('phi4-', 'moss-', 'minicpm-'))) and (p.is_dir() or p.suffix.lower() in exts):
        include(p)
for pattern in ['outputs/emotion-block-night/*/ifeval', 'outputs/*winners/ifeval', 'outputs/*remaining/ifeval', 'outputs/missing-emotion-audio/ifeval', 'outputs/*/ifeval', 'outputs/jenny-terrified-ifeval/*', 'inputs/flipped-steering', 'configs/*', 'data/*', 'external/*', 'outputs/mathif-release', 'outputs/ifbench-release']:
    for p in Path().glob(pattern):
        if pattern in ('configs/*', 'data/*', 'external/*') and (not relevant(p.name)):
            continue
        include(p)

def git(*cmd):
    return subprocess.run(['git', *cmd], capture_output=True, text=True, check=True).stdout.strip()
for n in git('ls-files').splitlines():
    p = Path(n)
    if p.is_file() and (p.suffix in {'.py', '.sh'} or p.name.startswith('requirements') or p.name in {'pyproject.toml', 'uv.lock'}):
        targets.add(p)
references = set()
errors = []

def readrefs(p):

    def scan(x):
        if isinstance(x, dict):
            h = x.get('audio_sha256')
            name = x.get('audio_file')
            if isinstance(h, str) and len(h) == 64:
                references.add((str(p), h, str(name or '')))
            for v in x.values():
                if isinstance(v, (dict, list)):
                    scan(v)
        elif isinstance(x, list):
            for v in x:
                scan(v)
    try:
        with p.open() as f:
            if p.suffix == '.json':
                scan(json.load(f))
            else:
                for l in f:
                    if l.strip():
                        scan(json.loads(l))
    except (OSError, ValueError) as e:
        errors.append((str(p), str(e)))
for p in sorted(targets):
    if p.suffix in {'.json', '.jsonl'} and (p.name in {'run_config.json', 'job.json', 'protocol.json', 'plan.jsonl'} or 'scored' in p.name or p.name in {'deliveries.jsonl', 'results.jsonl'}):
        readrefs(p)
for _, h, name in references:
    if h in known or not name:
        continue
    p = Path(name)
    if p.suffix.lower() not in audio:
        continue
    if p.is_absolute() and p.is_relative_to(root):
        p = p.relative_to(root)
    if p.is_file() and (p.resolve().is_relative_to(root) or p.resolve().is_relative_to(Path('/workspace'))):
        targets.add(p)

def fingerprint(p):
    s = p.stat()
    return (s.st_size, s.st_mtime_ns, s.st_ino)

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def kind(p):
    if p.suffix.lower() in audio:
        return 'audio'
    if p.suffix.lower() in {'.pt', '.pth', '.safetensors', '.pkl', '.npz', '.npy'}:
        return 'vectors' if 'vector' in p.name or 'fit' in p.name or p.name == 'sad.pt' else 'captures'
    return 'results'
seen = {}
totals = {}
entries = []
found = set()
archive_name = dest.name + '.tar.gz'
partial = dest / (archive_name + '.partial')
with ExitStack() as stack:
    out = None if args.inventory_only else stack.enter_context(tarfile.open(partial, 'w:gz', compresslevel=1))
    for p in sorted(targets):
        try:
            if p.is_symlink() and (not (p.resolve().is_relative_to(root) or p.resolve().is_relative_to(Path('/workspace')))):
                continue
            before = fingerprint(p)
            h = digest(p)
            if before != fingerprint(p):
                errors.append((str(p), 'changed during hashing; retry later'))
                continue
            try:
                n = p.resolve().relative_to(root).as_posix()
            except ValueError:
                n = 'referenced-audio/' + p.name
            if p.suffix.lower() in audio:
                found.add(h)
            k = kind(p)
            if h in known:
                status = 'verified in local inventory'
            elif h in seen:
                status = 'same bytes as ' + seen[h]
            else:
                member = f'{k}/{h[:12]}/{n}'
                if not args.inventory_only:
                    with p.open('rb') as source:
                        info = tarfile.TarInfo(member)
                        info.size = before[0]
                        info.mtime = before[1] // 1000000000
                        info.mode = 420
                        checksum = hashlib.sha256()

                        class Reader:

                            def read(self, size):
                                buf = source.read(size)
                                checksum.update(buf)
                                return buf
                        out.addfile(info, Reader())
                        if checksum.hexdigest() != h:
                            raise RuntimeError(f'{p} changed during export. Rerun after the job finishes: {dest}')
                status = ('would pack ' if args.inventory_only else 'packed ') + member
                totals[k] = totals.get(k, 0) + before[0]
                seen[h] = status
            entries.append((str(p), before[0], h, k, status))
        except (FileNotFoundError, PermissionError) as e:
            errors.append((str(p), str(e)))

    def writecsv(name, header, rows):
        with (dest / name).open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
    writecsv('manifest.csv', ['remote_path', 'bytes', 'sha256', 'category', 'location'], entries)
    writecsv('unresolved-audio.csv', ['reference', 'expected_sha256', 'original_path'], sorted((r for r in references if r[1] not in known and r[1] not in found)))
    writecsv('read-errors.csv', ['path', 'detail'], errors)
    versions = {s: next((d.version for d in meta.distributions() if d.metadata.get('Name', '').lower() == s), None) for s in ['torch', 'transformers', 'numpy', 'scipy', 'accelerate', 'langdetect', 'nltk']}
    receipt = dict(machine=args.machine, hostname=socket.gethostname(), timestamp=stamp, repo_commit=git('rev-parse', 'HEAD'), modified_tracked=git('diff', 'HEAD', '--name-only'), python=sys.version, packages=versions, roots=sorted(set(roots)), unique_new_bytes=totals, inventory_only=args.inventory_only)
    (dest / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if out is not None:
        for name in ['manifest.csv', 'unresolved-audio.csv', 'read-errors.csv', 'receipt.json']:
            out.add(dest / name, arcname=name, recursive=False)
if not args.inventory_only:
    partial.rename(dest / archive_name)
(dest / 'SHA256SUMS').write_text(''.join((f'{digest(p)}  {p.name}\n' for p in sorted(dest.iterdir()) if p.is_file() and p.name != 'SHA256SUMS')))
print(dest)
print('Unique new uncompressed GiB:', {k: round(v / 2 ** 30, 3) for k, v in totals.items()})
print('Unresolved distinct referenced audio hashes:', len({h for _, h, _ in references if h not in known and h not in found}), '; read errors:', len(errors))
print('Download:', dest / archive_name if not args.inventory_only else dest / 'manifest.csv')
print('Checksum:', dest / 'SHA256SUMS')
