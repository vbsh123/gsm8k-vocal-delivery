"""Collect private generation records for offline regrading. No inference or grading."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
SOURCES = ('ifeval', 'mathif', 'pbif')
EMOTIONS = ('angry', 'happy', 'sad', 'terrified')
TRIPLE = ('neutral', 'natural-angry', 'steered-angry')


def jobs(host):
    if host == 'diffa':
        for task, n in [('diffa-reasoning-numeric-512/math500', 250),
                        ('diffa-bbh-mmlu-written-512/temporal_sequences', 125)]:
            for arm in TRIPLE:
                yield task, arm, n
        yield 'diffa-gsm8k-written-angry660', 'audio-angry', 660
        for task in ['diffa-gsm8k-written-vanilla100',
                     'diffa-reasoning-written-vanilla100/bbh_multistep',
                     'diffa-reasoning-written-vanilla100/math500']:
            yield task, 'neutral', 100
            for emotion in EMOTIONS:
                for arm in ('audio-', 'steered-'):
                    yield task, arm+emotion, 100
    elif host == 'rerun':
        for task, n in [('bbh_multistep', 125), ('math500', 250)]:
            for arm in TRIPLE:
                yield 'diffa-vox-native-512/'+task, arm, n
    else:
        for source in SOURCES:
            for emotion in (EMOTIONS[-1:] if host == 'kimi' else EMOTIONS[:-1]):
                yield 'six-task', f'transfer/gsm8k/from-{source}-{emotion}', 660
        if host == 'kimi':
            plan = base(host)/'ifeval-full271/plan.json'
            if not plan.exists():
                print('Missing composition plan', plan)
                return
            trials = json.loads(plan.read_text())['trials']
            if len(set(t['name'] for t in trials)) != 34:
                raise ValueError('Expected 34 distinct composition settings')
            for trial in trials:
                name = trial['name']
                if Path(name).name != name or name in ('', '.', '..'):
                    raise ValueError(name)
                yield 'ifeval-full271', name, 271


def base(host):
    if host in ('diffa', 'rerun'):
        return ROOT/'outputs'
    return ROOT.parent/'diffa-mix/outputs/diffa-mix-1024'


def records(folder, n):
    scores = folder/'scores.jsonl'
    if scores.is_file():
        rows = [json.loads(line) for line in scores.read_bytes().splitlines() if line.strip()]
    else:
        rows = [json.loads(path.read_bytes()) for path in sorted((folder/'answers').glob('*.json'))]
    keys = set()
    for row in rows:
        q = row['record']['question_id']
        if not q or q in keys or not isinstance(row['response'], str):
            raise ValueError(f'Invalid or repeated response in {folder}: {q}')
        keys.add(q)
    if len(rows) > n:
        raise ValueError(f'Too many answers in {folder}')
    return rows


def export(host):
    root = base(host)
    stem = f'rescore-{host}-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest = ROOT.parent/(stem+'.zip')
    tmp = dest.with_suffix('.partial')
    counts, hashes = {}, {}
    def add(name, data):
        if name not in hashes:
            z.writestr(name, data)
            hashes[name] = sha256(data).hexdigest()
    with ZipFile(tmp, 'x', compression=ZIP_DEFLATED) as z:
        for task, arm, n in jobs(host):
            folder = root/task/arm
            rows = records(folder, n)
            key = f'{task}/{arm}'
            counts[key] = [len(rows), n]
            if len(rows) != n:
                print(key, f'{len(rows)}/{n}')
            if rows:
                add(key+'/answers.jsonl', b''.join((json.dumps(r)+'\n').encode() for r in rows))
                for path in [root/task/'plan.json', folder/'protocol.json', folder/'paired-summary.json']:
                    if path.exists():
                        add(str(path.relative_to(root)), path.read_bytes())
        if not hashes:
            tmp.unlink()
            raise SystemExit('No responses found. Check the host and output directory.')
        z.writestr('manifest.json', json.dumps(dict(host=host, counts=counts, hashes=hashes), indent=2))
    with ZipFile(tmp) as check:
        for name, expected in hashes.items():
            if sha256(check.read(name)).hexdigest() != expected:
                raise ValueError(name)
    tmp.rename(dest)
    total = {'diffa': 34, 'vox': 9, 'kimi': 37, 'rerun': 6}[host]
    print(f'{sum(a==b for a,b in counts.values())}/{total} settings complete, '
          f'{sum(a for a,b in counts.values())} responses. Download {dest}')
    return dest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('host', choices=['diffa', 'vox', 'kimi', 'rerun'])
    export(p.parse_args().host)
