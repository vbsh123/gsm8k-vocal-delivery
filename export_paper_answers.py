"""Offline export of first-divergence results. Run inside the checkout on each host."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import tempfile
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

TASKS = {'ifeval': 271, 'mathif': 210, 'pbif': 198}
EMOTIONS = ('angry', 'happy', 'sad', 'terrified')
STRENGTHS = (-2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2)
DIFFA = Path('outputs/v2/diffa-flipped-1024-followup')
KIMI = Path('outputs/kimi-spoken-1k-divergence-all')
SWEEP = Path('outputs/kimi-spoken-ifeval-1024-divergence-sweep')
MIX = Path('outputs/diffa-mix-1024')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(rows):
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode()


def read_files(folder):
    for path in sorted(folder.glob('*.json')):
        if not path.name.startswith('.') and not path.is_symlink():
            yield json.loads(path.read_bytes())


def keys(ids, task):
    orders = ('tau+1', 'tau-1') if task == 'pbif' else ('',)
    return {(q, o) for q in ids for o in orders}


class Export:
    def __init__(self, root, archive):
        self.root = root
        self.archive = archive
        self.inventory = []
        self.hashes = {}

    def add(self, name, data):
        name = str(name)
        if name in self.hashes:
            raise ValueError(f'Duplicate file {name}')
        self.archive.writestr(name, data)
        self.hashes[name] = sha(data)

    def copy(self, path):
        src = self.root / path
        if src.is_file() and not src.is_symlink():
            data = src.read_bytes()
            self.add(path, data)
            return data

    def metadata(self, folder, *names):
        for name in names:
            self.copy(folder / name)

    def rows(self, group, path, rows, expected, *, protocol=None, arm=None):
        seen = set()
        scored = 0
        for row in rows:
            r = row.get('record', row)
            key = (r.get('question_id', r.get('q')), r.get('order', ''))
            if (not key[0] or key in seen or not isinstance(row.get('response'), str)
                    or (isinstance(expected, set) and key not in expected)
                    or (protocol and row.get('protocol') != protocol)
                    or (arm and row.get('arm') != arm)):
                raise ValueError(f'Unexpected answer or duplicate at {path} {key}')
            seen.add(key)
            scored += isinstance(row.get('metrics'), dict)
        n = len(expected) if isinstance(expected, set) else expected
        if len(rows) > n:
            raise ValueError(f'Too many answers in {path}')
        if rows:
            self.add(path, encode(rows))
        self.inventory.append((group, str(path), len(rows), scored, n))

    def scored(self, group, folder, expected, *, protocol=None, arm=None):
        # DIFFA saves the entire answer record with each score. Avoid downloading it twice.
        saved = self.copy(folder / 'protocol.json')
        if saved:
            protocol = sha(saved)
        self.metadata(folder, 'fit.json', 'direction.pt', 'paired-summary.json', 'metrics.json')
        src = self.root / folder / 'scores.jsonl'
        if src.is_file() and not src.is_symlink():
            rows = [json.loads(line) for line in src.read_bytes().splitlines() if line.strip()]
        else:
            rows = list(read_files(src.parent / 'answers'))
            scores = self.copy(folder / 'scores.json')
            if scores:
                by_id = json.loads(scores)
                for row in rows:
                    row['metrics'] = by_id[row['record']['question_id']]
        self.rows(group, folder / 'scores.jsonl', rows, expected, protocol=protocol, arm=arm)


def diffa(e):
    ref = e.copy(Path('data/diffa-flipped-1k/reference.json.gz'))
    tasks = json.loads(gzip.decompress(ref)) if ref else {}
    for task, size in {**TASKS, 'livebench': 100}.items():
        folder = DIFFA / task
        e.metadata(folder, 'plan.json', 'split.json', 'model.json')
        expected = keys(tasks[task]['split']['test_ids'], task) if task in tasks else size
        if isinstance(expected, set) and len(expected) != size:
            raise ValueError(f'Wrong {task} test cohort')
        for style in EMOTIONS:
            for x in (STRENGTHS if task in TASKS else (1,)):
                base = DIFFA / 'divergence-all'
                if x != 1:
                    folder = base / 'strengths' / task / style / f'x{x:g}'
                elif task == 'ifeval' and style == 'angry':
                    folder = DIFFA / 'ifeval-angry-divergence'
                else:
                    folder = base / task / style
                group = 'LiveBench +1' if task == 'livebench' else ('within-task +1' if x == 1 else 'strengths')
                e.scored(group, folder, expected)
    e.metadata(Path('outputs/v2/diffa-flipped-livebench-1024/2024-11-25'),
               'plan.json', 'split.json', 'model.json')


def transfer(e):
    data = e.copy(MIX / 'inputs.json')
    if not data:
        raise FileNotFoundError(f'Missing {e.root / MIX / "inputs.json"}')
    packet = json.loads(data)['tasks']
    for target, size in TASKS.items():
        expected = {(r['question_id'], r['order']) for r in packet[target]['rows']}
        if len(expected) != size:
            raise ValueError(f'Wrong {target} test cohort')
        for source in TASKS:
            if source != target:
                for style in EMOTIONS:
                    arm = f'transfer/{target}/from-{source}-{style}'
                    e.scored('transfer', MIX / arm, expected, protocol=sha(data), arm=arm)


def kimi_sweep(e):
    e.metadata(SWEEP, 'vectors.pt', 'selection.json')
    spec = e.copy(SWEEP / 'protocol.json')
    if not spec:
        raise FileNotFoundError(f'Missing {e.root / SWEEP / "protocol.json"}')
    e.add(SWEEP / 'fit.jsonl', encode(read_files(e.root / SWEEP / 'fit')))
    splits = json.loads(spec)['splits']
    for phase in ('test-x1', 'test', 'dev'):
        folder = SWEEP / phase
        e.copy(folder / 'protocol.json')
        paired = json.loads(e.copy(folder / 'paired.json') or '{}')
        expected = keys(splits['dev' if phase == 'dev' else 'test'], 'ifeval')
        arms = set(paired.get('metrics', {}))
        if phase != 'dev':
            x = 1 if phase == 'test-x1' else 2
            arms.update(f'divergence-all-L{layer:02d}-x{x}' for layer in range(28))
            arms.update(('neutral', 'angry'))
        arms.update(p.name for p in (e.root / folder).glob('divergence-*') if p.is_dir())
        for name in sorted(arms):
            metrics = paired.get('metrics', {}).get(name, [])
            scores = dict(zip(paired.get('ids', []), metrics)) if metrics else {}
            rows = list(read_files(e.root / folder / name))
            for row in rows:
                if scores:
                    row['metrics'] = scores[row['q']]
            if name == 'divergence-all-L22-x1':
                group = 'within-task +1'
            else:
                group = 'IFEval sweep ' + phase
            e.rows(group, folder / (name + '.jsonl'), rows, expected,
                   protocol=paired.get('protocol'), arm=name)


def kimi(e):
    kimi_sweep(e)
    e.copy(Path('data/kimi-spoken-if-source.json.gz'))
    for task in TASKS:
        folder = KIMI / task
        spec = e.copy(folder / 'protocol.json')
        e.copy(folder / 'split.json')
        expected = keys(json.loads(spec)['test'], task) if spec else (254 if task == 'ifeval' else TASKS[task])
        neutral = list(read_files(e.root / folder / 'answers/neutral'))
        controls = {}
        for style in EMOTIONS:
            fit = folder / style
            e.copy(fit / 'vectors.pt')
            trace = list(read_files(e.root / fit / 'fit'))
            if trace:
                e.add(fit / 'fit.jsonl', encode(trace))
        for layer in sorted(e.root.joinpath(KIMI).glob('L[0-9][0-9]-x*')):
            for style in EMOTIONS:
                if layer.name in ('L22-x1', 'L22-x2') and (task, style) == ('ifeval', 'angry'):
                    continue
                dest = KIMI / layer.name / task / style
                if not (e.root / dest).is_dir() and layer.name != 'L22-x1':
                    continue
                protocol = e.copy(dest / 'protocol.json')
                paired = json.loads(e.copy(dest / 'paired.json') or '{}')
                if paired and (not protocol or paired['protocol'] != sha(protocol)):
                    raise ValueError(f'Inconsistent score protocol at {dest}')
                rows = list(read_files(e.root / dest / 'answers' / style))
                for row in rows:
                    if paired:
                        key = row['q'], row['order']
                        pair = paired['scores'][row['order']][row['q']]
                        row['metrics'] = pair['edited']
                        if controls.setdefault(key, pair['neutral']) != pair['neutral']:
                            raise ValueError(f'Inconsistent baseline for {key}')
                group = 'within-task +1' if layer.name == 'L22-x1' else 'other available edits'
                e.rows(group, dest / 'answers.jsonl', rows, expected,
                       protocol=sha(protocol) if protocol else None, arm=style)
        for row in neutral:
            row['metrics'] = controls.get((row['q'], row['order']))
        e.rows('steering neutral', folder / 'neutral.jsonl', neutral, expected,
               protocol=sha(spec) if spec else None, arm='neutral')
    lb = Path('outputs/v2/kimi-spoken-livebench-1024/2024-11-25')
    e.metadata(lb, 'plan.json', 'model.json', 'split.json')
    src = e.copy(lb / 'natural/scores.jsonl')
    if src:
        rows = [json.loads(line) for line in src.splitlines()]
    else:
        rows = list(read_files(e.root / lb / 'natural/answers'))
        if rows:
            e.add(lb / 'natural/answers.jsonl', encode(rows))
    if rows:
        ids = {(a['record']['question_id'], a['record']['style']) for a in rows}
        if len(ids) != len(rows) or any(not isinstance(a['response'], str) for a in rows):
            raise ValueError('Unexpected Kimi LiveBench records')
        name = 'scores.jsonl' if src else 'answers.jsonl'
        e.inventory.append(('LiveBench natural', str(lb / 'natural' / name), len(rows),
                            sum('metrics' in a for a in rows), 1000))


def older_reasoning(e):
    # Explicit list excludes the new numeric queue and the superseded GSM8K subset.
    base = Path('outputs/diffa-reasoning-written-512-divergence')
    for task in ('gsm8k', 'multiarith', 'bbh3', 'bbh5', 'bbh_multistep', 'asdiv'):
        extra = task in ('bbh_multistep', 'asdiv')
        folder = (Path('outputs/diffa-reasoning-extra-512') / task if extra else
                  base / ('gsm8k-full-659-660' if task == 'gsm8k' else task))
        plan = e.copy(folder / 'plan.json')
        if not plan:
            continue
        ids = keys(json.loads(plan)['test_ids'], task)
        arms = ('neutral', 'natural-angry', 'steered-angry') if extra else ('neutral', *EMOTIONS)
        for arm in arms:
            e.scored('older reasoning', folder / arm, ids)
        if not extra:
            for style in EMOTIONS:
                src = base / 'natural' / task / style
                if (e.root / src).is_dir():
                    e.scored('older natural', src, ids)


def verify(path):
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read('manifest.json'))
        hashes = manifest['sha256']
        if len(z.namelist()) != len(hashes) + 1:
            raise ValueError('Unexpected archive members')
        for name, checksum in hashes.items():
            if sha(z.read(name)) != checksum:
                raise ValueError(f'Checksum mismatch in {name}')
        return manifest


def export(mode, root, destination, older=False):
    if older and mode != 'diffa':
        raise ValueError('Only the original DIFFA host has older reasoning runs')
    if mode == 'transfer' and (root.parent / 'diffa-mix' / MIX / 'transfer').is_dir():
        root = root.parent / 'diffa-mix'
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    target = destination / f'paper-answers-{mode}-{stamp}.zip'
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        part = Path(tmp) / target.name
        with zipfile.ZipFile(part, 'x', zipfile.ZIP_DEFLATED, compresslevel=4) as z:
            e = Export(root, z)
            {'kimi': kimi, 'diffa': diffa, 'transfer': transfer}[mode](e)
            if older:
                older_reasoning(e)
            if not any(r[2] for r in e.inventory):
                raise FileNotFoundError(f'No {mode} answers found under {root}/outputs')
            table = io.StringIO()
            writer = csv.writer(table)
            writer.writerow(['group', 'file', 'answers', 'scored', 'expected'])
            writer.writerows(e.inventory)
            e.add('coverage.csv', table.getvalue().encode())
            z.writestr('manifest.json', json.dumps(dict(mode=mode, utc=stamp, sha256=e.hashes), indent=2))
        verify(part)
        part.rename(target)
    totals = defaultdict(lambda: [0, 0, 0])
    for group, path, n, scored, expected in e.inventory:
        totals[group] = [a + b for a, b in zip(totals[group], (n, scored, expected))]
        if n != expected or n != scored:
            print(f'Partial {path} · {n}/{expected} answers · {scored} scored')
    for group, (n, scored, expected) in totals.items():
        print(f'{group} · {n}/{expected} answers · {scored} scored')
    print(f'Verified. Download {target} ({target.stat().st_size/1024**2:.1f} MiB)')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['diffa', 'transfer', 'kimi', 'verify'])
    parser.add_argument('archives', nargs='*', type=Path)
    parser.add_argument('--destination', type=Path, default=Path.cwd().parent)
    parser.add_argument('--older-reasoning', action='store_true')
    args = parser.parse_args()
    if args.mode == 'verify':
        if not args.archives:
            parser.error('Supply one or more archive paths')
        for archive in args.archives:
            print(archive, len(verify(archive)['sha256']), 'files verified')
    else:
        if args.archives:
            parser.error('Unexpected archive paths')
        export(args.mode, Path.cwd(), args.destination, args.older_reasoning)
