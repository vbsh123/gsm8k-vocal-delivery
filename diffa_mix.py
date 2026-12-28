"""Portable written DIFFA-2 transfer and composition with the fitted 1k divergence vectors."""
import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from importlib import import_module
from itertools import combinations, permutations
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from v2.scoring import paired, paired_mean
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, read_rows, write_json

TASKS = ('ifeval', 'mathif', 'pbif')
SIZES = dict(ifeval=271, mathif=210, pbif=198)
STYLES = ('angry', 'happy', 'sad', 'terrified')
OUT = ROOT / 'outputs/diffa-mix-1024'
INPUTS = OUT / 'inputs.json'
WAV = OUT / 'neutral.wav'
NEUTRAL = 'ccd4fc8029efb43bc2ecb2c35260492ff0818c14ef9894e7269284a88c6e36e0'
LAYER = 31


@dataclass(frozen=True)
class Arm:
    target: str
    source: str
    first: str
    second: str = ''  # signed, e.g. -sad

    @property
    def name(self):
        if self.second:
            return f'compose/{self.target}/{self.first}{self.second}'
        return f'transfer/{self.target}/from-{self.source}-{self.first}'

    @property
    def controls(self):
        return ['neutral', '+' + self.first] + ([self.second] if self.second else [])

    def vector(self, data):
        import torch
        vectors = data[self.source]['vectors']
        result = torch.tensor(vectors[self.first]['values'], dtype=torch.float32)
        if self.second:
            b = torch.tensor(vectors[self.second[1:]]['values'], dtype=torch.float32)
            result = result + b if self.second[0] == '+' else result - b
        if result.shape != (4096,) or not result.isfinite().all() or not result.any():
            raise ValueError(f'Invalid direction for {self.name}')
        return result


def schedule(phase, shard):
    # Every block costs one pass over the same 679 target inputs.
    blocks = []
    if phase in ('all', 'transfer'):
        for style in STYLES:
            for offset in (1, 2):
                blocks.append([Arm(t, TASKS[(i + offset) % 3], style) for i, t in enumerate(TASKS)])
    if phase in ('all', 'compose'):
        for op, pairs in [('+', combinations(STYLES, 2)), ('-', permutations(STYLES, 2))]:
            for a, b in pairs:
                blocks.append([Arm(t, t, a, op + b) for t in TASKS])
    index, count = map(int, shard.split('/'))
    if not 1 <= index <= count <= len(blocks):
        raise ValueError(f'Expected a shard such as 1/2 or 2/2, up to {len(blocks)} workers')
    return [arm for block in blocks[index - 1::count] for arm in block]


def capture(d, data):
    import torch
    rows = data.rows('test_ids')
    expected = {d.row_id(r): r for r in rows}
    task = data.task
    if len(expected) != SIZES[task] or len(rows) != len(expected) or digest(data.paths['neutral']) != NEUTRAL:
        raise ValueError(f'Wrong held-out inputs for {task}')
    vectors = {}
    controls = {'neutral': [data.ref['scores'][k] for k in expected]}
    for style in STYLES:
        path = d.folder(task, style) / 'direction.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        vector = saved['direction']
        if (saved['protocol'] != data.protocol(style) or vector.shape != (4096,)
                or not vector.isfinite().all() or not vector.any()):
            raise ValueError(f'Invalid direction in {path}')
        sha = digest(path)
        vectors[style] = dict(values=vector.tolist(), sha256=sha, protocol=saved['protocol'])
        for sign in (1, -1):
            folder = d.folder(task, style, sign)
            if not d.complete(data, style, sign):
                raise ValueError(f'Missing complete single-direction scores at {folder}')
            receipt = d.arm_receipt(data, style, sign)
            scores = {}
            for item in read_rows(folder / 'scores.jsonl'):
                key = d.row_id(item['record'])
                if (key in scores or item['record'] != expected.get(key)
                        or item['protocol'] != receipt or item['vector'] != sha):
                    raise ValueError(f'Incompatible scores at {folder}')
                scores[key] = item['metrics']
            if scores.keys() != expected.keys():
                raise ValueError(f'Incomplete scores at {folder}')
            controls[('+' if sign == 1 else '-') + style] = [scores[k] for k in expected]
    bank = {r['question_id']: data.plan['bank'][r['question_id']] for r in rows}
    return dict(rows=rows, bank=bank, controls=controls, vectors=vectors)


def release_files(task):
    if task == 'ifeval':
        return ['instruction_following_eval/' + x for x in (
            'evaluation_lib.py', 'instructions.py', 'instructions_registry.py',
            'instructions_util.py', 'requirements.txt', 'data/input_data.jsonl')]
    module = import_module('v2.benchmarks.' + task)
    return module.HASHES if task == 'mathif' else module.SOURCES


def pack(destination):
    # Only this operation needs the full repository and the original GPU's output tree.
    import diffa_divergence_1k as d
    tasks = {}
    settings = None
    files = [ROOT / name for name in (
        'diffa_mix.py', 'setup_diffa_mix.sh', 'setup_diffa.sh', 'requirements-diffa.txt',
        'v2/__init__.py', 'v2/utils.py', 'v2/scoring.py', 'v2/diffa.py',
        'v2/benchmarks/__init__.py', 'data/mathif_release_hashes.json')]
    for task in TASKS:
        data = d.cohort(task)
        settings = settings or data.settings
        if data.settings != settings or d.pilot.LAYER != LAYER:
            raise ValueError('Inconsistent generation settings')
        tasks[task] = capture(d, data)
        files.append(ROOT / f'v2/benchmarks/{task}.py')
        for name in release_files(task):
            path = OUT / 'release' / task / name
            atomic_bytes(path, (data.run / 'release' / name).read_bytes())
            files.append(path)
        print(f"{task} verified {len(tasks[task]['rows'])} inputs, four vectors and ±1 controls")
    atomic_bytes(WAV, data.paths['neutral'].read_bytes())
    freeze(INPUTS, dict(version=1, settings=settings, tasks=tasks,
                        files={str(p.relative_to(ROOT)): digest(p) for p in [*files, WAV]
                               if p != ROOT / 'diffa_mix.py' and p != ROOT / 'setup_diffa_mix.sh'}))
    temp = destination.with_suffix('.zip.tmp')
    with ZipFile(temp, 'w', compression=ZIP_DEFLATED) as archive:
        for path in [*files, WAV, INPUTS]:
            archive.write(path, path.relative_to(ROOT))
    temp.replace(destination)
    print(f'{destination} ({destination.stat().st_size / 1e6:.1f} MB) SHA256 {digest(destination)}')


def compare(rows, base, edited):
    result = []
    for order in sorted({r['order'] for r in rows}):
        pairs = [(b, e) for r, b, e in zip(rows, base, edited, strict=True) if r['order'] == order]
        for key in pairs[0][0]:
            x, y = zip(*[(b[key], e[key]) for b, e in pairs])
            if isinstance(x[0], list):
                if any(len(a) != len(b) for a, b in zip(x, y)):
                    raise ValueError('Instruction count changed')
                x, y = list(map(mean, x)), list(map(mean, y))
                key += '_mean_per_prompt'
            stats = (paired(list(zip(x, y))) if isinstance(x[0], bool)
                     else paired_mean([b - a for a, b in zip(x, y)]))
            result.append(dict(order=order, metric=key, n=len(x), native=mean(x), steered=mean(y), **stats))
    return result


def evaluate(task, data, responses):
    module = import_module('v2.benchmarks.' + task)
    rows = [dict(r, response=s) for r, s in zip(data['rows'], responses, strict=True)]
    return module.score(OUT / 'release' / task, data['bank'], rows)


def run_arm(arm, tasks, receipt, model, *, exclude=None):
    data = tasks[arm.target]
    folder = OUT / arm.name
    outputs = []
    with (nullcontext() if model is None else model.steer(LAYER, arm.vector(tasks), 1.0)):
        for i, row in enumerate(data['rows'], 1):
            path = folder / 'answers' / f'{i:03}.json'
            if not path.exists():
                if model is None:
                    raise FileNotFoundError(f'Missing answer for grading: {path}')
                answer = model.generate(WAV, row['prompt'])
                write_json(path, dict(protocol=receipt, arm=arm.name, record=row, **answer))
                print(f"{arm.name} {i}/{len(data['rows'])} {row['question_id']} {row['order']}", flush=True)
            saved = json.loads(path.read_text())
            if (saved['protocol'] != receipt or saved['arm'] != arm.name or saved['record'] != row
                    or not isinstance(saved['response'], str)):
                raise ValueError(f'Incompatible answer at {path}')
            outputs.append(saved)
    metrics = evaluate(arm.target, data, [s['response'] for s in outputs])
    labels = arm.controls
    if exclude is not None:
        # The six-task run has no within-task baseline for some of the new directions.
        labels = ['neutral'] + [x for x in labels[1:] if x in data['controls']]
    comparisons = {label: compare(data['rows'], data['controls'][label], metrics) for label in labels}
    if exclude:
        def clean(items):
            return [x for r, x in zip(data['rows'], items, strict=True) if r['question_id'] not in exclude]
        for label in labels:
            comparisons[label+'-disjoint'] = compare(clean(data['rows']), clean(data['controls'][label]), clean(metrics))
    atomic_bytes(folder / 'scores.jsonl', ''.join(json.dumps(dict(r, metrics=m)) + '\n'
                 for r, m in zip(outputs, metrics, strict=True)).encode())
    write_json(folder / 'paired-summary.json', dict(arm=arm.name, protocol=receipt, comparisons=comparisons))


def progress(jobs, receipt, show=False, details=False):
    pending = []
    total = done = 0
    for arm in jobs:
        folder = OUT / arm.name
        count = len(list((folder / 'answers').glob('*.json')))
        n = SIZES[arm.target]
        done += count
        total += n
        marker = folder / 'paired-summary.json'
        if not marker.exists() or count != n or not (folder / 'scores.jsonl').exists():
            pending.append(arm)
            if show and count:
                print(f'{arm.name} {count}/{n} awaiting full paired scoring')
            continue
        result = json.loads(marker.read_text())
        if result['protocol'] != receipt or result['arm'] != arm.name:
            raise ValueError(f'Incompatible results at {marker}')
        if show:
            for label, stats in result['comparisons'].items():
                if label not in ('neutral', 'neutral-disjoint') and not details:
                    continue
                for r in stats:
                    if r['metric'] in ('instructions_mean_per_prompt', 'all_seven') and not details:
                        continue
                    p = r.get('p', r.get('mcnemar_exact_p'))
                    pval = 'n/a' if p is None else f'{p:.4g}'
                    print(f"{arm.name} vs {label} {r['order']} {r['metric']} N={r['n']} "
                          f"{r['native']:.1%} → {r['steered']:.1%} ({r['gain_pp']:+.2f} pp) p={pval}")
    print(f'{done}/{total} answers ({done/total:.1%}), {len(jobs)-len(pending)}/{len(jobs)} settings scored')
    return pending


def worker(jobs, receipt, check=False):
    import torch
    from v2.diffa import Diffa
    packet = json.loads(INPUTS.read_text())
    if packet['version'] != 1 or digest(WAV) != NEUTRAL:
        raise ValueError('Wrong input archive or carrier')
    for name, sha in packet['files'].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f'Changed file {name}')
    tasks = packet['tasks']
    for arm in jobs:
        arm.vector(tasks)
        for label in arm.controls:
            if label not in tasks[arm.target]['controls']:
                raise ValueError(f'Missing {arm.target} control {label}')
    for task in TASKS:
        data = tasks[task]
        probe = evaluate(task, data, ['Example response.'] * len(data['rows']))
        for label, control in data['controls'].items():
            if any(c.keys() != p.keys() for c, p in zip(control, probe, strict=True)):
                raise ValueError(f'Incompatible metrics for {task} {label}')
    print('Directions, source files and scorers verified.')
    if check:
        return
    print('Waiting for the GPU.')
    with ExitStack() as stack:
        other = Path('/workspace/gsm8k-vocal-delivery/outputs')
        if other.is_dir() and other.resolve() != (ROOT / 'outputs').resolve():
            stack.enter_context(lock(other / 'jenny-task-vectors.lock', wait=True))
        stack.enter_context(gpu())
        stack.enter_context(torch.inference_mode())
        settings = packet['settings']
        print('Loading pinned DIFFA-2, Whisper and LLaDA weights.')
        with patch('v2.diffa.model_revisions', return_value=settings['checkpoint']):
            model = Diffa(1024, 'answer')
        if model.settings != settings:
            raise ValueError('Model revisions or decoding settings differ from the original run')
        print('GPU', torch.cuda.get_device_name(), 'torch', torch.__version__)
        for arm in jobs:
            run_arm(arm, tasks, receipt, model)
        print('All assigned settings scored.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['pack', 'plan', 'check', 'run', 'summary'])
    parser.add_argument('phase', nargs='?', default='all', choices=['all', 'transfer', 'compose'])
    parser.add_argument('shard', nargs='?', default='1/1')
    parser.add_argument('--details', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'diffa-mix.zip')
    args = parser.parse_args()
    if args.action == 'pack':
        return pack(args.output)
    jobs = schedule(args.phase, args.shard)
    print(f'DIFFA-2 written L31 · {args.phase} {args.shard} · unadjusted paired tests')
    if args.action == 'plan':
        for arm in jobs:
            print(arm.name)
        print(len(jobs), 'settings,', sum(SIZES[a.target] for a in jobs), 'answers')
        return
    if not INPUTS.exists():
        parser.error('Run pack on the DIFFA host or extract its diffa-mix.zip first.')
    receipt = digest(INPUTS)
    pending = progress(jobs, receipt, args.action == 'summary', args.details)
    if args.action == 'check' or (args.action == 'run' and pending):
        with lock(OUT / 'worker.lock'):
            worker(pending if args.action == 'run' else jobs, receipt, args.action == 'check')


if __name__ == '__main__':
    main()
