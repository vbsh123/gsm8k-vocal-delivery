"""Matched 100-prompt written IFEval interventions on the portable DIFFA-2 host."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import combinations, permutations
import json
import os
from pathlib import Path
import random
import signal
import tarfile
from unittest.mock import patch
from zipfile import ZipFile

import diffa_mix as mix
from run_queues.flipped_budget import WAV_HASHES
from v2.experiment import row_id
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, seed, write_json

PORT = ROOT.parent / 'diffa-mix'
OLD = PORT / 'outputs/diffa-mix-1024'
OUT = OLD / 'ifeval-pilot100'
FULL = OLD / 'ifeval-full271'
REFERENCE = ROOT / 'data/diffa-flipped-1k/reference.json.gz'
N = 100


@dataclass(frozen=True)
class Trial:
    name: str
    audio: str
    terms: tuple
    controls: tuple
    previous: str = ''

    def vector(self, vectors):
        import torch
        if not self.terms:
            return None
        v = sum(w * torch.tensor(vectors[s]['values'], dtype=torch.float32) for s, w in self.terms)
        if v.shape != (4096,) or not v.isfinite().all() or not v.any():
            raise ValueError(f'Bad vector for {self.name}')
        return v


def trials():
    for a, b in combinations(mix.STYLES, 2):
        yield Trial(f'half-{a}+{b}', 'neutral', ((a, .5), (b, .5)),
                    ('neutral', '+'+a, '+'+b), a+'+'+b)
    for a, b in permutations(mix.STYLES, 2):
        yield Trial(f'minus-{a}+{b}', 'neutral', ((a, -1), (b, 1)),
                    ('neutral', '-'+a, '+'+b), b+'-'+a)
    for a, b in permutations(mix.STYLES, 2):
        yield Trial(f'audio-{a}+{b}', a, ((b, 1),), ('audio-'+a, 'neutral', '+'+b))
    yield Trial('text', '', (), ('neutral',))
    for a in mix.STYLES:
        for sign in (1, -1):
            label = ('+' if sign == 1 else '-') + a
            yield Trial('text'+label, '', ((a, sign),), ('text', label))


def text_only(model, prompt):
    """Same merged DIFFA language model and fast decoder, with zero speech positions."""
    import torch
    from src.dataloader import build_chat_prompt
    from src.fast_dllm.diffa_generate import generate

    seed()
    wrapped = build_chat_prompt([dict(role='system', content=''), dict(role='user', content=prompt)],
                                add_generation_prompt=True)
    ids = model.tokenizer(wrapped, return_tensors='pt', truncation=False).input_ids
    if ids.size(1) > 4096:
        raise ValueError('Text prompt exceeds native input limit')
    weight = model.model.llm_model.get_input_embeddings().weight
    empty = weight.new_empty((1, 0, weight.shape[-1]))
    out, _ = generate(model.model, ids, audio_info_lengths=torch.zeros(1, dtype=torch.long),
                      speech_embeds=empty, steps=128, gen_length=model.budget, block_length=32,
                      temperature=0., factor=1.)
    text = model.tokenizer.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)[0]
    return dict(response=text, response_tokens=len(model.tokenizer.encode(text, add_special_tokens=False)),
                audio_encoding=None)


def carriers():
    """Use local copies by content, including the Kimi machine's existing archives."""
    paths = {'neutral': OLD / 'neutral.wav'}
    if digest(paths['neutral']) != WAV_HASHES['neutral']:
        raise ValueError('Unexpected neutral recording')
    def accept(data):
        h = sha256(data).hexdigest()
        for s in mix.STYLES:
            if h == WAV_HASHES[s] and s not in paths:
                path = OUT / 'clips' / f'{s}.wav'
                atomic_bytes(path, data)
                paths[s] = path

    def scan(bundle):
        with ZipFile(bundle) as z:
            for item in z.infolist():
                if item.filename.endswith('.wav') and item.file_size < 2_000_000:
                    accept(z.read(item))

    for s in mix.STYLES:
        path = OUT / 'clips' / f'{s}.wav'
        if path.exists() and digest(path) == WAV_HASHES[s]:
            paths[s] = path
        for folder in ('kimi-pbif-five-styles', 'omni-ifeval/audio/written', 'kimi-ifeval-written-carrier'):
            for f in (ROOT/'outputs'/folder).glob(f'**/*{s}.wav'):
                accept(f.read_bytes())
    if len(paths) < 5:
        # V2 stores clips under hashed names. Only scan the short written carriers.
        for directory in (ROOT/'outputs/v2').glob('*/ifeval/audio'):
            if directory.is_dir() and len(list(directory.glob('*.wav'))) <= 10:
                for f in directory.glob('*.wav'):
                    accept(f.read_bytes())
    for parent in (ROOT.parent, ROOT, ROOT/'outputs', ROOT/'inputs/flipped-steering'):
        if len(paths) == 5:
            break
        for z in parent.glob('kimi-pbif-inputs*.zip'):
            scan(z)
        if len(paths) < 5:
            for pack in parent.glob('kimi-diffa-flipped-steering-jobs*.tar.gz'):
                with tarfile.open(pack, 'r:gz') as tar:
                    for item in tar:
                        if item.isfile() and Path(item.name).name == 'kimi-pbif-inputs.zip' and item.size < 5_000_000:
                            scan(BytesIO(tar.extractfile(item).read()))
    return paths


def full_trials():
    jobs = list(trials())
    for prefix in ('minus-', 'half-', 'audio-'):
        yield from (t for t in jobs if t.name.startswith(prefix))
    for a in mix.STYLES:
        yield Trial(f'audio-{a}+{a}', a, ((a, 1),), ('audio-'+a, 'neutral', '+'+a))


def prepare(full=False):
    packet = json.loads((OLD / 'inputs.json').read_text())
    if packet['version'] != 1 or packet['settings']['budget'] != 1024:
        raise ValueError('Unexpected mix inputs')
    for name, sha in packet['files'].items():
        if digest((PORT if name.startswith('outputs/') else ROOT) / name) != sha:
            raise ValueError(f'Wrong file {name}')
    data = packet['tasks']['ifeval']
    with gzip.open(REFERENCE, 'rt') as f:
        ref = json.load(f)['ifeval']
    rows = data['rows']
    if (ref['checkpoint'] != packet['settings']['checkpoint'] or len(rows) != 271
            or [r['question_id'] for r in rows] != ref['split']['test_ids']
            or any(r['prompt'] != data['bank'][r['question_id']]['prompt'] or r['style'] != 'neutral'
                   or r['order'] for r in rows)):
        raise ValueError('Wrong IFEval split, wording or checkpoint')
    if (len(set(ref['split']['test_ids'])) != 271 or len(set(ref['split']['collection_ids'])) != 270
            or set(ref['split']['test_ids']) & set(ref['split']['collection_ids'])):
        raise ValueError('Expected distinct, disjoint IFEval fit and test questions')
    indices = list(range(len(rows))) if full else random.Random(42).sample(range(len(rows)), N)
    selected = [rows[i] for i in indices]
    controls = {k: [v[i] for i in indices] for k, v in data['controls'].items()}
    for style in ('neutral', *mix.STYLES):
        scores = [ref['scores'][row_id(dict(row, style=style))] for row in selected]
        if style == 'neutral' and scores != controls['neutral']:
            raise ValueError('Neutral scores do not match the 1k reference')
        controls['audio-'+style] = scores
    receipt = digest(OLD / 'inputs.json')
    plan = dict(version=1, inputs=receipt, reference=digest(REFERENCE), seed=42, layer=31,
                indices=indices, rows=selected, wav=WAV_HASHES, trials=[asdict(t) for t in trials()])
    if full:
        plan.update(trials=[asdict(t) for t in full_trials()], pilot=digest(OUT/'plan.json'))
    freeze((FULL if full else OUT) / 'plan.json', json.loads(json.dumps(plan)))
    return packet['settings'], dict(data, rows=selected, controls=controls), indices, receipt


def read_answer(path, stamp, name, row):
    saved = json.loads(path.read_text())
    if ((saved['protocol'], saved['arm'], saved['record']) != (stamp, name, row)
            or not isinstance(saved['response'], str)):
        raise ValueError(f'Wrong saved answer {path}')
    return saved['response']


def score(data, responses):
    from v2.benchmarks import ifeval
    rows = [dict(r, response=s) for r, s in zip(data['rows'], responses, strict=True)]
    return ifeval.score(OLD/'release/ifeval', data['bank'], rows)


def run_trial(t, model, paths, data, indices, receipt, stamp, pilot=None):
    folder = (OUT if pilot is None else FULL) / t.name
    marker = folder / 'paired-summary.json'
    if marker.exists():
        result = json.loads(marker.read_text())
        if result['protocol'] != stamp or result['arm'] != t.name or len(result['scores']) != len(indices):
            raise ValueError(f'Wrong pilot results {marker}')
        if t.name == 'text':
            data['controls']['text'] = result['scores']
        return
    vector = t.vector(data['vectors'])
    context = model.steer(31, vector, 1.) if vector is not None else nullcontext()
    outputs, previous = [], []
    with context:
        for j, (idx, r) in enumerate(zip(indices, data['rows'], strict=True), 1):
            row = dict(r, style=t.audio or 'text', clip=WAV_HASHES.get(t.audio))
            path = folder / 'answers' / f'{j:03}.json'
            prior = None
            if t.previous:
                name = 'compose/ifeval/' + t.previous
                old = OLD / name / 'answers' / f'{idx+1:03}.json'
                if old.is_file():
                    prior = read_answer(old, receipt, name, r)
                    previous.append(prior)
            if not path.exists():
                if pilot is not None and idx in pilot[1] and t.name in pilot[2]:
                    src = OUT / t.name / 'answers' / f'{pilot[1][idx]:03}.json'
                    response = read_answer(src, pilot[0], t.name, row)
                    if prior is not None and t.name.startswith('minus-') and response != prior:
                        raise ValueError(f'Conflicting signed answers for {src}')
                    answer = dict(response=response, reused=str(src.relative_to(OLD)))
                elif prior is not None and t.name.startswith('minus-'):
                    answer = dict(response=prior, reused=str(old.relative_to(OLD)))
                elif t.audio:
                    answer = model.generate(paths[t.audio], row['prompt'])
                else:
                    answer = text_only(model, row['prompt'])
                write_json(path, dict(arm=t.name, protocol=stamp, record=row, **answer))
                print(t.name, f'{j}/{len(indices)}', row['question_id'], flush=True)
            outputs.append(read_answer(path, stamp, t.name, row))
    metrics = score(data, outputs)
    baselines = {key: data['controls'][key] for key in t.controls}
    if t.name.startswith('half-') and len(previous) == len(indices):
        baselines['full-'+t.previous] = score(data, previous)
    extra = {}
    if pilot is not None:
        best = max(('+'+s for s in mix.STYLES),
                   key=lambda k: sum(x['strict_prompt'] for x in data['controls'][k]))
        baselines[best] = data['controls'][best]
        extra['best_single_strict'] = best
        fresh = [i for i, idx in enumerate(indices) if idx not in pilot[1]]
        def subset(values):
            return [values[i] for i in fresh]
        extra['outside_pilot'] = {k: mix.compare(subset(data['rows']), subset(v), subset(metrics))
                                  for k, v in baselines.items()}
    comparisons = {k: mix.compare(data['rows'], v, metrics) for k, v in baselines.items()}
    write_json(marker, dict(protocol=stamp, arm=t.name, scores=metrics, comparisons=comparisons, **extra))
    if t.name == 'text':
        data['controls']['text'] = metrics


def summary(details, full=False, fresh=False):
    root, jobs, size = (FULL, list(full_trials()), 271) if full else (OUT, list(trials()), N)
    total = 0
    scored = 0
    print(f'DIFFA written IFEval · L31 · {size-N if fresh else size} matched prompts per setting · unadjusted paired tests')
    for t in jobs:
        folder = root / t.name
        count = len(list((folder/'answers').glob('*.json')))
        total += count
        marker = folder / 'paired-summary.json'
        if not marker.exists():
            if count:
                print(f'{t.name} {count}/{size} awaiting scoring')
            continue
        saved = json.loads(marker.read_text())
        if saved['protocol'] != digest(root/'plan.json') or saved['arm'] != t.name or count != size:
            raise ValueError(f'Inconsistent results {folder}')
        scored += 1
        for label, stats in saved['outside_pilot' if fresh else 'comparisons'].items():
            for m in stats:
                if not details and (label not in (t.controls[0], saved.get('best_single_strict')) or m['metric'] != 'strict_prompt'):
                    continue
                p = m.get('p', m.get('mcnemar_exact_p'))
                value = 'n/a' if p is None else f'{p:.4g}'
                print(f"{t.name} vs {label} {m['metric']} {m['native']:.1%} → {m['steered']:.1%}"
                      f" ({m['gain_pp']:+.2f} pp) p={value}")
    n = size * len(jobs)
    print(f'{total}/{n} answers including reuse ({total/n:.1%}) · {scored}/{len(jobs)} scored · {root}/run.log')


def old_worker(proc):
    try:
        cmd = (proc/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        return (cmd[1:] == [b'-u', b'diffa_mix.py', b'run', b'compose', b'1/1']
                and (proc/'cwd').resolve() == PORT
                and any(fd.resolve() == OLD/'worker.lock' for fd in (proc/'fd').iterdir()))
    except (OSError, RuntimeError):
        return False


def replace_compose():
    """Only signal the pinned portable compose worker. Never kill a GPU by PID alone."""
    for proc in Path('/proc').glob('[0-9]*'):
        if not old_worker(proc):
            continue
        try:
            pid = int(proc.name)
            if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
                fd = os.pidfd_open(pid)
                try:
                    if not old_worker(proc):
                        continue
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                finally:
                    os.close(fd)
            else:
                def started():
                    return (proc/'stat').read_text().rsplit(')', 1)[1].split()[19]
                original = started()
                if not old_worker(proc) or started() != original:
                    continue
                os.kill(pid, signal.SIGTERM)
            print(f'Sent TERM to legacy compose PID {pid}. Saved answers retained.')
        except ProcessLookupError:
            pass


def run(full=False):
    import torch
    from v2.diffa import Diffa
    settings, data, indices, receipt = prepare()
    stamp = digest(OUT / 'plan.json')
    paths = carriers()
    for t in trials():
        t.vector(data['vectors'])
    stages = [(list(trials()), data, indices, stamp, None)]
    if full:
        _, all_data, all_indices, _ = prepare(True)
        pilot = (stamp, {idx: j for j, idx in enumerate(indices, 1)}, {t.name for t in trials()})
        stages.append((list(full_trials()), all_data, all_indices, digest(FULL/'plan.json'), pilot))
        if set(WAV_HASHES) - paths.keys():
            raise ValueError('Missing audio. Add /workspace/kimi-pbif-inputs.zip and resume.')
    if all((OUT/t.name/'paired-summary.json').exists() for t in trials()):
        summary(False)
        stages.pop(0)
        if not stages or all((FULL/t.name/'paired-summary.json').exists() for t in full_trials()):
            return summary(False, True) if full else None
    print('Waiting for GPU.')
    with lock(OLD/'worker.lock', wait=True), gpu(), lock(PORT/'outputs/jenny-task-vectors.lock', wait=True), torch.inference_mode():
        with patch('v2.diffa.model_revisions', return_value=settings['checkpoint']):
            model = Diffa(1024, 'answer')
        if model.settings != settings:
            raise ValueError('Decoder changed')
        for jobs, cohort, ids, protocol, reuse in stages:
            print('Full held-out IFEval' if reuse else 'Finishing pilot including text-only')
            for t in jobs:
                if t.audio and t.audio not in paths:
                    paths = carriers()
                if t.audio and t.audio not in paths:
                    print(f'Missing {t.audio}. Add /workspace/kimi-pbif-inputs.zip and resume. Continuing other settings.')
                    continue
                run_trial(t, model, paths, cohort, ids, receipt, protocol, reuse)
            summary(False, reuse is not None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'switch', 'run', 'summary', 'full', 'full-summary', 'full-plan'])
    parser.add_argument('--details', action='store_true')
    parser.add_argument('--fresh', action='store_true', help='Report only the 171 questions outside the pilot')
    args = parser.parse_args()
    if args.action == 'full-summary':
        summary(False)
        summary(args.details, True, args.fresh)
    elif args.action == 'summary':
        summary(args.details)
    elif args.action in ('run', 'full'):
        run(args.action == 'full')
    else:
        prepare()
        missing = set(WAV_HASHES) - carriers().keys()
        if missing:
            print('Missing', sorted(missing), '· add /workspace/kimi-pbif-inputs.zip for emotional inputs')
        print(f'{len(list(trials()))} settings × {N} prompts · seed 42')
        if args.action == 'full-plan':
            prepare(True)
            print('Then 34 × 271 = 9214 matched answers, including 3000 pilot answers. At most 6214 new.')
        if args.action == 'switch':
            replace_compose()
