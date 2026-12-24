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


def prepare():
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
    indices = random.Random(42).sample(range(len(rows)), N)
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
    freeze(OUT / 'plan.json', json.loads(json.dumps(plan)))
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


def run_trial(t, model, paths, data, indices, receipt, stamp):
    folder = OUT / t.name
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
                if prior is not None and t.name.startswith('minus-'):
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
    comparisons = {k: mix.compare(data['rows'], v, metrics) for k, v in baselines.items()}
    write_json(marker, dict(protocol=stamp, arm=t.name, scores=metrics, comparisons=comparisons))
    if t.name == 'text':
        data['controls']['text'] = metrics


def summary(details):
    total = 0
    print('DIFFA written IFEval · L31 · 100 matched prompts per setting · unadjusted paired tests')
    for t in trials():
        folder = OUT / t.name
        count = len(list((folder/'answers').glob('*.json')))
        total += count
        marker = folder / 'paired-summary.json'
        if not marker.exists():
            if count:
                print(f'{t.name} {count}/{N} awaiting scoring')
            continue
        saved = json.loads(marker.read_text())
        if saved['protocol'] != digest(OUT/'plan.json') or saved['arm'] != t.name or count != N:
            raise ValueError(f'Inconsistent results {folder}')
        for label, stats in saved['comparisons'].items():
            for m in stats:
                if not details and (label != t.controls[0] or m['metric'] != 'strict_prompt'):
                    continue
                p = m.get('p', m.get('mcnemar_exact_p'))
                value = 'n/a' if p is None else f'{p:.4g}'
                print(f"{t.name} vs {label} {m['metric']} {m['native']:.1%} → {m['steered']:.1%}"
                      f" ({m['gain_pp']:+.2f} pp) p={value}")
    n = N * len(list(trials()))
    print(f'{total}/{n} answers including reuse ({total/n:.1%}) · {OUT}/run.log')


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


def run():
    import torch
    from v2.diffa import Diffa
    settings, data, indices, receipt = prepare()
    stamp = digest(OUT / 'plan.json')
    paths = carriers()
    for t in trials():
        t.vector(data['vectors'])
    if all((OUT/t.name/'paired-summary.json').exists() for t in trials()):
        return summary(False)
    print('Waiting for GPU.')
    with lock(OLD/'worker.lock', wait=True), gpu(), lock(PORT/'outputs/jenny-task-vectors.lock', wait=True), torch.inference_mode():
        with patch('v2.diffa.model_revisions', return_value=settings['checkpoint']):
            model = Diffa(1024, 'answer')
        if model.settings != settings:
            raise ValueError('Decoder changed')
        for t in trials():
            if t.audio and t.audio not in paths:
                paths = carriers()
            if t.audio and t.audio not in paths:
                print(f'Missing {t.audio}. Add /workspace/kimi-pbif-inputs.zip and resume. Continuing other settings.')
                continue
            run_trial(t, model, paths, data, indices, receipt, stamp)
    summary(False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'switch', 'run', 'summary'])
    parser.add_argument('--details', action='store_true')
    args = parser.parse_args()
    if args.action == 'summary':
        summary(args.details)
    elif args.action == 'run':
        run()
    else:
        prepare()
        missing = set(WAV_HASHES) - carriers().keys()
        if missing:
            print('Missing', sorted(missing), '· add /workspace/kimi-pbif-inputs.zip for emotional inputs')
        print(f'{len(list(trials()))} settings × {N} prompts · seed 42')
        if args.action == 'switch':
            replace_compose()
