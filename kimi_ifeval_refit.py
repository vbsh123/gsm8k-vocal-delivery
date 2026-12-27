"""Refit spoken Kimi IFEval on 254 prompts, preserving the original 254 test IDs."""
import argparse
import fcntl
import os
import subprocess
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import kimi_spoken_divergence as old
from kimi_spoken_divergence import KIMI_PYTHON, SCORER, read, spoken, sweep
from v2.experiment import save_tensor
from v2.scoring import paired, paired_mean
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

SCRIPT = Path(__file__).resolve()
OUT = ROOT / 'outputs/kimi-ifeval-1024-refit254'
TRANSFER = ROOT.parent / 'diffa-mix/outputs/diffa-mix-1024/six-task/launch.lock'
STYLES = spoken.EMOTIONS
LAYER = 22
EXTRA = (-2, -1.5, -1, -0.5, 0.5, 1.5, 2)


def expand(spec, splits):
    fit = splits['fit'] + splits['dev']
    test = splits['test']
    if (spec['fit'] != splits['fit'] or spec['test'] != test or
            len(splits['fit']) != 190 or len(fit) != 254 or len(test) != 254 or
            len(set(fit + test)) != 508):
        raise ValueError('Expected the original disjoint 190/64/254 split')
    return dict(spec, fit=fit, seed=42)


def prepare():
    spec, inputs, receipt = old.prepare('ifeval')
    splits = sweep.fit.partition(read(sweep.fit.SPLIT))
    expanded = expand(spec, splits)
    path = OUT / 'protocol.json'
    freeze(path, dict(expanded, original=receipt))
    return expanded, inputs, digest(path)


def extend(style, spec, inputs, token):
    """Seed the new checkpoint only from a verified, exact double-precision sum."""
    import torch
    dest = OUT / 'ifeval' / style
    if any((dest / f).exists() for f in ('partial.pt', 'vectors.pt')):
        return
    src = old.vector_file('ifeval', style)
    partial = src.with_name('partial.pt')
    if not partial.exists() or not src.exists():
        print(f'{style}: original sum unavailable, fitting all 254 pairs')
        return
    first = dict(spec, fit=spec['fit'][:190])
    keys = [key for _, _, _, key in old.records(first, inputs, 'fit')]
    if style == 'angry':
        old.original_sweep(first)
        origin = digest(sweep.OUT / 'protocol.json')
        ids = first['fit']
    else:
        origin = digest(old.OUT / 'ifeval/protocol.json')
        ids = keys
    state, saved = map(sweep.overnight.tensor, (partial, src))
    count, total = state['count'], state['total']
    for data in (state, saved):
        if (data['protocol'] != origin or data['ids'] != ids or data['count'] != count
                or (style != 'angry' and data['style'] != style)):
            raise ValueError(f'Incompatible {style} fit in {src.parent}')
    if (not 0 < count <= len(ids) or total.dtype != torch.float64
            or not torch.equal((total / count).float(), saved['vectors'])):
        raise ValueError(f'Incompatible original sum for {style}')
    save_tensor(dest / 'partial.pt', dict(protocol=token, ids=keys, style=style,
                                         count=count, total=total))
    print(f'{style}: reused 190 pairs ({count} divergent), adding 64')


def arm(style, strength, token):
    path = OUT / f'L{LAYER}-x{strength:g}' / style
    freeze(path / 'protocol.json', dict(protocol=token, style=style, layer=LAYER,
                                       strength=strength, schedule='all',
                                       vectors=digest(OUT / 'ifeval' / style / 'vectors.pt')))
    return path, digest(path / 'protocol.json')


def score(style, strength):
    spec, inputs, token = prepare()
    path, stamp = arm(style, strength, token)
    source = spoken.RUNS / 'ifeval'
    rows = []
    for q, _, base, key in old.records(spec, inputs, 'test'):
        for folder, label, receipt in [(OUT, 'neutral', token), (path, style, stamp)]:
            text = spoken.answer(folder, label, key, receipt)
            if text is None:
                raise ValueError(f'Missing {label} answer for {q}')
            rows.append(dict(base['record'], response=text))
    metrics = sweep.fit.ifeval.score(source / 'release', read(source / 'plan.json')['bank'], rows)
    pairs = list(zip(metrics[::2], metrics[1::2], strict=True))
    scores = {q: dict(neutral=a, edited=b) for q, (a, b) in zip(spec['test'], pairs, strict=True)}
    results = {}
    for mode in ('strict', 'loose'):
        for unit in ('prompt', 'instructions'):
            name = mode + '_' + unit
            values = [(a[name], b[name]) for a, b in pairs]
            if unit == 'prompt':
                stats = paired(values)
            else:
                values = [(mean(a), mean(b)) for a, b in values]
                stats = paired_mean([b - a for a, b in values])
                name += '_mean_per_prompt'
            results[name] = dict(n=len(values), neutral=mean(a for a, b in values),
                                 edited=mean(b for a, b in values), **stats)
    write_json(path / 'paired.json', dict(protocol=stamp, scores={'': scores}, results=results))


def jobs(full):
    return [(style, x) for x in ((1,) + EXTRA if full else (1,)) for style in STYLES]


def generate(full):
    import torch
    spec, inputs, token = prepare()
    original = digest(old.OUT / 'ifeval/protocol.json')
    model = sweep.fit.Kimi(sweep.BUDGET)
    from kimia_infer.utils.sampler import KimiASampler
    if model.settings != spec['model'] or len(model.layers) != len(sweep.LAYERS):
        raise ValueError('Model differs from original Kimi run')
    for style, strength in jobs(full):
        extend(style, spec, inputs, token)
        # Only redirect the fit output. Angry also needs a fresh vector here.
        with patch.object(old, 'OUT', OUT):
            vectors = old.directions(model, KimiASampler, spec, inputs, token, style)
        path, stamp = arm(style, strength, token)
        if (path / 'paired.json').exists():
            if read(path / 'paired.json')['protocol'] != stamp:
                raise ValueError('Wrong scores')
            continue
        vector = vectors[LAYER].to(next(model.layers[LAYER].parameters()).device)
        for i, (q, _, base, key) in enumerate(old.records(spec, inputs, 'test'), 1):
            clip = None
            for folder, label, receipt in [(OUT, 'neutral', token), (path, style, stamp)]:
                if spoken.answer(folder, label, key, receipt) is not None:
                    continue
                text = None
                if label == 'neutral':
                    text = spoken.answer(old.OUT / 'ifeval', label, key, original)
                if text is None:
                    if clip is None:
                        clip = old.checked_input(spoken.RUNS / 'ifeval', base)
                    if label == 'neutral':
                        text = model.generate(*clip)['response']
                    else:
                        with sweep.intervention(model, ('all', LAYER, strength), vector):
                            text = model.generate(*clip)['response']
                write_json(folder / 'answers' / label / f'{key}.json',
                           dict(key=key, q=q, order='', protocol=receipt, arm=label, response=text))
            print(f'{style} x{strength:g} {i}/{len(spec["test"])} {q}')
        subprocess.run([SCORER, '-u', SCRIPT, 'score', '--style', style,
                        '--strength', str(strength)], cwd=ROOT, check=True)
    print('All requested Kimi IFEval refits and edits scored.')


def summary(full):
    log = OUT / 'run.log'
    if log.exists():
        print(*log.read_text(errors='replace').splitlines()[-4:], sep='\n')
    print('Kimi-Audio spoken IFEval · 254 fit / 254 test · L22 · seed 42 · unadjusted')
    for style, strength in jobs(full):
        path = OUT / f'L{LAYER}-x{strength:g}' / style
        if not (path / 'paired.json').exists():
            n = len(list((path / 'answers' / style).glob('*.json')))
            print(f'{style} x{strength:g} {n}/254 awaiting scoring')
            continue
        for name, r in read(path / 'paired.json')['results'].items():
            p = r.get('p', r.get('mcnemar_exact_p'))
            print(f'{style} x{strength:g} {name} {r["neutral"]:.1%} -> {r["edited"]:.1%} '
                  f'({r["gain_pp"]:+.2f} pp) p={p if p is None else format(p, ".4g")}')
    print(log)


def start(full):
    for path in (KIMI_PYTHON, SCORER, spoken.RUNS / 'ifeval/plan.json'):
        if not path.is_file():
            raise SystemExit(f'Missing original Kimi input or environment: {path}')
    spec, inputs, _ = prepare()
    print(f'Checked {len(spec["fit"])} fitting and {len(spec["test"])} test IDs.')
    env = dict(os.environ, HF_HOME=str(sweep.HUB.parent), HF_HUB_DISABLE_XET='1')
    env.pop('TRANSFORMERS_CACHE', None)
    cmd = [KIMI_PYTHON, '-u', SCRIPT, 'worker'] + (['--strengths'] if full else [])
    with (OUT / 'worker.lock').open('a') as lease, (OUT / 'run.log').open('a') as log:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        child = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True,
                                 pass_fds=(lease.fileno(),), stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued {len(jobs(full))} settings, PID {child.pid}. Log: {log.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'summary', 'worker', 'score'])
    parser.add_argument('--strengths', action='store_true', help='Run the remaining strengths after +1')
    parser.add_argument('--style', choices=STYLES)
    parser.add_argument('--strength', type=float)
    args = parser.parse_args()
    if args.action == 'start':
        try:
            start(args.strengths)
        except BlockingIOError:
            print('Kimi IFEval refit already queued or running.')
    elif args.action == 'summary':
        summary(args.strengths)
    elif args.action == 'score':
        score(args.style, args.strength)
    else:
        import torch
        print('Waiting for the DIFFA six-task transfer queue and a free GPU.')
        with lock(TRANSFER, wait=True), gpu(), torch.inference_mode():
            generate(args.strengths)
