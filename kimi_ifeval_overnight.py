"""Kimi spoken IFEval, 2k. Compare full-answer L12 fits, then sweep divergence by layer."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess

import kimi_ifeval_aligned_fit as fit
import kimi_ifeval_first as first
import kimi_ifeval_full as dev
from run_queues.kimi_x2_after_qwen import KIMI_PYTHON, OUT as HANDOFF, SCORER
from v2.kimi import steer_layer
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / 'outputs/kimi-spoken-ifeval-2k-angry-overnight'
LAYERS = fit.ALL_LAYERS
L12 = dev.LAYER
BUDGET = dev.BUDGET
WIDTH = 3584
METRICS = ('strict_prompt', 'loose_prompt')


def collect_pair(model, sampler, neutral, angry, prediction, expected):
    """Replay just through the saved first disagreement, capturing all layers in one pair."""
    import torch
    idx = prediction - 1
    if not 0 <= idx < BUDGET:
        raise ValueError('Invalid first disagreement')
    n = fit.trace(model, sampler, neutral, short=True, layers=LAYERS, positions=(idx,))
    if len(n['ids']) != prediction:
        raise ValueError('Neutral replay ended before the saved disagreement')
    a = fit.trace(model, sampler, angry, forced=n['ids'], layers=LAYERS, positions=(idx,))
    if n['ids'][:-1] != a['ids'][:-1] or n['ids'][-1] == a['ids'][-1]:
        raise ValueError('First disagreement differs from the L12 fit')
    delta = torch.stack([a['snapshots'][layer, idx] - n['snapshots'][layer, idx]
                         for layer in LAYERS]).cpu()
    if not torch.equal(delta[L12], expected):
        raise ValueError('Replayed L12 difference does not match the saved fit')
    return delta


def tensor(path):
    import torch
    return torch.load(path, weights_only=True, map_location='cpu')


def layer_bank(model, sampler, spec, controls, receipt, reference):
    import torch
    path = OUT / 'divergence.pt'
    if not path.exists():
        values = []
        for i, q in enumerate(spec['splits']['fit'], 1):
            source = first.OUT / 'pairs' / f'{q}.pt'
            original = tensor(source)
            if (original['protocol'], original['q']) != (spec['first'], q):
                raise ValueError(f'Incompatible first-token fit pair {q}')
            index = original['prediction']
            if index is None:
                if original['divergence'] is not None:
                    raise ValueError(f'Unexpected direction without disagreement for {q}')
                continue
            cached = OUT / 'pairs' / f'{q}.pt'
            if not cached.exists():
                neutral, angry = [fit.checked_input(fit.SOURCE, controls[q, s])
                                  for s in ('neutral', 'angry')]
                delta = collect_pair(model, sampler, neutral, angry, index, original['divergence'])
                fit.save_tensor(cached, dict(protocol=receipt, q=q, prediction=index, delta=delta))
            pair = tensor(cached)
            delta = pair['delta']
            if ((pair['protocol'], pair['q'], pair['prediction']) != (receipt, q, index)
                    or delta.shape != (len(LAYERS), WIDTH) or not delta.isfinite().all()
                    or not torch.equal(delta[L12], original['divergence'])):
                raise ValueError(f'Invalid saved divergence pair {q}')
            values.append(delta)
            print(f"Fit pair {i}/{len(spec['splits']['fit'])} · {len(values)} disagreements", flush=True)
        if not values or len(values) != spec['divergent']:
            raise ValueError('Unexpected number of divergent fitting pairs')
        # Use the same per-layer reduction and precision as first.average().
        vectors = torch.stack([torch.stack([d[l] for d in values]).double().mean(0).float()
                               for l in LAYERS])
        if not torch.equal(vectors[L12], reference):
            raise ValueError('Refitted L12 direction differs from the original divergence vector')
        fit.save_tensor(path, dict(protocol=receipt, vectors=vectors))
    data = tensor(path)
    vectors = data['vectors']
    if (data['protocol'] != receipt or vectors.shape != (len(LAYERS), WIDTH)
            or not vectors.isfinite().all() or not torch.equal(vectors[L12], reference)):
        raise ValueError('Invalid divergence layer bank')
    return vectors


def select(pilot_receipt):
    path = dev.OUT / 'paired.json'
    if not path.exists():
        raise RuntimeError('Full-answer pilot has not finished scoring. Resume kimi_ifeval_full.py first.')
    data = fit.read(path)
    if data['protocol'] != pilot_receipt or set(data['results']) != set(dev.ARMS):
        raise ValueError('Missing or incompatible full-answer pilot scores')
    ranks = {mode: [] for mode in dev.MODES}
    for name, (mode, strength) in dev.ARMS.items():
        results = data['results'][name]
        if any(results[m]['pairs'] != 64 for m in METRICS):
            raise ValueError(f'Incomplete 64-prompt pilot scores for {name}')
        strict, loose = (results[m]['steered_correct'] for m in METRICS)
        ranks[mode].append((strict, loose, -strength))
    return {mode: -max(scores)[2] for mode, scores in ranks.items()}


def plan(selected):
    settings = [(mode, L12, selected[mode]) for mode in dev.MODES]
    # Keep the two strengths together per layer. L02 was the other early candidate.
    order = [L12, 2] + [layer for layer in LAYERS if layer not in (L12, 2)]
    settings.extend(('divergence', layer, s) for layer in order for s in (2, 1))
    # Insertion order preserves the three priority runs when L12 overlaps the sweep.
    return {f'{mode}-L{layer:02d}-x{s}': [mode, layer, s] for mode, layer, s in settings}


def selected_line(spec):
    return 'L12 choices from 64 dev prompts: ' + ', '.join(
        f'{mode} ×{s}' for mode, s in spec['selected'].items())


def prepare():
    dev_ids, controls, source, pilot_receipt = dev.prepare()
    splits = fit.partition(fit.read(fit.SPLIT))
    if splits['dev'] != dev_ids or set(splits['fit'] + dev_ids) & set(splits['test']):
        raise ValueError('Unexpected development or held-out split')
    info = fit.read(first.OUT / 'fit.json')
    if info['total'] != len(splits['fit']) or not 0 < info['divergent'] <= info['total']:
        raise ValueError('Inconsistent saved first-token fit counts')
    selected = select(pilot_receipt)
    spec = dict(version=1, first=source, pilot=pilot_receipt, splits=splits,
                divergent=info['divergent'], arms=plan(selected), budget=BUDGET,
                selection='strict passes, loose passes, smaller strength', selected=selected,
                start='neutral', target='angry', group='answer', schedule='all')
    freeze(OUT / 'protocol.json', spec)
    return spec, controls, digest(OUT / 'protocol.json')


def read_answer(q, name, receipt):
    path = OUT / 'answers' / name / f'{q}.json'
    if not path.exists():
        return None
    row = fit.read(path)
    if (row['protocol'], row['q'], row['arm']) != (receipt, q, name) or not isinstance(row['response'], str):
        raise ValueError(f'Incompatible saved answer {path}')
    return row


def evaluate(model, spec, controls, receipt, name, direction):
    _, layer, strength = spec['arms'][name]
    ids = spec['splits']['test']
    print(f'Starting {name} on {len(ids)} held-out prompts', flush=True)
    for i, q in enumerate(ids, 1):
        if read_answer(q, name, receipt) is not None:
            continue
        inputs = fit.checked_input(fit.SOURCE, controls[q, 'neutral'])
        with steer_layer(model.layers[layer], direction, strength, group='answer', schedule='all'):
            result = model.generate(*inputs)
        write_json(OUT / 'answers' / name / f'{q}.json',
                   dict(q=q, arm=name, protocol=receipt, response=result['response'],
                        response_tokens=result['response_tokens']))
        print(f'{name} {i}/{len(ids)} {q}', flush=True)


def compare(ids, controls, scores):
    result = {}
    for metric in METRICS:
        b = [controls[q, 'neutral']['metrics'][metric] for q in ids]
        a = [controls[q, 'angry']['metrics'][metric] for q in ids]
        y = [m[metric] for m in scores]
        stats = fit.paired(list(zip(b, y, strict=True)))
        stats.update(angry=sum(a), angry_only=sum(g and not x for x, g in zip(b, a)),
                     recovered=sum(t and g and not x for x, g, t in zip(b, a, y)))
        result[metric] = stats
    return result


def scored(name, spec, controls, receipt, bank, *, final=False):
    path = OUT / 'scores' / f'{name}.json'
    if path.exists():
        cached = fit.read(path)
        if (cached['protocol'], cached['arm'], cached['ids']) != (receipt, name, spec['splits']['test']):
            raise ValueError(f'Incompatible scores {path}')
        return cached['results']
    rows = []
    for q in spec['splits']['test']:
        row = read_answer(q, name, receipt)
        if row is not None:
            rows.append(dict(question_id=q, response=row['response']))
    if final and len(rows) != len(spec['splits']['test']):
        raise RuntimeError(f'Incomplete answers for {name}')
    if not rows:
        return None
    ids = [r['question_id'] for r in rows]
    scores = fit.ifeval.score(fit.SOURCE / 'release', bank, rows)
    result = compare(ids, controls, scores)
    if final:
        write_json(path, dict(protocol=receipt, arm=name, ids=ids, metrics=scores, results=result))
    return result


def display(name, results):
    n = results['strict_prompt']['pairs']
    print(f'{name} · {n} matched prompts')
    for key, s in results.items():
        lo, hi = s['ci95_gain_pp']
        print(f"  {key}: neutral {s['baseline_correct']/n:.1%} -> {s['steered_correct']/n:.1%} "
              f"({s['gain_pp']:+.2f} pp), angry {s['angry']/n:.1%}, "
              f"{s['wins']} rescued / {s['losses']} broken, angry-only {s['recovered']}/{s['angry_only']}, "
              f"95% CI [{lo:+.2f}, {hi:+.2f}] pp, McNemar p={s['mcnemar_exact_p']:.4g}")


def summary(final=False):
    if not (OUT / 'protocol.json').exists() and not final:
        print('No overnight results yet.')
        if (OUT / 'run.log').exists():
            print((OUT / 'run.log').read_text().splitlines()[-1:])
        return
    spec, controls, receipt = prepare()
    bank = fit.read(fit.SOURCE / 'plan.json')['bank']
    results = {}
    total = len(spec['arms']) * len(spec['splits']['test'])
    for name in spec['arms']:
        stats = scored(name, spec, controls, receipt, bank, final=final)
        if stats:
            results[name] = stats
    done = sum(r['strict_prompt']['pairs'] for r in results.values())
    print(selected_line(spec))
    print(f"{done}/{total} edits. Layer fit {len(list((OUT/'pairs').glob('*.pt')))}/{spec['divergent']}. "
          'Each setting uses its own matched neutral prompts. Unadjusted exploratory comparisons.')
    for name, stats in results.items():
        display(name, stats)
    if final:
        write_json(OUT / 'paired.json', dict(protocol=receipt, results=results))


def generate():
    import torch
    spec, controls, receipt = prepare()
    frozen = dev.load_vectors(spec['first'])
    bank = None
    with gpu(), torch.inference_mode():
        model = fit.Kimi(BUDGET)
        from kimia_infer.utils.sampler import KimiASampler
        if model.settings != fit.read(fit.SOURCE / 'model.json') or len(model.layers) != len(LAYERS):
            raise ValueError('Decoder differs from the pilot')
        for name, (mode, layer, _) in spec['arms'].items():
            if (OUT / 'scores' / f'{name}.json').exists():
                continue
            if layer == L12:
                direction = frozen[mode]
            else:
                if bank is None:
                    bank = layer_bank(model, KimiASampler, spec, controls, receipt, frozen['divergence'])
                direction = bank[layer]
            direction = direction.to(device=next(model.layers[layer].parameters()).device)
            evaluate(model, spec, controls, receipt, name, direction)
            # Keep the model resident. Scorer dependencies live in the DIFFA environment.
            subprocess.run([SCORER, '-u', __file__, 'score', name], cwd=ROOT, check=True)


def worker():
    print('Waiting for the full-answer 64-prompt Kimi pilot.', flush=True)
    with lock(dev.OUT / 'worker.lock', wait=True), lock(HANDOFF / 'queue.lock', wait=True):
        spec, _, _ = prepare()
        print(selected_line(spec), flush=True)
        print('Pilot lock released. Starting held-out Kimi IFEval.', flush=True)
        if any(not (OUT / 'scores' / f'{name}.json').exists() for name in spec['arms']):
            hub = first.space.HUB
            env = dict(os.environ, HF_HOME=str(hub.parent), HF_HUB_CACHE=str(hub),
                       HUGGINGFACE_HUB_CACHE=str(hub), HF_HUB_DISABLE_XET='1',
                       HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0')
            env.pop('TRANSFORMERS_CACHE', None)
            subprocess.run([KIMI_PYTHON, '-u', __file__, 'generate'], cwd=ROOT, env=env, check=True)
        summary(final=True)


def start():
    if ROOT.parent != Path('/workspace') or not KIMI_PYTHON.is_file() or not SCORER.is_file():
        raise RuntimeError('Start from the Phi checkout with the Kimi and DIFFA environments installed.')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'worker.lock').open('a') as lease, (OUT / 'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Already queued. Log: {log.name}')
            return
        if (OUT / 'paired.json').exists() and fit.read(OUT / 'paired.json')['protocol'] == prepare()[-1]:
            print('Overnight results already scored.')
            return
        child = subprocess.Popen([SCORER, '-u', __file__, 'worker'], cwd=ROOT,
                                 start_new_session=True, pass_fds=(lease.fileno(),),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued Kimi overnight IFEval, PID {child.pid}. Log: {log.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = dict(start=start, worker=worker, generate=generate, summary=summary)
    parser.add_argument('action', choices=[*actions, 'score'])
    parser.add_argument('arm', nargs='?')
    args = parser.parse_args()
    if args.action == 'score':
        if not args.arm:
            parser.error('score requires an arm')
        spec, controls, receipt = prepare()
        if args.arm not in spec['arms']:
            parser.error('unknown arm')
        bank = fit.read(fit.SOURCE / 'plan.json')['bank']
        display(args.arm, scored(args.arm, spec, controls, receipt, bank, final=True))
    else:
        actions[args.action]()
