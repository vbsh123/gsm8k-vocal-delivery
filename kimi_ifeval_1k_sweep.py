"""Fresh 1k spoken Kimi IFEval. Select an L12 method on dev before the layer sweep."""
import argparse
from contextlib import nullcontext
import fcntl
import os
import subprocess

import kimi_ifeval_aligned_fit as fit
import kimi_ifeval_first as first
import kimi_ifeval_overnight as overnight
from kimi_ifeval_1k_layers_x2 import archived, AUDIO_SOURCE
from v2.kimi import steer_layer
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / 'outputs/kimi-spoken-ifeval-1024-fresh-sweep'
BUDGET = 1024
L12 = 12
LAYERS = fit.ALL_LAYERS
STYLES = ('neutral', 'angry')
# Fit, prediction schedule. "five" is the original sparse matched-prefix schedule.
METHODS = [('divergence', 'all'), ('aligned', 'all'), ('first', 'all'), ('whole', 'all'),
           ('divergence', 'first'), ('aligned', 'first'), ('first', 'first'),
           ('positions', '1to5'), ('aligned', 'five'), ('whole', 'five')]
STRENGTHS = (0.5, 1, 1.5, 2)
DEV = {f'{mode}-{schedule}-x{s}': [mode, schedule, L12, s]
       for mode, schedule in METHODS for s in STRENGTHS}
DEV['aligned-five-x-1'] = ['aligned', 'five', L12, -1]


def prepare():
    # The existing input directory supplies only recordings, prompts and decoder metadata.
    source = fit.SOURCE
    plan = fit.read(source / 'plan.json')
    if ((plan['benchmark'], plan['placement'], plan['model']) != ('ifeval', 'spoken', 'kimi')
            or plan.get('kimi_audio_first')):
        raise ValueError('Expected original-order spoken Kimi IFEval inputs')
    splits = fit.partition(fit.read(fit.SPLIT))
    bank = archived(AUDIO_SOURCE)['ifeval']
    ids = set(sum(splits.values(), []))
    if set(plan['bank']) != ids or plan['bank'] != bank['bank']:
        raise ValueError('Unexpected spoken IFEval questions')
    hashes = {(q, s): h for q, order, s, h, size in bank['clips'] if not order}
    inputs = {}
    for r in plan['records']:
        key = r['question_id'], r['style']
        if r['style'] in STYLES:
            if key in inputs or r['prompt'] != fit.ifeval.INSTRUCTION or r['order']:
                raise ValueError(f'Unexpected input {key}')
            inputs[key] = dict(record=r, audio_sha256=hashes[key])
    if set(inputs) != {(q, s) for q in ids for s in STYLES}:
        raise ValueError('Incomplete neutral/angry input pairs')
    settings = fit.read(source / 'model.json')
    settings['decoding']['max_new_tokens'] = BUDGET
    spec = dict(version=1, budget=BUDGET, model=settings, splits=splits,
                input_plan=digest(source / 'plan.json'), audio_manifest=digest(AUDIO_SOURCE),
                group='answer', target='angry', start='neutral', dev=DEV,
                layers=list(LAYERS), positions=list(fit.POSITIONS),
                selection='strict, loose, smaller absolute strength, positive, declared method order')
    freeze(OUT / 'protocol.json', spec)
    return spec, inputs, digest(OUT / 'protocol.json')


def collect(model, sampler, inputs):
    """Free 1k generations for whole and divergence. Replay neutral history for aligned fits."""
    import torch
    if model.budget != BUDGET:
        raise ValueError('Expected fresh 1024-token fitting traces')
    n, a = [fit.trace(model, sampler, x, layers=(L12,), positions=range(BUDGET)) for x in inputs]
    idx = next((i for i, (x, y) in enumerate(zip(n['ids'], a['ids'])) if x != y), None)
    if idx is None and n['ids'] != a['ids']:
        raise ValueError('Different stream lengths without a differing prediction including EOS')
    replay = fit.trace(model, sampler, inputs[1], forced=n['ids'][:max(fit.POSITIONS)+1],
                       layers=(L12,), positions=range(max(fit.POSITIONS)+1))
    shared = min(len(replay['ids']), idx + 1 if idx is not None else BUDGET)
    if replay['ids'][:shared] != a['ids'][:shared]:
        raise ValueError('Angry predictions differ at the shared prefix')
    aligned, _ = fit.aligned_difference(n, replay, (L12,))
    early = torch.stack([replay['snapshots'][L12, i] - n['snapshots'][L12, i]
                         for i in range(min(5, len(n['ids'])))])
    values = dict(aligned=aligned.cpu(), positions=early.cpu(), first=early[:1].cpu(),
                  whole=(a['means'][L12] - n['means'][L12])[None].cpu())
    if idx is not None:
        values['divergence'] = (a['snapshots'][L12, idx] - n['snapshots'][L12, idx])[None].cpu()
    return dict(values=values, prediction=None if idx is None else idx+1,
                ids=[n['ids'], a['ids']], responses=[n['answer'], a['answer']])


def read_pair(q, receipt):
    row = overnight.tensor(OUT / 'pairs' / f'{q}.pt')
    if (row['q'], row['protocol']) != (q, receipt):
        raise ValueError(f'Incompatible fit for {q}')
    return row


def refit(model, sampler, inputs, row, mode):
    """Capture just the winning representation at every layer on the same fit prompts."""
    import torch
    if mode == 'divergence' and row['prediction'] is None:
        return None
    cap = {'aligned': max(fit.POSITIONS)+1, 'positions': 5, 'first': 1, 'divergence': row['prediction'],
           'whole': BUDGET}[mode]
    positions = (cap-1,) if mode in ('divergence', 'whole') else range(cap)
    n = fit.trace(model, sampler, inputs[0], layers=LAYERS, positions=positions, short=True)
    if n['ids'] != row['ids'][0][:cap]:
        raise ValueError('Neutral fit replay changed')
    forced = mode in ('aligned', 'positions')
    a = fit.trace(model, sampler, inputs[1], layers=LAYERS, positions=positions,
                  short=True, forced=n['ids'] if forced else None)
    if not forced and a['ids'] != row['ids'][1][:cap]:
        raise ValueError('Angry fit replay changed')
    if mode == 'aligned':
        delta = fit.aligned_difference(n, a, LAYERS)[0][:, None, :]
    elif mode == 'whole':
        delta = torch.stack([a['means'][l] - n['means'][l] for l in LAYERS])[:, None, :]
    else:
        delta = torch.stack([torch.stack([a['snapshots'][l, i] - n['snapshots'][l, i]
                                         for i in positions if i < len(n['ids'])]) for l in LAYERS])
    if not torch.equal(delta[L12].cpu(), row['values'][mode]):
        raise ValueError(f"L12 {mode} fit changed for {row['q']}")
    return delta.cpu()


def directions(model, sampler, ids, records, receipt, mode=None):
    """Average paired deltas with separate denominators for missing positions and disagreements."""
    import torch
    folder = OUT / ('pilot' if mode is None else 'layers')
    path = folder / 'vectors.pt'
    if path.exists():
        data = overnight.tensor(path)
        if (data['protocol'], data['mode']) != (receipt, mode):
            raise ValueError(f'Wrong vector bank in {folder}')
        return data['vectors']
    sums, counts = {}, {}
    checkpoint = folder / 'partial.pt'
    start = 0
    if mode and checkpoint.exists():
        state = overnight.tensor(checkpoint)
        if (state['protocol'], state['mode']) != (receipt, mode):
            raise ValueError('Wrong refit checkpoint')
        start, sums, counts = state['done'], state['sums'], state['counts']
    for j, q in enumerate(ids[start:], start+1):
        pair = OUT / 'pairs' / f'{q}.pt'
        if not pair.exists():
            if mode:
                raise ValueError(f'Missing L12 pair {q}')
            item = collect(model, sampler, [records[q, s] for s in STYLES])
            fit.save_tensor(pair, dict(protocol=receipt, q=q, **item))
        row = read_pair(q, receipt)
        if mode:
            values = {mode: refit(model, sampler, [records[q, s] for s in STYLES], row, mode)}
        else:
            write_json(OUT / 'fit' / f'{q}.json', dict(protocol=receipt, q=q, prediction=row['prediction'],
                       neutral=row['responses'][0], angry=row['responses'][1]))
            values = {k: v[None] for k, v in row['values'].items()}
        for key, value in values.items():
            if value is None:
                continue
            columns = 5 if key == 'positions' else 1
            if key not in sums:
                sums[key] = torch.zeros(value.shape[0], columns, value.shape[-1], dtype=torch.float64)
                counts[key] = torch.zeros(columns, dtype=torch.long)
            sums[key][:, :value.shape[1]] += value.double()
            counts[key][:value.shape[1]] += 1
        if mode and j % 10 == 0:
            fit.save_tensor(checkpoint, dict(protocol=receipt, mode=mode, done=j, sums=sums, counts=counts))
        print(f'{mode or "L12"} fit {j}/{len(ids)} {q}', flush=True)
    if set(sums) != ({mode} if mode else {m for m, _ in METHODS}) or any(not c.all() for c in counts.values()):
        raise ValueError('Insufficient fit pairs')
    vectors = {k: (v / counts[k][:, None]).float() for k, v in sums.items()}
    if any(not v.isfinite().all() or not v.norm(dim=-1).all() for v in vectors.values()):
        raise ValueError('Invalid fitted direction')
    if mode:
        original = overnight.tensor(OUT / 'pilot/vectors.pt')['vectors'][mode][0]
        if not torch.equal(original, vectors[mode][L12]):
            raise ValueError('L12 direction changed in the layer sweep')
    fit.save_tensor(path, dict(protocol=receipt, mode=mode, vectors=vectors, counts=counts))
    write_json(folder / 'counts.json', {k: v.tolist() for k, v in counts.items()})
    return vectors


def intervention(model, setting, vector):
    mode, schedule, layer, strength = setting
    block = model.layers[layer]
    if schedule == '1to5':
        return first.edit(block, vector, strength)
    if schedule == 'five':
        return fit.edit(model, layer, vector[0], strength)
    return steer_layer(block, vector[0], strength, group='answer', schedule=schedule)


def choose(results, n):
    if set(results) != set(DEV) or any(result[m]['pairs'] != n for result in results.values()
                                     for m in overnight.METRICS):
        raise ValueError('Require complete scores for every L12 setting before selection')

    def rank(name):
        strength = DEV[name][-1]
        return (*(results[name][m]['steered_correct'] for m in overnight.METRICS),
                -abs(strength), strength)
    return max(DEV, key=rank)


def layer_plan(winner):
    mode, schedule, _, strength = DEV[winner]
    order = [L12, 9] + [l for l in LAYERS if l not in (L12, 9)]
    return {f'{mode}-{schedule}-L{l:02d}-x{strength}': [mode, schedule, l, strength] for l in order}


def evaluate(model, records, split, ids, receipt, arms, vectors):
    folder = OUT / split
    edits = {}
    for name, (mode, _, layer, _) in arms.items():
        block = model.layers[layer]
        edits[name] = vectors[mode][0 if split == 'dev' else layer].to(next(block.parameters()).device)
    for j, q in enumerate(ids, 1):
        for name in (*STYLES, *arms):
            path = folder / name / f'{q}.json'
            if path.exists():
                continue
            style = name if name in STYLES else 'neutral'
            ctx = intervention(model, arms[name], edits[name]) if name in arms else nullcontext()
            with ctx:
                result = model.generate(*records[q, style])
            write_json(path, dict(q=q, arm=name, protocol=receipt, **result))
        print(f'{split} {j}/{len(ids)} matched through {q}', flush=True)


def score(split, ids, receipt, arms, final=False):
    folder = OUT / split
    cache = folder / 'paired.json'
    if cache.exists():
        data = fit.read(cache)
        if (data['protocol'], data['ids'], data['arms']) != (receipt, ids, arms):
            raise ValueError(f'Incompatible cached results in {folder}')
        print(f'{split} {len(arms)*len(ids)} edits scored, {len(ids)} matched.')
        return data['results']
    names = (*STYLES, *arms)
    matched = [q for q in ids if all((folder / name / f'{q}.json').is_file() for name in names)]
    edits = sum(len(list((folder / a).glob('*.json'))) for a in arms)
    print(f'{split} {edits}/{len(arms)*len(ids)} edits, {len(matched)}/{len(ids)} matched.')
    if final and matched != ids:
        raise ValueError(f'Incomplete {split} answers')
    if not matched:
        return {}
    bank = fit.read(fit.SOURCE / 'plan.json')['bank']
    rows = []
    for name in names:
        for q in matched:
            row = fit.read(folder / name / f'{q}.json')
            if ((row['protocol'], row['arm'], row['q']) != (receipt, name, q)
                    or not isinstance(row['response'], str)):
                raise ValueError(f'Wrong saved response for {name} on {q}')
            rows.append(dict(question_id=q, response=row['response']))
    scores = fit.ifeval.score(fit.SOURCE / 'release', bank, rows)
    n = len(matched)
    if len(scores) != n * len(names):
        raise ValueError('Incomplete IFEval scores')
    metrics = {name: scores[i*n:(i+1)*n] for i, name in enumerate(names)}
    controls = {(q, s): dict(metrics=m) for s in STYLES for q, m in zip(matched, metrics[s], strict=True)}
    results = {name: overnight.compare(matched, controls, metrics[name]) for name in arms}
    if final:
        write_json(cache, dict(protocol=receipt, ids=matched, arms=arms, metrics=metrics, results=results))
    return results


def selection(spec, receipt, *, final=False):
    folder = OUT / 'dev'
    results = score('dev', spec['splits']['dev'], receipt, DEV, final=final)
    if not final and not (OUT / 'selection.json').exists():
        return results, None
    winner = choose(results, len(spec['splits']['dev']))
    decision = dict(protocol=receipt, dev=digest(folder / 'paired.json'), winner=winner,
                    vectors=digest(OUT / 'pilot/vectors.pt'), arms=layer_plan(winner))
    if final:
        freeze(OUT / 'selection.json', decision)
    elif fit.read(OUT / 'selection.json') != decision:
        raise ValueError('Different frozen selection')
    values = results[winner]['strict_prompt']
    print(f"Frozen L12 winner: {winner}. Dev strict {values['baseline_correct']} -> "
          f"{values['steered_correct']}/{values['pairs']}, {values['gain_pp']:+.2f} pp.")
    return results, decision


def report(results):
    for key, stats in results.items():
        overnight.display(key, stats)


def summary(action='summary'):
    if not (OUT / 'protocol.json').exists() and action == 'summary':
        print('No 1k sweep yet.')
        return
    spec, _, receipt = prepare()
    print(f"1k spoken IFEval · {len(list((OUT / 'pairs').glob('*.pt')))}/190 fresh L12 pairs.")
    counts = OUT / 'pilot/counts.json'
    if counts.exists():
        print('Divergent pairs:', fit.read(counts)['divergence'][0])
    print('Matched 1k controls. Exploratory comparisons with unadjusted p-values.')
    dev, decision = selection(spec, receipt, final=action == 'select')
    if not decision or action in ('select', 'dev'):
        report(dev)
        return
    report({decision['winner']: dev[decision['winner']]})
    results = score('test', spec['splits']['test'], digest(OUT / 'selection.json'),
                    decision['arms'], final=action == 'finish')
    report(results)


def checked_inputs(inputs):
    return {k: fit.checked_input(fit.SOURCE, row) for k, row in inputs.items()}


def generate():
    import torch
    spec, inputs, receipt = prepare()
    ids = spec['splits']
    records = checked_inputs(inputs)
    with gpu(), torch.inference_mode():
        model = fit.Kimi(BUDGET)
        from kimia_infer.utils.sampler import KimiASampler
        if model.settings != spec['model'] or len(model.layers) != len(LAYERS):
            raise ValueError('Kimi model or decoder mismatch')
        vectors = directions(model, KimiASampler, ids['fit'], records, receipt)
        pilot = digest(OUT / 'pilot/vectors.pt')
        evaluate(model, records, 'dev', ids['dev'], receipt, DEV, vectors)
        subprocess.run([overnight.SCORER, '-u', __file__, 'select'], cwd=ROOT, check=True)
        decision = fit.read(OUT / 'selection.json')
        if (decision['protocol'], decision['vectors']) != (receipt, pilot):
            raise ValueError('The frozen pilot changed during selection')
        mode = DEV[decision['winner']][0]
        vectors = directions(model, KimiASampler, ids['fit'], records, receipt, mode)
        evaluate(model, records, 'test', ids['test'], digest(OUT / 'selection.json'), decision['arms'], vectors)


def worker():
    print('Waiting for existing Kimi jobs and the GPU.', flush=True)
    with lock(overnight.HANDOFF / 'queue.lock', wait=True):
        env = dict(os.environ, HF_HOME=str(first.space.HUB.parent), HF_HUB_DISABLE_XET='1')
        env.pop('TRANSFORMERS_CACHE', None)
        subprocess.run([overnight.KIMI_PYTHON, '-u', __file__, 'generate'], cwd=ROOT, env=env, check=True)
        summary('finish')


def start():
    if not overnight.SCORER.is_file() or not overnight.KIMI_PYTHON.is_file():
        raise RuntimeError('Use the Phi checkout with both the scoring and Kimi environments.')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'worker.lock').open('a') as lease, (OUT / 'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Already queued. Log: {log.name}')
            return
        prepare()
        if (OUT / 'test/paired.json').is_file():
            print('1k sweep already scored.')
            return
        child = subprocess.Popen([overnight.SCORER, '-u', __file__, 'worker'], cwd=ROOT,
                                 start_new_session=True, pass_fds=(lease.fileno(),),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued 1k Kimi spoken IFEval, PID {child.pid}. Log: {log.name}')
        print(f'L12: {len(DEV)} settings × 64 dev prompts. Winner: {len(LAYERS)} layers × 254 test prompts.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = dict(start=start, worker=worker, generate=generate)
    parser.add_argument('action', choices=[*actions, 'dev', 'summary', 'select', 'finish'])
    action = parser.parse_args().action
    if action in actions:
        actions[action]()
    else:
        summary(action)
