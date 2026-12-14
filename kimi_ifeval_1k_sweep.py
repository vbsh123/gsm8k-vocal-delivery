"""Fresh 1k spoken Kimi IFEval. Select an L12 method on dev before the layer sweep."""
import argparse
from contextlib import nullcontext
import fcntl
import os
import subprocess

import kimi_ifeval_aligned_fit as fit
from run_queues.kimi_phi_space import HUB
import kimi_ifeval_overnight as overnight
from kimi_ifeval_1k_layers_x2 import archived, AUDIO_SOURCE
from v2.kimi import steer_layer
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / 'outputs/kimi-spoken-ifeval-1024-divergence-sweep'
BUDGET = 1024
L12 = 12
LAYERS = fit.ALL_LAYERS
STYLES = ('neutral', 'angry')
STRENGTHS = (0.5, 1, 1.5, 2)
DEV = {f'divergence-{schedule}-x{s}': [schedule, L12, s]
       for schedule in ('first', 'all') for s in STRENGTHS}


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
                layers=list(LAYERS), fit='first differing native prediction',
                selection='strict, loose, smaller strength, first only')
    freeze(OUT / 'protocol.json', spec)
    return spec, inputs, digest(OUT / 'protocol.json')


def collect(model, sampler, inputs):
    """Find a fresh first difference including EOS, then capture all layers at that prediction."""
    import torch
    if model.budget != BUDGET:
        raise ValueError('Expected fresh 1024-token fitting traces')
    n, a = [fit.trace(model, sampler, x, positions=range(BUDGET)) for x in inputs]
    idx = next((i for i, (x, y) in enumerate(zip(n['ids'], a['ids'])) if x != y), None)
    row = dict(neutral=n['answer'], angry=a['answer'], prediction=None)
    if idx is None:
        if n['ids'] != a['ids']:
            raise ValueError('Different stream lengths without a differing prediction including EOS')
        return row, None
    row.update(prediction=idx+1, tokens=[n['ids'][idx], a['ids'][idx]])
    # The native histories are identical before this prediction. Neither token has been consumed.
    traces = [fit.trace(model, sampler, x, short=True, layers=LAYERS, positions=(idx,))
              for x in inputs]
    for original, replay in zip((n, a), traces):
        if replay['ids'] != original['ids'][:idx+1]:
            raise ValueError('Different predictions during first-disagreement replay')
    neutral, angry = [r['snapshots'] for r in traces]
    delta = torch.stack([angry[l, idx] - neutral[l, idx] for l in LAYERS]).cpu()
    if not delta.isfinite().all():
        raise ValueError('Invalid divergence delta')
    return row, delta


def directions(model, sampler, ids, records, receipt):
    """Keep one running sum on disk. Only pairs with a disagreement contribute to the mean."""
    import torch
    path = OUT / 'vectors.pt'
    checkpoint = OUT / 'partial.pt'
    if path.exists():
        saved = overnight.tensor(path)
        if (saved['protocol'], saved['ids']) != (receipt, ids):
            raise ValueError('Wrong vector bank')
        return saved['vectors']
    total, count, start = None, 0, 0
    if checkpoint.exists():
        state = overnight.tensor(checkpoint)
        start = len(state['ids'])
        if (state['protocol'], state['ids']) != (receipt, ids[:start]):
            raise ValueError('Wrong fitting checkpoint')
        total, count = state['total'], state['count']
    for j, q in enumerate(ids[start:], start+1):
        row, delta = collect(model, sampler, [records[q, s] for s in STYLES])
        if delta is not None:
            total = delta.double() if total is None else total + delta.double()
            count += 1
        write_json(OUT / 'fit' / f'{q}.json', dict(protocol=receipt, q=q, **row))
        fit.save_tensor(checkpoint, dict(protocol=receipt, ids=ids[:j], total=total, count=count))
        print(f'Fit {j}/{len(ids)} pairs · {count} disagreements · {q}', flush=True)
    if not count:
        raise ValueError('No divergence within 1024 tokens')
    vectors = (total / count).float()
    if not vectors.isfinite().all() or not vectors.norm(dim=-1).all():
        raise ValueError('Invalid fitted direction')
    fit.save_tensor(path, dict(protocol=receipt, ids=ids, count=count, vectors=vectors))
    return vectors


def intervention(model, setting, vector):
    schedule, layer, strength = setting
    return steer_layer(model.layers[layer], vector, strength, group='answer', schedule=schedule)


def choose(results, n):
    if set(results) != set(DEV) or any(result[m]['pairs'] != n for result in results.values()
                                     for m in overnight.METRICS):
        raise ValueError('Require complete scores for every L12 setting before selection')

    def rank(name):
        strength = DEV[name][-1]
        return (*(results[name][m]['steered_correct'] for m in overnight.METRICS),
                -strength)
    return max(DEV, key=rank)


def layer_plan(winner):
    schedule, _, strength = DEV[winner]
    order = [L12, 9] + [l for l in LAYERS if l not in (L12, 9)]
    return {f'divergence-{schedule}-L{l:02d}-x{strength}': [schedule, l, strength] for l in order}


def evaluate(model, records, split, ids, receipt, arms, vectors):
    folder = OUT / split
    edits = {}
    for name, (_, layer, _) in arms.items():
        block = model.layers[layer]
        edits[name] = vectors[layer].to(next(block.parameters()).device)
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
                    vectors=digest(OUT / 'vectors.pt'), arms=layer_plan(winner))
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
    rows = [fit.read(p) for p in (OUT / 'fit').glob('*.json')]
    diff = [r['prediction'] for r in rows if r['prediction'] is not None]
    print(f"1k spoken IFEval · {len(rows)}/190 pairs. First difference at token 1: {diff.count(1)}, "
          f"by token 5: {sum(i <= 5 for i in diff)}, anywhere: {len(diff)}.")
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
        pilot = digest(OUT / 'vectors.pt')
        evaluate(model, records, 'dev', ids['dev'], receipt, DEV, vectors)
        subprocess.run([overnight.SCORER, '-u', __file__, 'select'], cwd=ROOT, check=True)
        decision = fit.read(OUT / 'selection.json')
        if (decision['protocol'], decision['vectors']) != (receipt, pilot):
            raise ValueError('The frozen pilot changed during selection')
        evaluate(model, records, 'test', ids['test'], digest(OUT / 'selection.json'), decision['arms'], vectors)


def worker():
    print('Waiting for existing Kimi jobs and the GPU.', flush=True)
    with lock(overnight.HANDOFF / 'queue.lock', wait=True):
        env = dict(os.environ, HF_HOME=str(HUB.parent), HF_HUB_DISABLE_XET='1')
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
