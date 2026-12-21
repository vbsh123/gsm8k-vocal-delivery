"""Spoken Qwen2.5 follow-up. Frozen IFEval dev winner, per-task terrified minus neutral, all answer steps."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
from statistics import mean
import subprocess

import qwen25_reverse as sweep
from qwen25_reverse import qwen, old
from v2 import examples
from v2.benchmarks import ifeval, mathif, pbif
from v2.experiment import row_id
from v2.recordings import clip_path
from v2.reverse_ifeval import read
from v2.scoring import instruction_score, paired, paired_mean
from v2.utils import ROOT, digest, freeze, gpu, read_rows, seed, write_json

OUT = ROOT/'outputs/qwen25-spoken-1024-terrified-winner'
SOURCE = ROOT/'outputs/v2/kimi-spoken-2048'
LEGACY = ROOT/'outputs/qwen-spoken-1k-audio-l19-minus1'
ARMS = {'ifeval': (1,), 'mathif': (-1, 1), 'pbif': (-1, 1)}
BENCH = dict(mathif=mathif, pbif=pbif)
TOTAL = dict(ifeval=254, mathif=210, pbif=198)


def source(task, *, natural_out=None):
    """Use the original spoken audio and splits, never Kimi responses as controls."""
    src = SOURCE/task
    folder = (OUT if natural_out is None else natural_out)/task
    plan = read(src/'plan.json')
    if (plan['benchmark'], plan['placement'], plan['model']) != (task, 'spoken', 'kimi'):
        raise ValueError(f'Wrong spoken plan at {src}')
    examples.canonical_split(folder, plan)
    fit, test = examples.split_ids(folder/'split.json', plan['bank'], task)
    orders = list(pbif.ORDERS) if task == 'pbif' else ['']
    if len(test)*len(orders) != TOTAL[task] or len(fit) != len(test):
        raise ValueError(f'Unexpected {task} split')
    checksum = digest(src/'plan.json')
    hashes = {row_id(a['record']): a['audio_sha256'] for a in read_rows(src/'natural/scores.jsonl')
              if a['plan_sha256'] == checksum}
    records = {(r['question_id'], r['order'], r['style']): r for r in plan['records']}
    paths, splits = {}, {}
    requested = [('fit', fit, sweep.STYLES), ('test', test, ('neutral',))]
    if natural_out is not None:
        requested = [('test', test, sweep.STYLES)]
    for name, ids, styles in requested:
        splits[name] = {}
        for q in ids:
            for order in orders:
                key = row_id(records[q, order, 'neutral'])
                splits[name][key] = [q, order]
                for style in styles:
                    rec = records[q, order, style]
                    path = clip_path(src, rec['clip'])
                    if (rec['prompt'] != ifeval.INSTRUCTION or
                            read(path.with_suffix('.json'))['audio_sha256'] != hashes[row_id(rec)]):
                        raise ValueError(f'Wrong spoken input {task} {q} {order} {style}')
                    paths[key, style] = path
    spec = dict(benchmark=task, source=checksum, source_scores=digest(src/'natural/scores.jsonl'),
                budget=sweep.BUDGET, revision=qwen.REVISION, system=qwen.SYSTEM_PROMPT,
                transformers=qwen.TRANSFORMERS, fit=fit, test=test, orders=orders, start='neutral')
    prior = LEGACY/task/'protocol.json'
    saved = read(prior) if prior.exists() else {}
    if all(saved.get(k) == v for k, v in spec.items()):
        spec['prior'] = digest(prior)
    print(f'{task}: verified {len(paths)} WAVs, {len(splits["test"])} held-out inputs.')
    return spec, splits, paths


def previous(task, key, receipt):
    path = LEGACY/task/'answers/neutral'/f'{key}.json'
    if receipt and path.exists():
        row = read(path)
        if (row['protocol'], row['row'], row['arm']) != (receipt, key, 'neutral'):
            raise ValueError(f'Incompatible neutral control at {path}')
        return dict(response=row['response'], reused=str(path.relative_to(ROOT)))


def test_setup(groups, *, partial=False):
    """Verify the frozen layer against all dev scores before reading any test metrics."""
    root = sweep.OUT
    selection = read(root/'neutral/selection.json')
    dev_path = root/'neutral/dev/paired.json'
    dev = {int(k): v for k, v in read(dev_path).items()}
    selected = sweep.scoring.select(dev, len(groups['dev']), sweep.LAYERS)
    if selection['dev'] != digest(dev_path) or selection['layer'] != selected:
        raise ValueError('Saved winner differs from the completed development sweep')
    result = root/'neutral/test'
    checksum = digest(root/'fit.json')
    settings = dict(fit=checksum, start='neutral', ids=groups['test'], layers=[selected])
    if read(result/'settings.json') != settings:
        raise ValueError('Wrong held-out IFEval split, layer or fit')
    if not partial and read(result/'paired.json')[str(selected)]['strict_prompt']['n'] != len(groups['test']):
        raise ValueError('Expected complete held-out IFEval scores with the original split and fit')
    print(f'Using frozen IFEval dev winner L{selected:02d} for all steering tasks.')
    return selected


def ifeval_data(model, groups, receipt, winner, *, partial=False):
    root = sweep.OUT
    state = read(root/'fit.json')
    if state['protocol'] != receipt or len(state['steps']) != len(groups['fit']) or not (root/'fit.pt').exists():
        raise ValueError('Incomplete IFEval fit')
    # Reconstruct from the frozen sum. No inference or changes to the original fit.
    import torch
    saved = torch.load(root/'fit.pt', map_location='cpu', weights_only=True)
    if (saved['receipt'] != receipt or saved['steps'] != state['steps']
            or state['pairs'] != sum(step is not None for step in saved['steps']) or not state['pairs']):
        raise ValueError('Mismatched sweep checkpoint')
    vectors = (saved['total'] / state['pairs']).float()
    if (vectors.shape != (len(sweep.LAYERS), model.thinker.config.text_config.hidden_size)
            or sweep.sha256(vectors.numpy().tobytes()).hexdigest() != state['sha256']):
        raise ValueError('Changed IFEval direction')
    checksum = digest(root/'fit.json')
    controls = {}
    for q in groups['test']:
        base = sweep.control(q, receipt)
        path = root/'neutral/test'/f'L{winner:02d}'/f'{q}.json'
        if base is None and (not partial or path.exists()):
            raise ValueError(f'Missing IFEval control for {q}')
        controls[q] = {0: base} if base is not None else {}
        if partial and not path.exists():
            continue
        row = read(path)
        if (row['q'], row['layer'], row['fit'], row['start']) != (q, winner, checksum, 'neutral'):
            raise ValueError(f'Wrong IFEval reverse answer for {q}')
        controls[q][-1] = row
    return vectors, controls


def answer_path(task, key, strength):
    return OUT/task/f'x{strength:+d}'/f'{key}.json'


def generate(task, model, processor, inputs, test, vector, receipt, winner, bank=None, scorer=None, *, control_receipt=None):
    layer = model.thinker.model.layers[winner]
    strengths = (0, *ARMS[task]) if task != 'ifeval' or control_receipt else ARMS[task]
    for j, (key, (q, order)) in enumerate(test.items(), 1):
        x = None
        for strength in strengths:
            path = answer_path(task, key, strength)
            if path.exists():
                continue
            if x is None:
                x = inputs(key, 'neutral')
            hook = old.edit(layer, 'answer', vector, old.audio_mask(model, x), strength=strength) if strength else nullcontext()
            with hook:
                text, tokens = qwen.generate_tokens(model, processor, x, sweep.BUDGET)
            row = dict(protocol=receipt, key=key, q=q, order=order, strength=strength,
                       response=text, token_ids=tokens)
            if task == 'ifeval':
                row['scores'] = instruction_score(bank[q], text, scorer)
                if strength == 0:
                    # The interrupted sweep can reuse each new unedited control on resume.
                    freeze(sweep.OUT/'neutral/controls'/f'{q}.json',
                           dict(protocol=control_receipt, q=q, start='neutral', response=text,
                                token_ids=tokens, scores=row['scores']))
                    del row['token_ids']  # Same representation as controls imported below.
            write_json(path, row)
            print(f'{task} L{winner:02d} ×{strength:+d} {j}/{len(test)} ({j/len(test):.1%}) · {q} {order}')


def run_task(task, model, processor, prompt, bank, groups, hashes, parent, winner, *, partial=False):
    folder = OUT/task
    if task == 'ifeval':
        test = {q: [q, ''] for q in groups['test']}
        paths = sweep.verified_clips({'test': groups['test']}, hashes)
        vectors, controls = ifeval_data(model, groups, parent, winner, partial=partial)
        spec = dict(benchmark=task, original_fit=digest(sweep.OUT/'fit.json'))
        scorer = ifeval.official_scorer(sweep.OUT/'release')
    else:
        spec, splits, paths = source(task)
        test = splits['test']
        scorer = None

    def inputs(key, style):
        return qwen.prepare_inputs(model, processor, paths[key, style], prompt)

    spec.update(parent=parent, layer=winner, direction='terrified-minus-neutral', fit_at='first divergence',
                schedule='all answer predictions', strengths=list(ARMS[task]), items=test)
    freeze(folder/'protocol.json', spec)
    receipt = digest(folder/'protocol.json')
    if task != 'ifeval':
        vectors = sweep.fit(model, processor, inputs, list(splits['fit']), receipt, out=folder)
    freeze(folder/'vector.json', dict(protocol=receipt, sha256=sweep.sha256(vectors[winner].numpy().tobytes()).hexdigest()))
    token = digest(folder/'vector.json')
    for key, (q, order) in test.items():
        if task == 'ifeval':
            for strength, row in controls[key].items():
                freeze(answer_path(task, key, strength), dict(protocol=token, key=key, q=q, order=order,
                       strength=strength, response=row['response'], scores=row['scores']))
        elif not answer_path(task, key, 0).exists():
            row = previous(task, key, spec.get('prior'))
            if row is not None:
                write_json(answer_path(task, key, 0), dict(protocol=token, key=key, q=q, order=order,
                                                           strength=0, **row))
    generate(task, model, processor, inputs, test, vectors[winner].to(model.device), token, winner, bank, scorer,
             control_receipt=parent if partial else None)


def compare(a, b, binary):
    pairs = list(zip(a, b, strict=True))
    stats = paired(pairs) if binary else paired_mean([y-x for x,y in pairs])
    return dict(n=len(a), before=mean(a), after=mean(b), **stats)


def metrics(task, rows):
    if task == 'ifeval':
        return [{mode+'_'+k: mean(v) if k == 'instructions' else v
                 for mode, values in row['scores'].items() for k, v in values.items()} for row in rows]
    src = SOURCE/task
    return BENCH[task].score(src/'release', read(src/'plan.json')['bank'],
                             [dict(question_id=r['q'], response=r['response']) for r in rows])


def score(task, final=False, *, positive=False):
    folder = OUT/task
    spec = read(folder/'protocol.json')
    if read(folder/'vector.json')['protocol'] != digest(folder/'protocol.json'):
        raise ValueError(f'Changed {task} protocol')
    token = digest(folder/'vector.json')
    rows, keys = [], []
    for key, (q, order) in spec['items'].items():
        for s in (0, -1, 1):
            path = answer_path(task, key, s)
            if not path.exists():
                if final and not (positive and s == -1):
                    raise ValueError(f'Missing {path}')
                continue
            row = read(path)
            if (row['protocol'], row['key'], row['q'], row['order'], row['strength']) != (token, key, q, order, s):
                raise ValueError(f'Incompatible answer at {path}')
            rows.append(row)
            keys.append((key, s))
    if not rows:
        return {}
    scores = dict(zip(keys, metrics(task, rows), strict=True))
    results = {}
    if positive:
        # Do not let an unfinished reverse arm shrink the positive vs neutral sample.
        matched = [key for key in spec['items'] if (key, 0) in scores and (key, 1) in scores]
        if matched:
            for metric in scores[matched[0], 0]:
                values = [[scores[k, s][metric] for k in matched] for s in (0, 1)]
                results[f'All available 0 → +1 {metric}'] = compare(*values, binary=isinstance(values[0][0], bool))
    for order in spec.get('orders', ['']):
        for a, b in [(0, 1), (0, -1), (1, -1)]:
            matched = [key for key, (_, o) in spec['items'].items()
                       if o == order and all((key, s) in scores for s in (0, -1, 1))]
            if not matched:
                continue
            for name in scores[matched[0], a]:
                if name == 'instructions':
                    continue
                values = [[scores[k, s][name] for k in matched] for s in (a, b)]
                label = f'{order} {a:+d} → {b:+d} {name}'.strip()
                results[label] = compare(*values, binary=isinstance(values[0][0], bool))
    if final:
        write_json(folder/('positive.json' if positive else 'paired.json'), dict(protocol=token, results=results,
                   scores=[dict(key=k, strength=s, metrics=m) for (k,s),m in scores.items()]))
    return results


def report(results):
    for label, r in results.items():
        p = r.get('p', r.get('mcnemar_exact_p'))
        pv = f'{p:.4g}' if p is not None else 'n/a'
        flips = f" {r['wins']}/{r['losses']} rescued/broken" if 'wins' in r else ''
        print(f"  {label} N={r['n']} {r['before']:.2%} → {r['after']:.2%} "
              f"({r['gain_pp']:+.2f} pp){flips} p={pv}")


def summary(only=None):
    selection = OUT/'selection.json'
    label = f"L{read(selection)['layer']:02d}" if selection.exists() else 'awaiting follow-up'
    print(f'Spoken Qwen2.5 · terrified {label} · 1024 tokens · unadjusted paired tests')
    for task, strengths in ARMS.items():
        if only and task != only:
            continue
        folder = OUT/task
        n = TOTAL[task]
        done = sum(1 for s in strengths for _ in (folder/f'x{s:+d}').glob('*.json'))
        count = len(list((folder/'pairs').glob('*.json')))
        fit = 'reused' if task == 'ifeval' else f'{count}/{n}'
        print(f'{task} fit {fit} · edits {done}/{n*len(strengths)} ({done/(n*len(strengths)):.1%})')
        if (folder/'paired.json').exists():
            report(read(folder/'paired.json')['results'])
        elif done:
            positive = task == 'ifeval' and len(list((folder/'x-1').glob('*.json'))) < n
            if positive:
                print('All available neutral/+1 pairs first. Other comparisons use complete triples only.')
            report(score(task, positive=positive))


def run(only=None, *, partial=False):
    import torch
    bank, groups, hashes = sweep.plan()
    if read(sweep.OUT/'protocol.json') != sweep.protocol(groups, torch.__version__):
        raise ValueError('Incompatible Qwen2.5 sweep protocol')
    parent = digest(sweep.OUT/'protocol.json')
    winner = test_setup(groups, partial=partial)
    freeze(OUT/'selection.json', dict(layer=winner, parent=parent,
                                     selection=digest(sweep.OUT/'neutral/selection.json')))
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    if partial and only != 'ifeval':
        raise ValueError('Priority steering is limited to IFEval')
    requested = (only,) if only else ARMS
    tasks = [task for task in requested if not (OUT/task/'paired.json').exists()]
    if partial and (OUT/'ifeval/positive.json').is_file():
        tasks = []
    if not tasks:
        print(f'Requested L{winner:02d} steering already scored.')
        return
    with gpu(), torch.inference_mode():
        seed()
        model, processor = qwen.load_model()
        prompt = processor.apply_chat_template(qwen.conversation(ifeval.INSTRUCTION),
                                                tokenize=False, add_generation_prompt=True)
        for task in tasks:
            run_task(task, model, processor, prompt, bank, groups, hashes, parent, winner, partial=partial)
            action = 'score-positive' if partial else 'score'
            subprocess.run([old.SCORER, '-u', __file__, action, task], env=env, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'summary', 'check', 'score', 'positive', 'score-positive', 'pause-reverse'])
    parser.add_argument('task', nargs='?', choices=list(ARMS))
    args = parser.parse_args()
    if args.action == 'pause-reverse':
        import torch
        from run_queues.qwen25_priority import pause_reverse
        _, groups, hashes = sweep.plan()
        if read(sweep.OUT/'protocol.json') != sweep.protocol(groups, torch.__version__):
            raise ValueError('Incompatible Qwen2.5 sweep protocol')
        test_setup(groups, partial=True)
        sweep.verified_clips({'test': groups['test']}, hashes)
        pause_reverse(sweep.OUT)
    elif args.action == 'positive':
        run('ifeval', partial=True)
    elif args.action == 'score-positive':
        report(score('ifeval', final=True, positive=True))
    elif args.action == 'run':
        run(args.task)
    elif args.action == 'check':
        _, groups, hashes = sweep.plan()
        sweep.verified_clips({'test': groups['test']}, hashes)
        for task in BENCH:
            source(task)
    elif args.action == 'score':
        report(score(args.task, final=True))
    else:
        summary(args.task)
