"""Kimi spoken 1k. Fit at first divergence and steer every answer prediction."""
import argparse
from contextlib import ExitStack, nullcontext
import fcntl
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

# Also support uploading just this file next to the checkout and running from its root.
if __name__ == '__main__' and Path('kimi_ifeval_1k_sweep.py').is_file():
    sys.path.insert(0, str(Path.cwd()))

import kimi_ifeval_1k_sweep as sweep
import kimi_spoken_l12 as spoken
from kimi_ifeval_aligned_fit import checked_input, read
from run_queues.kimi_x2_after_qwen import KIMI_PYTHON, SCORER, OUT as HANDOFF
from v2.experiment import row_id, save_tensor
from v2.scoring import paired, paired_mean
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

SCRIPT = Path(__file__).resolve()
OUT = ROOT / 'outputs/kimi-spoken-1k-divergence-all'
TASKS = ('ifeval', 'mathif', 'pbif')
# The original queue leaves angry IFEval to the layer sweeps.
JOBS = tuple((task, style) for style in spoken.EMOTIONS for task in TASKS
             if (task, style) != ('ifeval', 'angry'))


def folder(layer, strength):
    return OUT / f'L{layer:02d}-x{str(float(strength)).removesuffix(".0")}'


def prepare(task):
    root = OUT / task
    train, test, orders, model, plan, scores, inputs = spoken.spoken_cohort(task, root, sweep.BUDGET)
    spec = dict(task=task, fit=train, test=test, orders=orders, model=model, plan=plan,
                scores=scores, budget=sweep.BUDGET, start='neutral', layers=list(sweep.LAYERS),
                fit_at='first differing native prediction', group='answer', schedule='all')
    freeze(root / 'protocol.json', spec)
    return spec, inputs, digest(root / 'protocol.json')


def records(spec, inputs, split):
    for q in spec[split]:
        for order in spec['orders']:
            base = inputs[q, order, 'neutral']
            yield q, order, base, row_id(base['record'])


def original_sweep(spec):
    """Check the 1k baseline and held-out split without modifying the sweep."""
    root = sweep.OUT
    protocol = read(root / 'protocol.json')
    selection = read(root / 'selection.json')
    if (protocol['budget'] != spec['budget'] or protocol['model'] != spec['model']
            or protocol['input_plan'] != spec['plan'] or protocol['target'] != 'angry'
            or protocol['start'] != 'neutral' or protocol['group'] != 'answer'
            or any(protocol['splits'][k] != spec[k] for k in ('fit', 'test'))
            or selection['protocol'] != digest(root / 'protocol.json')
            or selection['winner'] != 'divergence-all-x2'):
        raise ValueError('Incompatible 1k IFEval sweep')
    receipt = digest(root / 'selection.json')
    path = root / 'test/paired.json'
    data = read(path)
    if (data['protocol'], data['ids'], data['arms']) != (receipt, spec['test'], selection['arms']):
        raise ValueError('Wrong IFEval ×2 test scores')
    return receipt, data


def prior_ifeval(spec, layer, strength):
    root = sweep.OUT
    path = root / 'test/paired.json'
    if not path.is_file():
        return None
    receipt, data = original_sweep(spec)
    if strength == 1:
        other = root / 'test-x1'
        if not (other / 'paired.json').is_file():
            return None
        arms = sweep.layer_plan('divergence-all-x1')
        if read(other / 'protocol.json') != dict(selection=receipt, x2=digest(path), arms=arms):
            raise ValueError('Incompatible IFEval ×1 follow-up')
        data = read(other / 'paired.json')
        if (data['protocol'], data['ids'], data['arms']) != (digest(other / 'protocol.json'), spec['test'], arms):
            raise ValueError('Wrong IFEval ×1 test scores')
    for name, setting in data['arms'].items():
        if setting == ['all', layer, strength]:
            return data['results'][name]
    return None


def neutral_source(spec):
    """Reuse matching unedited answers only. Never score the 2048-token input archive."""
    task = spec['task']
    if task == 'ifeval' and (sweep.OUT / 'test/paired.json').is_file():
        receipt, _ = original_sweep(spec)

        def lookup(q, key):
            row = read(sweep.OUT / 'test/neutral' / f'{q}.json')
            if ((row['protocol'], row['q'], row['arm']) != (receipt, q, 'neutral')
                    or not isinstance(row['response'], str)):
                raise ValueError(f'Wrong IFEval neutral response for {q}')
            return row['response']
        return lookup, receipt

    old = spoken.output_root(sweep.BUDGET) / task
    path = old / 'protocol.json'
    if path.is_file():
        prior = read(path)
        if any(prior[k] != spec[k] for k in ('budget', 'task', 'start', 'model', 'plan', 'scores',
                                              'fit', 'test', 'orders')):
            raise ValueError(f'Incompatible 1k controls in {old}')
        receipt = digest(path)
        return lambda q, key: spoken.answer(old, 'neutral', key, receipt), receipt
    return lambda q, key: None, None


def directions(model, sampler, spec, inputs, receipt, style):
    """Checkpoint an all-layer sum per task and emotion for reuse at any setting."""
    task = spec['task']
    root = OUT / task / style
    path, checkpoint = root / 'vectors.pt', root / 'partial.pt'
    pairs = list(records(spec, inputs, 'fit'))
    ids = [key for _, _, _, key in pairs]
    identity = dict(protocol=receipt, style=style)
    if path.exists():
        saved = sweep.overnight.tensor(path)
        if any(saved[k] != v for k, v in dict(identity, ids=ids).items()):
            raise ValueError(f'Wrong vector bank in {root}')
        vectors = saved['vectors']
    else:
        total, count, start = None, 0, 0
        if checkpoint.exists():
            saved = sweep.overnight.tensor(checkpoint)
            start = len(saved['ids'])
            if any(saved[k] != v for k, v in dict(identity, ids=ids[:start]).items()):
                raise ValueError(f'Wrong fitting checkpoint in {root}')
            total, count = saved['total'], saved['count']
        for i, (q, order, base, key) in enumerate(pairs[start:], start + 1):
            clips = [checked_input(spoken.RUNS / task, row) for row in (base, inputs[q, order, style])]
            row, delta = sweep.collect(model, sampler, clips)
            # The original sweep names its second trace "angry" regardless of the clip.
            row['donor'] = row.pop('angry')
            if delta is not None:
                total = delta.double() if total is None else total + delta.double()
                count += 1
            write_json(root / 'fit' / f'{key}.json', dict(identity, q=q, order=order, **row))
            save_tensor(checkpoint, dict(identity, ids=ids[:i], count=count, total=total))
            print(f'{task} {style} fit {i}/{len(ids)} · {count} disagreements', flush=True)
        if not count:
            raise ValueError(f'No divergent pairs in {root}')
        vectors = (total / count).float()
    if (vectors.shape != (len(sweep.LAYERS), sweep.overnight.WIDTH)
            or not vectors.isfinite().all() or not vectors.norm(dim=-1).all()):
        raise ValueError(f'Invalid direction in {root}')
    if not path.exists():
        save_tensor(path, dict(identity, ids=ids, vectors=vectors, count=count))
    return vectors


def vector_file(task, style):
    if (task, style) == ('ifeval', 'angry'):
        return sweep.OUT / 'vectors.pt'
    return OUT / task / style / 'vectors.pt'


def sweep_vectors(spec, inputs, receipt, style):
    """Reuse only the frozen 1k fit. Angry IFEval was fitted in the layer sweep."""
    path = vector_file(spec['task'], style)
    if not path.is_file():
        raise ValueError(f'Missing 1k fit {path}')
    if (spec['task'], style) != ('ifeval', 'angry'):
        return directions(None, None, spec, inputs, receipt, style)
    original_sweep(spec)
    selection = read(sweep.OUT / 'selection.json')
    saved = sweep.overnight.tensor(path)
    vectors = saved['vectors']
    if (selection['vectors'] != digest(path) or saved['protocol'] != selection['protocol']
            or saved['ids'] != spec['fit'] or vectors.shape != (len(sweep.LAYERS), sweep.overnight.WIDTH)
            or not vectors.isfinite().all() or not vectors.norm(dim=-1).all()):
        raise ValueError(f'Wrong angry IFEval direction bank {path}')
    return vectors


def arm_protocol(task, style, layer, strength, receipt):
    root = folder(layer, strength) / task / style
    path = root / 'protocol.json'
    freeze(path, dict(task_protocol=receipt, style=style, layer=layer, strength=strength,
                      vectors=digest(vector_file(task, style))))
    return root, digest(path)


def generate_arm(model, sampler, task, style, layer, strength, cohort, *, reuse=False):
    spec, inputs, receipt = cohort
    extra = reuse and (task, style) == ('ifeval', 'angry') and strength not in (1, 2)
    if (((task, style) not in JOBS and not extra) or model.settings != spec['model']
            or len(model.layers) != len(sweep.LAYERS)):
        raise ValueError('Unexpected arm or decoder')
    lookup, source = neutral_source(spec)
    vectors = (sweep_vectors(spec, inputs, receipt, style) if reuse else
               directions(model, sampler, spec, inputs, receipt, style))
    vector = vectors[layer].to(next(model.layers[layer].parameters()).device)
    root, token = arm_protocol(task, style, layer, strength, receipt)
    total = len(spec['test']) * len(spec['orders'])
    for i, (q, order, base, key) in enumerate(records(spec, inputs, 'test'), 1):
        clip = None
        for arm, dest, stamp in [('neutral', OUT / task, receipt), (style, root, token)]:
            if spoken.answer(dest, arm, key, stamp) is not None:
                continue
            if reuse and arm == 'neutral':
                raise ValueError(f'Missing 1k neutral baseline {task} {key}')
            text = lookup(q, key) if arm == 'neutral' else None
            if text is not None:
                result = dict(response=text, source_protocol=source)
            else:
                if clip is None:
                    clip = checked_input(spoken.RUNS / task, base)
                ctx = nullcontext() if arm == 'neutral' else sweep.intervention(
                    model, ('all', layer, strength), vector)
                with ctx:
                    result = model.generate(*clip)
            write_json(dest / 'answers' / arm / f'{key}.json',
                       dict(result, key=key, q=q, order=order, protocol=stamp, arm=arm))
        print(f'{task} {style} test {i}/{total} · {q} {order}', flush=True)


def compare(metric, rows):
    pairs = [(a[metric], b[metric]) for a, b in rows]
    if metric in ('soft', 'constraints'):
        stats = paired_mean([b - a for a, b in pairs])
    else:
        stats = paired(pairs)
    return dict(n=len(rows), neutral=mean(a for a, b in pairs), edited=mean(b for a, b in pairs), **stats)


def score(task, style, layer, strength, final=False, *, return_scores=False):
    spec, inputs, receipt = prepare(task)
    root, token = arm_protocol(task, style, layer, strength, receipt)
    source = spoken.RUNS / task
    bank = read(source / 'plan.json')['bank']
    results, scores = {}, {}
    for order in spec['orders']:
        rows = []
        for q in spec['test']:
            record = inputs[q, order, 'neutral']['record']
            key = row_id(record)
            baseline = spoken.answer(OUT / task, 'neutral', key, receipt)
            edited = spoken.answer(root, style, key, token)
            if baseline is None or edited is None:
                if final:
                    raise ValueError(f'Incomplete {task} {style} {q} {order}')
                continue
            rows.extend(dict(record, response=r) for r in (baseline, edited))
        if not rows:
            continue
        metrics = spoken.TASKS[task].score(source / 'release', bank, rows)
        if len(metrics) != len(rows):
            raise ValueError('Incomplete scores')
        matched = list(zip(metrics[::2], metrics[1::2], strict=True))
        scores[order] = {r['question_id']: dict(neutral=a, edited=b)
                         for r, (a, b) in zip(rows[::2], matched, strict=True)}
        for metric in spoken.METRICS[task]:
            results[f'{order} {metric}'.strip()] = compare(metric, matched)
    if final:
        write_json(root / 'paired.json', dict(protocol=token, scores=scores, results=results))
    return scores if return_scores else results


def completed(task, style, layer, strength):
    path = folder(layer, strength) / task / style / 'paired.json'
    if not path.is_file():
        return None
    spec = read(OUT / task / 'protocol.json')
    _, token = arm_protocol(task, style, layer, strength, digest(OUT / task / 'protocol.json'))
    saved = read(path)
    if (saved['protocol'] != token or list(saved['scores']) != spec['orders']
            or any(list(rows) != spec['test'] for rows in saved['scores'].values())):
        raise ValueError(f'Invalid scores in {path}')
    return saved['results']


def summary(layer, strength):
    print(f'Kimi spoken 1024 · divergence-all L{layer:02d} ×{strength:g} · unadjusted paired tests')
    if (OUT / 'ifeval/protocol.json').exists():
        old = prior_ifeval(read(OUT / 'ifeval/protocol.json'), layer, strength)
        if old:
            sweep.overnight.display('ifeval angry (previous sweep)', old)
        else:
            print('ifeval angry skipped · no matching scored sweep result')
    for task, style in JOBS:
        protocol = OUT / task / 'protocol.json'
        if not protocol.exists():
            print(f'{task} {style} pending')
            continue
        spec = read(protocol)
        n = len(spec['test']) * len(spec['orders'])
        fit_n = len(spec['fit']) * len(spec['orders'])
        root = folder(layer, strength) / task / style
        count = len(list((OUT / task / style / 'fit').glob('*.json')))
        done = len(list((root / 'answers' / style).glob('*.json')))
        print(f'{task} {style} · fit {count}/{fit_n} · edits {done}/{n} ({done/n:.1%})', flush=True)
        results = completed(task, style, layer, strength)
        if not results and done:
            results = score(task, style, layer, strength)
        for metric, r in (results or {}).items():
            ci = r.get('ci95_gain_pp', r.get('ci95_pp'))
            detail = f'95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] pp' if ci else 'CI unavailable'
            if 'wins' in r:
                detail += (f", McNemar p={r['mcnemar_exact_p']:.4g}, {r['wins']} rescued / "
                           f"{r['losses']} broken")
            elif r['p'] is not None:
                detail += f", paired t p={r['p']:.4g}"
            print(f"  {metric} N={r['n']}: neutral {r['neutral']:.1%} -> {r['edited']:.1%} "
                  f"({r['gain_pp']:+.2f} pp), {detail}")


def command(python, action, layer, strength):
    return [python, '-u', SCRIPT, action, '--layer', str(layer), '--strength', str(strength)]


def ordered_layers(layer, then_layer):
    return (layer,) if then_layer is None else (layer, then_layer)


def queue_command(python, action, layer, strength, then_layer):
    cmd = command(python, action, layer, strength)
    if then_layer is not None:
        cmd.extend(['--then-layer', str(then_layer)])
    return cmd


def all_scored(layers, strength):
    return all(completed(t, s, layer, strength) for layer in layers for t, s in JOBS)


def generate(layer, strength, then_layer=None):
    import torch
    with gpu(), torch.inference_mode():
        cohorts = {t: prepare(t) for t in TASKS}
        model = sweep.fit.Kimi(sweep.BUDGET)
        from kimia_infer.utils.sampler import KimiASampler
        for current in ordered_layers(layer, then_layer):
            print(f'Starting L{current:02d} ×{strength:g}', flush=True)
            for task, style in JOBS:
                if completed(task, style, current, strength):
                    continue
                generate_arm(model, KimiASampler, task, style, current, strength, cohorts[task])
                subprocess.run(command(SCORER, 'score', current, strength) + ['--task', task, '--style', style],
                               cwd=ROOT, check=True)
            if not all_scored((current,), strength):
                raise RuntimeError(f'L{current:02d} did not finish scoring')


def worker(layer, strength, then_layer=None):
    layers = ordered_layers(layer, then_layer)
    print('Waiting for the 1k sweeps and Kimi queue.', flush=True)
    with (lock(sweep.OUT / 'test-x1/worker.lock', wait=True), lock(sweep.OUT / 'worker.lock', wait=True),
          lock(HANDOFF / 'queue.lock', wait=True)):
        if not all_scored(layers, strength):
            env = dict(os.environ, HF_HOME=str(sweep.HUB.parent), HF_HUB_DISABLE_XET='1')
            env.pop('TRANSFORMERS_CACHE', None)
            subprocess.run(queue_command(KIMI_PYTHON, 'generate', layer, strength, then_layer),
                           cwd=ROOT, env=env, check=True)
        for current in layers:
            summary(current, strength)


def start(layer, strength, then_layer=None):
    if not SCORER.is_file() or not KIMI_PYTHON.is_file():
        raise RuntimeError('Run on the Kimi machine with both environments.')
    layers = ordered_layers(layer, then_layer)
    roots = [folder(current, strength) for current in layers]
    with ExitStack() as stack:
        leases = []
        for root in roots:
            root.mkdir(parents=True, exist_ok=True)
            lease = stack.enter_context((root / 'worker.lock').open('a'))
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f'{root.name} already queued or running. No new jobs started.')
                return
            leases.append(lease.fileno())
        if all_scored(layers, strength):
            print('Already scored.')
            return
        log = stack.enter_context((roots[0] / 'run.log').open('a'))
        child = subprocess.Popen(queue_command(SCORER, 'worker', layer, strength, then_layer),
                                 cwd=ROOT, start_new_session=True, pass_fds=tuple(leases),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        label = ' then '.join(root.name for root in roots)
        print(f'Queued {label}, PID {child.pid}. Log: {log.name}')


def check():
    """Validate only inputs needed for the 11 new arms, without loading a model."""
    cohorts = {task: prepare(task) for task in TASKS}
    total = 0
    for task, style in JOBS:
        spec, inputs, _ = cohorts[task]
        for q, order, base, _ in records(spec, inputs, 'fit'):
            checked_input(spoken.RUNS / task, base)
            checked_input(spoken.RUNS / task, inputs[q, order, style])
        n = len(spec['test']) * len(spec['orders'])
        total += n
        print(f"{task} {style} · {len(spec['fit'])*len(spec['orders'])} fit pairs · {n} edits")
    for task, (spec, inputs, receipt) in cohorts.items():
        lookup, _ = neutral_source(spec)
        available = 0
        for q, order, base, key in records(spec, inputs, 'test'):
            checked_input(spoken.RUNS / task, base)
            if spoken.answer(OUT / task, 'neutral', key, receipt) is not None or lookup(q, key) is not None:
                available += 1
        print(f"{task} · {available}/{len(spec['test'])*len(spec['orders'])} 1k neutral answers available")
    print(f'{len(JOBS)} arms, {total} edits planned. Angry IFEval excluded. Nothing queued.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = dict(start=start, summary=summary, worker=worker, generate=generate)
    parser.add_argument('action', choices=['check', *actions, 'score'])
    parser.add_argument('--layer', type=int, choices=sweep.LAYERS)
    parser.add_argument('--then-layer', type=int, choices=sweep.LAYERS, metavar='N',
                        help='Run a second layer separately after all first-layer scores are saved')
    parser.add_argument('--strength', type=float, help='Signed multiplier, positive toward the emotion')
    parser.add_argument('--task', choices=TASKS, help=argparse.SUPPRESS)
    parser.add_argument('--style', choices=spoken.EMOTIONS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.then_layer is not None:
        if args.action in ('check', 'score') or args.then_layer == args.layer:
            parser.error('--then-layer requires two different layers with start or summary')
    if args.action == 'check':
        return check()
    if args.layer is None or not args.strength or not math.isfinite(args.strength):
        parser.error('Specify --layer 0..27 and a finite, nonzero --strength')
    if args.action == 'score':
        if (args.task, args.style) not in JOBS:
            parser.error('Unknown task and style combination')
        return score(args.task, args.style, args.layer, args.strength, final=True)
    if args.then_layer is None:
        actions[args.action](args.layer, args.strength)
    elif args.action == 'summary':
        for layer in ordered_layers(args.layer, args.then_layer):
            summary(layer, args.strength)
    else:
        actions[args.action](args.layer, args.strength, args.then_layer)


if __name__ == '__main__':
    main()
