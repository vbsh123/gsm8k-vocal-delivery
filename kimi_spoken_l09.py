"""Spoken Kimi 2k, L9 +1. Fit at first disagreement and edit every answer prediction."""
import argparse
import fcntl
import os
from pathlib import Path
from statistics import mean
import subprocess

import kimi_ifeval_aligned_fit as fit
import kimi_ifeval_overnight as sweep
import kimi_spoken_l12 as spoken
from run_queues.kimi_phi_space import HUB
from run_queues.kimi_x2_after_qwen import KIMI_PYTHON, OUT as HANDOFF, SCORER
from v2.experiment import row_id, save_tensor
from v2.kimi import steer_layer
from v2.scoring import paired, paired_mean
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / 'outputs/kimi-spoken-2k-divergence-all-l09-x1'
TASKS = ('ifeval', 'mathif', 'ifbench', 'pbif')
STYLES = ('sad', 'angry')
LAYER, STRENGTH, BUDGET = 9, 1, 2048
REUSE = 'divergence-L09-x1'


def prior_scores(train, test):
    """Accept only the corresponding completed angry IFEval arm of the original sweep."""
    spec, _, receipt = sweep.prepare()
    path = sweep.OUT / 'scores' / f'{REUSE}.json'
    data = fit.read(path)
    if (spec['splits']['fit'] != train or spec['splits']['test'] != test
            or spec['arms'][REUSE] != ['divergence', LAYER, STRENGTH]
            or (spec['target'], spec['start'], spec['budget'], spec['schedule'], spec['group'])
            != ('angry', 'neutral', BUDGET, 'all', 'answer')
            or (data['protocol'], data['arm'], data['ids']) != (receipt, REUSE, test)
            or len(data['metrics']) != len(test)):
        raise ValueError('Incompatible angry IFEval sweep result')
    return digest(path), dict(zip(test, data['metrics'], strict=True))


def prepare(task):
    out = OUT / task
    train, test, orders, model, plan, scores, controls = spoken.spoken_cohort(task, out, BUDGET)
    prior, reused = prior_scores(train, test) if task == 'ifeval' else (None, {})
    spec = dict(task=task, plan=plan, scores=scores, model=model, fit=train, test=test,
                orders=orders, start='neutral', targets=list(STYLES), layer=LAYER, strength=STRENGTH,
                budget=BUDGET, group='answer', schedule='all', fit_at='first_disagreement',
                reuse_angry=prior, learn=['sad'] if prior else list(STYLES))
    freeze(out / 'protocol.json', spec)
    return spec, controls, reused, digest(out / 'protocol.json')


def collect(model, sampler, neutral, donors):
    """Force the same prefix and compare native next-token choices, including EOS."""
    differences = {}
    for cap in (17, 64, 256, BUDGET):
        trace_args = dict(layers=(LAYER,), positions=range(cap))
        base = fit.trace(model, sampler, neutral, short=True, **trace_args)
        for style, inputs in donors.items():
            if style in differences:
                continue
            donor = fit.trace(model, sampler, inputs, forced=base['ids'], **trace_args)
            idx = next((i for i, (n, d) in enumerate(zip(base['ids'], donor['ids'], strict=True))
                        if n != d), None)
            if idx is not None:
                delta = donor['snapshots'][LAYER, idx] - base['snapshots'][LAYER, idx]
                differences[style] = (idx + 1, delta.cpu())
            elif len(base['ids']) < cap or cap == BUDGET:
                differences[style] = None
        if len(differences) == len(donors):
            break
    return differences


def records(spec, controls, split):
    for q in spec[split]:
        for order in spec['orders']:
            base = controls[q, order, 'neutral']
            yield q, order, base, row_id(base['record'])


def fit_vectors(model, sampler, spec, controls, receipt):
    import torch
    task = spec['task']
    source, out = spoken.RUNS / task, OUT / task
    values = {style: [] for style in spec['learn']}
    total = len(spec['fit']) * len(spec['orders'])
    for i, (q, order, base, key) in enumerate(records(spec, controls, 'fit'), 1):
        path = out / 'pairs' / f'{key}.pt'
        if not path.exists():
            donors = {s: fit.checked_input(source, controls[q, order, s]) for s in values}
            pairs = collect(model, sampler, fit.checked_input(source, base), donors)
            save_tensor(path, dict(protocol=receipt, key=key, pairs=pairs))
            print(f'{task} fit {i}/{total} {q} {order}', flush=True)
        saved = sweep.tensor(path)
        if (saved['protocol'], saved['key'], set(saved['pairs'])) != (receipt, key, set(values)):
            raise ValueError(f'Incompatible pair {path}')
        for style, pair in saved['pairs'].items():
            if pair is None:
                continue
            pos, delta = pair
            if not 1 <= pos <= BUDGET or delta.shape != (sweep.WIDTH,) or not delta.isfinite().all():
                raise ValueError(f'Invalid {style} difference in {path}')
            values[style].append(delta)
    if not all(values.values()):
        raise ValueError(f'No divergent pairs for at least one {task} direction')
    vectors = {s: torch.stack(rows).double().mean(0).float() for s, rows in values.items()}
    if any(not v.isfinite().all() or not v.any() for v in vectors.values()):
        raise ValueError('Invalid divergence vector')
    counts = {s: len(rows) for s, rows in values.items()}
    path = out / 'vectors.pt'
    if path.exists():
        saved = sweep.tensor(path)
        if (saved['protocol'] != receipt or saved['counts'] != counts
                or any(not torch.equal(v, saved['vectors'][s]) for s, v in vectors.items())):
            raise ValueError('Frozen divergence vectors changed')
    else:
        save_tensor(path, dict(protocol=receipt, vectors=vectors, counts=counts))
    freeze(out / 'counts.json', counts)
    return vectors


def generate_task(model, sampler, task):
    out = OUT / task
    spec, controls, _, receipt = prepare(task)
    if model.settings != spec['model']:
        raise ValueError('Kimi decoder differs from archived controls')
    vectors = fit_vectors(model, sampler, spec, controls, receipt)
    layer = model.layers[LAYER]
    device = next(layer.parameters()).device
    vectors = {s: v.to(device) for s, v in vectors.items()}
    total = len(spec['test']) * len(spec['orders'])
    for i, (q, order, base, key) in enumerate(records(spec, controls, 'test'), 1):
        pending = [s for s in vectors if spoken.answer(out, s, key, receipt) is None]
        if not pending:
            continue
        inputs = fit.checked_input(spoken.RUNS / task, base)
        for style in pending:
            with steer_layer(layer, vectors[style], STRENGTH, group='answer', schedule='all'):
                result = model.generate(*inputs)
            write_json(out / 'answers' / style / f'{key}.json',
                       dict(protocol=receipt, key=key, arm=style, response=result['response'],
                            response_tokens=result['response_tokens']))
            print(f'{task} {i}/{total} {q} {order} {style}', flush=True)


def compare(metric, rows):
    base, natural, edited = ([row[i][metric] for row in rows] for i in range(3))
    pairs = list(zip(base, edited, strict=True))
    if metric in ('constraints', 'soft'):
        stats = paired_mean([y - x for x, y in pairs])
    else:
        stats = paired(pairs)
        stats.update(donor_only=sum(d and not x for x, d in zip(base, natural)),
                     recovered=sum(d and not x and y for x, d, y in zip(base, natural, edited)))
    return dict(n=len(rows), neutral=mean(base), natural=mean(natural), edited=mean(edited), **stats)


def score(task, final=False):
    out, source = OUT / task, spoken.RUNS / task
    spec, controls, reused, receipt = prepare(task)
    bank = fit.read(source / 'plan.json')['bank']
    results, scores = {}, {}
    for order in spec['orders']:
        for style in STYLES:
            if style == 'angry' and reused:
                values = reused
            else:
                rows = []
                for q in spec['test']:
                    record = controls[q, order, 'neutral']['record']
                    text = spoken.answer(out, style, row_id(record), receipt)
                    if text is not None:
                        rows.append(dict(record, response=text))
                if final and len(rows) != len(spec['test']):
                    raise ValueError(f'Incomplete {task} {order} {style} answers')
                if not rows:
                    continue
                metrics = spoken.TASKS[task].score(source / 'release', bank, rows)
                values = dict(zip([r['question_id'] for r in rows], metrics, strict=True))
            name = ' '.join(filter(None, (order, style)))
            scores[name] = values
            matched = [(controls[q, order, 'neutral']['metrics'], controls[q, order, style]['metrics'], v)
                       for q, v in values.items()]
            for metric in spoken.METRICS[task]:
                results[f'{name} {metric}'] = compare(metric, matched)
    if final:
        write_json(out / 'paired.json', dict(protocol=receipt, results=results, scores=scores))
    return results


def completed(task):
    out = OUT / task
    path = out / 'paired.json'
    if path.exists():
        report = fit.read(path)
        if report['protocol'] != digest(out / 'protocol.json'):
            raise ValueError(f'Incompatible {task} results')
        return report['results']
    return None


def summary():
    print('Kimi spoken 2048 · divergence-all L09 ×1 · unadjusted comparisons with archived neutral')
    for task in TASKS:
        out = OUT / task
        if not (out / 'protocol.json').exists():
            print(f'{task} pending')
            continue
        spec = fit.read(out / 'protocol.json')
        n = len(spec['test']) * len(spec['orders'])
        count = len(list((out / 'pairs').glob('*.pt')))
        counts = fit.read(out / 'counts.json') if (out / 'counts.json').exists() else {}
        saved = [f"{s} {len(list((out / 'answers' / s).glob('*.json')))}/{n}" for s in spec['learn']]
        if spec['reuse_angry']:
            saved.append(f'angry {n}/{n} reused')
        print(f"{task} fit {count}/{len(spec['fit'])*len(spec['orders'])}, divergent {counts}, "
              + ', '.join(saved), flush=True)
        for name, r in (completed(task) or score(task)).items():
            ci = r.get('ci95_gain_pp', r.get('ci95_pp'))
            detail = f'95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] pp' if ci else 'CI unavailable'
            if 'wins' in r:
                detail += (f", McNemar p={r['mcnemar_exact_p']:.4g}, {r['wins']} rescued / "
                           f"{r['losses']} broken, donor-only {r['recovered']}/{r['donor_only']}")
            elif r['p'] is not None:
                detail += f", paired t p={r['p']:.4g}"
            print(f"  {name} N={r['n']}: neutral {r['neutral']:.1%} -> {r['edited']:.1%} "
                  f"({r['gain_pp']:+.2f} pp), natural {r['natural']:.1%}, {detail}")


def generate():
    import torch
    with gpu(), torch.inference_mode():
        model = fit.Kimi(BUDGET)
        from kimia_infer.utils.sampler import KimiASampler
        for task in TASKS:
            if completed(task):
                continue
            generate_task(model, KimiASampler, task)
            subprocess.run([SCORER, '-u', __file__, 'score', task], cwd=ROOT, check=True)


def worker():
    print('Waiting for the overnight IFEval layer sweep and Kimi queue.', flush=True)
    with lock(sweep.OUT / 'worker.lock', wait=True), lock(HANDOFF / 'queue.lock', wait=True):
        if not all(completed(task) for task in TASKS):
            env = dict(os.environ, HF_HOME=str(HUB.parent), HF_HUB_CACHE=str(HUB),
                       HUGGINGFACE_HUB_CACHE=str(HUB), HF_HUB_DISABLE_XET='1',
                       HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0')
            env.pop('TRANSFORMERS_CACHE', None)
            subprocess.run([KIMI_PYTHON, '-u', __file__, 'generate'], cwd=ROOT, env=env, check=True)
        summary()


def start():
    if ROOT.parent != Path('/workspace') or not KIMI_PYTHON.is_file() or not SCORER.is_file():
        raise RuntimeError('Start from the Phi checkout with Kimi and DIFFA environments installed.')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'worker.lock').open('a') as lease, (OUT / 'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Already queued. Log: {log.name}')
            return
        if all(completed(t) for t in TASKS):
            print('Already completed.')
            return
        child = subprocess.Popen([SCORER, '-u', __file__, 'worker'], cwd=ROOT,
                                 start_new_session=True, pass_fds=(lease.fileno(),),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued Kimi L09 ×1 after the layer sweep, PID {child.pid}. Log: {log.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = dict(start=start, worker=worker, generate=generate, summary=summary)
    parser.add_argument('action', choices=[*actions, 'score'])
    parser.add_argument('task', nargs='?', choices=TASKS)
    args = parser.parse_args()
    if args.action == 'score':
        if not args.task:
            parser.error('score requires a task')
        score(args.task, final=True)
    else:
        actions[args.action]()
