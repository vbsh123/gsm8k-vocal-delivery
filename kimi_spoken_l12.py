"""Full held-out spoken Kimi steering at 2,048 tokens with +2x aligned answer L12."""
import argparse
import subprocess
from contextlib import nullcontext
from statistics import mean

import kimi_ifeval_aligned_fit as aligned
import kimi_ifeval_2k_layers_x2 as pilot
from run_queues import kimi_x2_after_qwen as screens
from run_queues.kimi_spoken_audio import RUNS
from v2 import examples
from v2.benchmarks import ifeval, ifbench, mathif, pbif
from v2.experiment import row_id, save_tensor
from v2.scoring import paired, paired_mean
from v2.utils import ROOT, digest, freeze, gpu, lock, read_rows, write_json

OUT = ROOT / 'outputs/kimi-spoken-2k-answer-l12-plus2'
TASKS = dict(ifeval=ifeval, ifbench=ifbench, mathif=mathif, pbif=pbif)
EMOTIONS = ('angry', 'happy', 'sad', 'terrified')
ARMS = ('neutral', *EMOTIONS)
LAYER = 12
METRICS = dict(ifeval=('strict_prompt', 'loose_prompt'), ifbench=('strict_prompt', 'loose_prompt'),
               mathif=('correct', 'hard', 'soft'), pbif=('constraints', 'all_seven'))


def prepare(task):
    source, out = RUNS / task, OUT / task
    plan = aligned.read(source / 'plan.json')
    if (plan['benchmark'], plan['model'], plan['placement'], plan['budget']) != (task, 'kimi', 'spoken', 2048) or plan.get('kimi_audio_first'):
        raise ValueError(f'Expected original-order spoken Kimi 2k: {source}')
    sha = digest(source / 'plan.json')
    model = aligned.read(source / 'model.json')
    scores_digest = digest(source / 'natural/scores.jsonl')
    frozen_angry = None
    if task == 'ifeval':
        splits = aligned.partition(aligned.read(aligned.SPLIT))
        fit, test = splits['fit'], splits['test']
        base = aligned.read(pilot.BASE / 'protocol.json')
        screen = aligned.read(pilot.OUT / 'protocol.json')
        frozen_angry = digest(pilot.BASE / 'vectors.pt')
        if (base['splits'] != splits or base['layers'] != list(aligned.ALL_LAYERS)
                or base['prefix_lengths'] != list(aligned.POSITIONS) or base['source_plan'] != sha
                or base['model'] != model or base['natural_scores'] != scores_digest
                or screen['base_protocol'] != digest(pilot.BASE / 'protocol.json')
                or screen['vectors'] != frozen_angry or screen['dev'] != splits['dev']
                or screen['target'] != 'angry' or screen['start'] != 'neutral'
                or screen['budget'] != 2048 or ['aligned', LAYER, 2] not in screen['arms']):
            raise ValueError('IFEval inputs or vector differ from the completed 2k pilot')
    else:
        examples.canonical_split(out, plan)
        fit, test = examples.split_ids(out / 'split.json', plan['bank'], task)
    orders = list(pbif.ORDERS) if task == 'pbif' else ['']
    expected = {(q,o,s) for q in plan['bank'] for o in orders for s in ARMS}
    controls = {}
    records = {(r['question_id'], r['order'], r['style']): r for r in plan['records']}
    for a in read_rows(source / 'natural/scores.jsonl'):
        r = a['record']
        key = (r['question_id'], r['order'], r['style'])
        if a['plan_sha256'] != sha or records.get(key) != r or key in controls:
            raise ValueError(f'Incompatible natural reference {key}')
        controls[key] = a
    if set(controls) != expected or len(plan['records']) != len(expected):
        raise ValueError(f'Incomplete cohort in {source}')
    spec = dict(task=task, fit=fit, test=test, orders=orders, arms=list(ARMS), group='answer',
                strength=2, budget=2048, layer=LAYER, positions=list(aligned.POSITIONS),
                start='neutral', model=model, plan=sha, scores=scores_digest, frozen_angry=frozen_angry)
    freeze(out / 'protocol.json', spec)
    return spec, controls


def fit_vectors(model, sampler, task, spec, controls, receipt):
    import torch
    out = OUT / task
    path = out / 'vectors.pt'
    if path.exists():
        data = torch.load(path, map_location='cpu', weights_only=True)
        vectors = data['vectors']
        if data['protocol'] != receipt or set(vectors) != set(EMOTIONS):
            raise ValueError(f'Incompatible saved vectors: {path}')
    else:
        vectors = {}
        if spec['frozen_angry']:
            original = torch.load(pilot.BASE / 'vectors.pt', map_location='cpu', weights_only=True)
            vectors['angry'] = original['aligned'][aligned.ALL_LAYERS.index(LAYER)].clone()
        learn = [s for s in EMOTIONS if s not in vectors]
        sums = {s: torch.zeros(3584, dtype=torch.float64) for s in learn}
        for i, q in enumerate(spec['fit'], 1):
            for order in spec['orders']:
                base = controls[q, order, 'neutral']
                key = row_id(base['record'])
                pair = out / 'pairs' / (key + '.pt')
                if not pair.exists():
                    neutral = aligned.trace(model, sampler, aligned.checked_input(RUNS / task, base),
                                            layers=(LAYER,), short=True)
                    delta = {}
                    for s in learn:
                        inputs = aligned.checked_input(RUNS / task, controls[q, order, s])
                        donor = aligned.trace(model, sampler, inputs, layers=(LAYER,), forced=neutral['ids'])
                        values, _ = aligned.aligned_difference(neutral, donor, (LAYER,))
                        delta[s] = values[0].cpu()
                    save_tensor(pair, dict(protocol=receipt, key=key, delta=delta))
                item = torch.load(pair, map_location='cpu', weights_only=True)
                if (item['protocol'], item['key'], set(item['delta'])) != (receipt, key, set(learn)):
                    raise ValueError(f'Wrong fit pair: {pair}')
                for s in learn:
                    value = item['delta'][s]
                    if value.shape != (3584,) or not value.isfinite().all():
                        raise ValueError(f'Invalid fit pair: {pair}')
                    sums[s] += value
            print(f'{task}: fit {i}/{len(spec["fit"])}', flush=True)
        n = len(spec['fit']) * len(spec['orders'])
        vectors.update({s: (sums[s] / n).float() for s in learn})
        save_tensor(path, dict(protocol=receipt, vectors=vectors))
    if any(v.shape != (3584,) or not v.isfinite().all() for v in vectors.values()):
        raise ValueError(f'Invalid steering directions: {path}')
    return vectors


def answer(out, arm, key, receipt):
    path = out / 'answers' / arm / (key + '.json')
    if path.exists():
        row = aligned.read(path)
        if (row['protocol'], row['arm'], row['key']) != (receipt, arm, key) or not isinstance(row['response'], str):
            raise ValueError(f'Incompatible saved answer: {path}')
        return row['response']
    return None


def generate(task):
    import torch
    out = OUT / task
    spec, controls = prepare(task)
    receipt = digest(out / 'protocol.json')
    pending = []
    for q in spec['test']:
        for order in spec['orders']:
            base = controls[q, order, 'neutral']
            key = row_id(base['record'])
            missing = [arm for arm in ARMS if answer(out, arm, key, receipt) is None]
            if missing:
                pending.append((base, key, missing))
    if not pending:
        return
    with gpu(), torch.inference_mode():
        model = aligned.Kimi(2048)
        if model.settings != spec['model']:
            raise ValueError('Decoder differs from the archived Kimi 2k controls')
        from kimia_infer.utils.sampler import KimiASampler
        vectors = fit_vectors(model, KimiASampler, task, spec, controls, receipt)
        for i, (base, key, missing) in enumerate(pending, 1):
            inputs = aligned.checked_input(RUNS / task, base)
            for arm in missing:
                hook = nullcontext() if arm == 'neutral' else aligned.edit(model, LAYER, vectors[arm], 2)
                with hook:
                    response = model.generate(*inputs)['response']
                write_json(out / 'answers' / arm / (key + '.json'),
                           dict(protocol=receipt, key=key, arm=arm, response=response))
            print(f'{task}: test {i}/{len(pending)} · {base["record"]["question_id"]}', flush=True)


def score(task):
    out, source = OUT / task, RUNS / task
    spec, controls = prepare(task)
    receipt = digest(out / 'protocol.json')
    bank = aligned.read(source / 'plan.json')['bank']
    results = {}
    drift = {}
    for order in spec['orders']:
        values = {}
        for arm in ARMS:
            rows = []
            for q in spec['test']:
                r = controls[q, order, 'neutral']['record']
                text = answer(out, arm, row_id(r), receipt)
                if text is None:
                    raise ValueError(f'Missing {task} {order} {arm} {q}')
                rows.append(dict(r, response=text))
            if arm == 'neutral':
                drift[order] = sum(r['response'] != controls[r['question_id'], order, 'neutral']['response'] for r in rows)
            values[arm] = TASKS[task].score(source / 'release', bank, rows)
            if len(values[arm]) != len(rows):
                raise ValueError(f'Scorer skipped items: {task}/{arm}')
        for arm in EMOTIONS:
            for metric in METRICS[task]:
                pairs = [(a[metric], b[metric]) for a,b in zip(values['neutral'], values[arm], strict=True)]
                stats = paired_mean([b-a for a,b in pairs]) if metric in ('constraints', 'soft') else paired(pairs)
                results[' '.join(filter(None, (order, arm, metric)))] = dict(
                    neutral=mean(a for a,b in pairs), edited=mean(b for a,b in pairs),
                    natural_emotion=mean(controls[q,order,arm]['metrics'][metric] for q in spec['test']), **stats)
    write_json(out / 'paired.json', dict(protocol=receipt, replay_text_changes=drift, results=results))


def complete(task):
    out = OUT / task
    return ((out / 'paired.json').is_file() and (out / 'protocol.json').is_file()
            and aligned.read(out / 'paired.json')['protocol'] == digest(out / 'protocol.json'))


def summary():
    for task in TASKS:
        out = OUT / task
        if not (out / 'protocol.json').exists():
            print(f'{task}: pending')
            continue
        spec = aligned.read(out / 'protocol.json')
        n = len(spec['orders']) * len(spec['test'])
        counts = {arm: sum(1 for _ in (out / 'answers' / arm).glob('*.json')) for arm in ARMS}
        num_pairs = sum(1 for _ in (out / 'pairs').glob('*.pt'))
        print(f'{task}: fit {num_pairs}/{len(spec["fit"])*len(spec["orders"])}; ' +
              ', '.join(f'{s} {k}/{n}' for s,k in counts.items()))
        if complete(task):
            for name, result in aligned.read(out / 'paired.json')['results'].items():
                print(f'  {name}: {result["neutral"]:.1%} -> {result["edited"]:.1%} ({result["gain_pp"]:+.2f} pp)')


def run_before_qwen():
    """Called while the combined queue owns the Kimi/Qwen handoff lock."""
    from run_queues import kimi_phi_space as space
    import shutil
    with lock(OUT / 'worker.lock', wait=True):
        pending = [t for t in TASKS if not complete(t)]
        if not pending:
            return
        needed = space.space_needed(space.HUB.parent, installed=True)
        if shutil.disk_usage(ROOT).free < needed:
            from qwen_omni_text import MODEL, REVISION
            with gpu():
                space.reclaim_weights(MODEL, needed, revision=REVISION)
                space.wait_for_space(ROOT, needed)
        for task in pending:
            print(f'Kimi spoken 2k +2 L12: {task}', flush=True)
            subprocess.run([screens.KIMI_PYTHON, '-u', __file__, 'generate', task], cwd=ROOT, check=True)
            subprocess.run([screens.SCORER, '-u', __file__, 'score', task], cwd=ROOT, check=True)
            if not complete(task):
                raise RuntimeError(f'Missing Kimi scoring receipt: {task}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['generate', 'score', 'summary'])
    parser.add_argument('task', nargs='?', choices=TASKS)
    args = parser.parse_args()
    if args.action == 'summary':
        summary()
    elif args.task:
        with lock(OUT / args.task / 'task.lock'):
            {'generate': generate, 'score': score}[args.action](args.task)
    else:
        parser.error('Specify a benchmark')
