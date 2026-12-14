"""Full held-out spoken Kimi steering at 1,024 or 2,048 tokens with +2x aligned answer L12."""
import argparse
import subprocess
from contextlib import nullcontext
from statistics import mean

import kimi_ifeval_aligned_fit as aligned
import kimi_ifeval_2k_layers_x2 as pilot
import kimi_ifeval_1k_layers_x2 as short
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


def output_root(budget):
    if budget == 2048:
        return OUT
    if budget == 1024:
        return OUT.with_name('kimi-spoken-1k-answer-l12-plus2')
    raise ValueError(f'Unsupported Kimi budget: {budget}')


def spoken_cohort(task, out, budget):
    """Load the original spoken controls and benchmark splits for answer steering."""
    source = RUNS / task
    plan = aligned.read(source / 'plan.json')
    if (plan['benchmark'], plan['model'], plan['placement'], plan['budget']) != (task, 'kimi', 'spoken', 2048) or plan.get('kimi_audio_first'):
        raise ValueError(f'Expected original-order spoken Kimi 2k: {source}')
    sha = digest(source / 'plan.json')
    model = aligned.read(source / 'model.json')
    if model['decoding']['max_new_tokens'] != 2048:
        raise ValueError(f'Unexpected source decoding settings: {source}')
    model['decoding']['max_new_tokens'] = budget
    scores_digest = digest(source / 'natural/scores.jsonl')
    if task == 'ifeval':
        splits = aligned.partition(aligned.read(aligned.SPLIT))
        fit, test = splits['fit'], splits['test']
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
    return fit, test, orders, model, sha, scores_digest, controls


def prepare(task, budget=2048):
    out = output_root(budget) / task
    fit, test, orders, model, sha, scores_digest, controls = spoken_cohort(task, out, budget)
    frozen_angry = None
    if task == 'ifeval':
        splits = aligned.partition(aligned.read(aligned.SPLIT))
        if budget == 1024:
            screen = aligned.read(short.OUT / 'protocol.json')
            if (screen['fit'] != fit or screen['dev'] != splits['dev'] or screen['source_plan'] != sha
                    or screen['model'] != model or screen['positions'] != list(aligned.POSITIONS)
                    or screen['budget'] != budget or screen['layers'] != list(aligned.ALL_LAYERS)
                    or screen['strength'] != 2 or screen['target'] != 'angry'
                    or screen['archive'] != digest(short.ARCHIVE) or screen['audio_manifest'] != digest(short.AUDIO_SOURCE)):
                raise ValueError('IFEval inputs differ from the 1k aligned layer pilot')
            frozen_angry = digest(short.OUT / 'vectors.pt')
        else:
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
    spec = dict(task=task, fit=fit, test=test, orders=orders, arms=list(ARMS), group='answer',
                strength=2, budget=budget, layer=LAYER, positions=list(aligned.POSITIONS),
                start='neutral', model=model, plan=sha, scores=scores_digest, frozen_angry=frozen_angry)
    freeze(out / 'protocol.json', spec)
    return spec, controls


def fit_vectors(model, sampler, task, spec, controls, receipt):
    import torch
    out = output_root(spec['budget']) / task
    path = out / 'vectors.pt'
    if path.exists():
        data = torch.load(path, map_location='cpu', weights_only=True)
        vectors = data['vectors']
        if data['protocol'] != receipt or set(vectors) != set(EMOTIONS):
            raise ValueError(f'Incompatible saved vectors: {path}')
    else:
        vectors = {}
        if spec['frozen_angry']:
            short_fit = spec['budget'] == 1024
            path_to_fit = (short.OUT if short_fit else pilot.BASE) / 'vectors.pt'
            if digest(path_to_fit) != spec['frozen_angry']:
                raise ValueError('Frozen IFEval vector file changed')
            original = torch.load(path_to_fit, map_location='cpu', weights_only=True)
            all_layers = original if short_fit else original['aligned']
            if all_layers.shape != (len(aligned.ALL_LAYERS), 3584):
                raise ValueError('Invalid layer bank in frozen IFEval vector file')
            vectors['angry'] = all_layers[aligned.ALL_LAYERS.index(LAYER)].clone()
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


def generate(task, budget=2048):
    import torch
    out = output_root(budget) / task
    spec, controls = prepare(task, budget)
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
        model = aligned.Kimi(budget)
        if model.settings != spec['model']:
            raise ValueError('Decoder differs from the frozen Kimi run settings')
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


def score(task, budget=2048, *, live=False):
    out, source = output_root(budget) / task, RUNS / task
    spec, controls = prepare(task, budget)
    receipt = digest(out / 'protocol.json')
    bank = aligned.read(source / 'plan.json')['bank']
    results = {}
    drift = {}
    for order in spec['orders']:
        batches = {arm: [] for arm in ARMS}
        for q in spec['test']:
            r = controls[q, order, 'neutral']['record']
            key = row_id(r)
            texts = {arm: answer(out, arm, key, receipt) for arm in ARMS}
            if None in texts.values():
                if live:
                    continue
                missing = [arm for arm, text in texts.items() if text is None]
                raise ValueError(f'Missing {task} {order} {missing} {q}')
            for arm, text in texts.items():
                batches[arm].append(dict(r, response=text))
        if live:
            matched = len(batches['neutral'])
            print(f'  Live {order or task}: {matched}/{len(spec["test"])} prompts matched across all five conditions', flush=True)
            if not matched:
                continue
        values = {}
        for arm, rows in batches.items():
            if budget == 2048 and arm == 'neutral':
                drift[order] = sum(r['response'] != controls[r['question_id'], order, 'neutral']['response'] for r in rows)
            values[arm] = TASKS[task].score(source / 'release', bank, rows)
            if len(values[arm]) != len(rows):
                raise ValueError(f'Scorer skipped items: {task}/{arm}')
        for arm in EMOTIONS:
            for metric in METRICS[task]:
                pairs = [(a[metric], b[metric]) for a,b in zip(values['neutral'], values[arm], strict=True)]
                if live:
                    stats = dict(gain_pp=100 * mean(b-a for a,b in pairs))
                    if metric not in ('constraints', 'soft'):
                        stats.update(wins=sum(b and not a for a,b in pairs),
                                     losses=sum(a and not b for a,b in pairs))
                else:
                    stats = paired_mean([b-a for a,b in pairs]) if metric in ('constraints', 'soft') else paired(pairs)
                if budget == 2048 and not live:
                    stats['natural_emotion'] = mean(controls[q,order,arm]['metrics'][metric] for q in spec['test'])
                results[' '.join(filter(None, (order, arm, metric)))] = dict(
                    neutral=mean(a for a,b in pairs), edited=mean(b for a,b in pairs), **stats)
    if live:
        return results  # Only final scoring may release the queue.
    report = dict(protocol=receipt, results=results)
    if budget == 2048:
        report['replay_text_changes'] = drift
    write_json(out / 'paired.json', report)


def complete(task, budget=2048):
    out = output_root(budget) / task
    return ((out / 'paired.json').is_file() and (out / 'protocol.json').is_file()
            and aligned.read(out / 'paired.json')['protocol'] == digest(out / 'protocol.json'))


def summary(budget=2048):
    for task in TASKS:
        out = output_root(budget) / task
        if not (out / 'protocol.json').exists():
            print(f'{task}: pending')
            continue
        spec = aligned.read(out / 'protocol.json')
        n = len(spec['orders']) * len(spec['test'])
        counts = {arm: sum(1 for _ in (out / 'answers' / arm).glob('*.json')) for arm in ARMS}
        num_pairs = sum(1 for _ in (out / 'pairs').glob('*.pt'))
        progress = f'answers {sum(counts.values()) / (len(ARMS)*n):.1%} · ' if budget == 1024 else ''
        print(f'{task}: fit {num_pairs}/{len(spec["fit"])*len(spec["orders"])}; ' + progress +
              ', '.join(f'{s} {k}/{n}' for s,k in counts.items()), flush=True)
        if complete(task, budget):
            results = aligned.read(out / 'paired.json')['results']
        elif budget == 1024 and all(counts.values()):
            results = score(task, budget, live=True)
        else:
            continue
        for name, result in results.items():
            changes = ''
            if budget == 1024 and 'wins' in result:
                changes = f", {result['wins']} rescued / {result['losses']} broken"
            print(f'  {name}: {result["neutral"]:.1%} -> {result["edited"]:.1%} ({result["gain_pp"]:+.2f} pp){changes}')


def run_tasks(budget=2048):
    """Called while the combined queue owns the Kimi/Qwen handoff lock."""
    from run_queues import kimi_phi_space as space
    import shutil
    with lock(output_root(budget) / 'worker.lock', wait=True):
        pending = [t for t in TASKS if not complete(t, budget)]
        if not pending:
            return
        needed = space.space_needed(space.HUB.parent, installed=True)
        if shutil.disk_usage(ROOT).free < needed:
            from qwen_omni_text import MODEL, REVISION
            with gpu():
                space.reclaim_weights(MODEL, needed, revision=REVISION)
                space.wait_for_space(ROOT, needed)
        for task in pending:
            print(f'Kimi spoken {budget} tokens +2 L12: {task}', flush=True)
            subprocess.run([screens.KIMI_PYTHON, '-u', __file__, 'generate', task, '--budget', str(budget)], cwd=ROOT, check=True)
            subprocess.run([screens.SCORER, '-u', __file__, 'score', task, '--budget', str(budget)], cwd=ROOT, check=True)
            if not complete(task, budget):
                raise RuntimeError(f'Missing Kimi scoring receipt: {task}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['generate', 'score', 'summary'])
    parser.add_argument('task', nargs='?', choices=TASKS)
    parser.add_argument('--budget', type=int, choices=(1024, 2048), default=2048)
    args = parser.parse_args()
    if args.action == 'summary':
        summary(args.budget)
    elif args.task:
        with lock(output_root(args.budget) / args.task / 'task.lock'):
            {'generate': generate, 'score': score}[args.action](args.task, args.budget)
    else:
        parser.error('Specify a benchmark')
