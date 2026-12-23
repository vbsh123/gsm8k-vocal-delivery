"""DIFFA written tasks, L31 ×1. Pause the original queue and leave it paused."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

import diffa_ifeval_divergence as pilot
from diffa_ifeval_divergence import combined, queue, read
from v2.diffa import Diffa
from v2.experiment import row_id, save_tensor
from v2.recordings import clip_path
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, read_rows, write_json

OUT = queue.OUT / 'divergence-all'
SIZES = {'ifeval': (270, 271), 'mathif': (210, 210), 'pbif': (99, 99), 'livebench': (100, 100)}
JOBS = [(task, emotion) for emotion in queue.EMOTIONS for task in SIZES]
PILOT = ('ifeval', 'angry')


def folder(task, emotion, strength=1):
    if strength != 1:
        return OUT / 'strengths' / task / emotion / f'x{strength:g}'
    return pilot.OUT if (task, emotion) == PILOT else OUT / task / emotion


@dataclass
class Cohort:
    task: str
    run: Path
    plan: dict
    settings: dict
    ref: dict
    paths: dict
    records: dict
    orders: tuple
    control: str

    def rows(self, split):
        return [self.records[q, order, 'neutral'] for q in self.ref['split'][split] for order in self.orders]

    def protocol(self, emotion):
        if (self.task, emotion) == PILOT:
            return pilot.prepare()[-1]
        path = folder(self.task, emotion) / 'protocol.json'
        freeze(path, dict(plan=digest(self.run / 'plan.json'), settings=self.settings, split=self.ref['split'],
               control=self.control, fit='first-eligible-proposal-difference-v1', history='neutral',
               pooling='mean sites, then divergent orders per request, then divergent requests',
               sign=emotion + '-neutral', layer=pilot.LAYER, strength=1, group='answer', schedule='all',
               input_style='neutral'))
        return digest(path)


def cohort(task):
    if task == 'livebench':
        run = combined.natural.RUN
        ref = combined.reference()
        control = digest(run / 'natural/scores.jsonl')
    else:
        run = queue.OUT / task
        ref = queue.reference()[task]
        control = digest(queue.DATA / 'reference.json.gz')
        if read(run / 'split.json') != ref['split']:
            raise ValueError(f'{task} archive split mismatch')
    plan, settings = read(run / 'plan.json'), read(run / 'model.json')
    fit, test = ref['split']['collection_ids'], ref['split']['test_ids']
    if ((plan['benchmark'], plan['placement'], plan['model'], plan['budget']) != (task, 'flipped', 'diffa', 1024)
            or settings['checkpoint'] != ref['checkpoint'] or settings['budget'] != 1024
            or (len(fit), len(test)) != SIZES[task] or len(set(fit + test)) != len(fit + test)
            or set(fit + test) != plan['bank'].keys()):
        raise ValueError(f'Invalid DIFFA 1k cohort for {task}')
    benchmark = import_module('v2.benchmarks.' + task)
    paths, records = {}, {}
    orders = benchmark.ORDERS if task == 'pbif' else ('',)
    for r in plan['records']:
        q, order, style = key = r['question_id'], r['order'], r['style']
        if (style not in ('neutral', *queue.EMOTIONS) or order not in orders or key in records
                or r['prompt'] != benchmark.prompts(plan['bank'][q])[order]
                or (q in test and row_id(r) not in ref['scores'])):
            raise ValueError(f'Invalid {task} record {key}')
        if style not in paths:
            paths[style] = clip_path(run, r['clip'])
            if digest(paths[style]) != queue.overnight.natural.WAV_HASHES[style]:
                raise ValueError(f'Wrong audio for {task} {style}')
        if paths[style].stem != r['clip']:
            raise ValueError(f'Inconsistent carrier for {task} {style}')
        records[key] = r
    if len(records) != len(plan['bank']) * len(orders) * (1 + len(queue.EMOTIONS)):
        raise ValueError(f'Missing {task} records')
    return Cohort(task, run, plan, settings, ref, paths, records, orders, control)


def collect(model, decoder, data, emotion, receipt, *, root=None):
    if root is None:
        root = folder(data.task, emotion)
    pairs = data.rows('collection_ids')
    events, grouped = {}, {}
    for i, r in enumerate(pairs, 1):
        q, key = r['question_id'], row_id(r)
        path = root / 'pairs' / (key + '.pt')
        if not path.exists():
            event = pilot.measure(model, decoder, data.paths, r['prompt'], emotion)
            save_tensor(path, dict(question=q, order=r['order'], protocol=receipt, **event))
        event = torch.load(path, map_location='cpu', weights_only=True)
        delta = event.pop('delta')
        if ((event['question'], event['order'], event['protocol']) != (q, r['order'], receipt)
                or (delta is None) != (event['step'] is None)):
            raise ValueError(f'Incompatible saved pair {path}')
        events[key] = event
        if delta is not None:
            if delta.shape != (4096,) or not delta.isfinite().all():
                raise ValueError(f'Invalid contrast {path}')
            grouped.setdefault(q, []).append(delta.double())
        if i % 10 == 0 or i == len(pairs):
            print(f'{data.task} {emotion} fit {i}/{len(pairs)}')
    # PBIF has two orders. Give each base request equal weight regardless of divergent order count.
    deltas = [torch.stack(values).mean(0) for values in grouped.values()]
    return pilot.save_fit(root, receipt, events, deltas)


def arm_receipt(data, emotion, strength):
    receipt = data.protocol(emotion)
    if strength == 1:
        return receipt
    path = folder(data.task, emotion, strength) / 'protocol.json'
    freeze(path, dict(source_protocol=receipt, strength=strength, layer=pilot.LAYER,
                      vector=digest(folder(data.task, emotion) / 'direction.pt')))
    return digest(path)


def generate(model, decoder, data, emotion, strength=1):
    root = folder(data.task, emotion, strength)
    receipt = arm_receipt(data, emotion, strength)
    source = folder(data.task, emotion) / 'direction.pt'
    if strength != 1:
        saved = torch.load(source, map_location='cpu', weights_only=True)
        direction = saved['direction']
        if (saved['protocol'] != data.protocol(emotion) or direction.shape != (4096,)
                or not direction.isfinite().all() or not direction.any()):
            raise ValueError(f'Invalid saved divergence direction {source}')
    elif (data.task, emotion) == PILOT:
        _, _, ref, paths, records, _ = pilot.prepare()
        direction = pilot.collect(model, decoder, paths, records, ref['split']['collection_ids'], receipt)
    else:
        direction = collect(model, decoder, data, emotion, receipt)
    vector = digest(source)
    test = data.rows('test_ids')
    with model.steer(pilot.LAYER, direction, strength):
        for i, r in enumerate(test, 1):
            path = root / 'answers' / (row_id(r) + '.json')
            if not path.exists():
                result = model.generate(data.paths['neutral'], r['prompt'])
                write_json(path, dict(record=r, protocol=receipt, vector=vector, **result))
            if i % 10 == 0 or i == len(test):
                print(f'{data.task} {emotion} edits {i}/{len(test)}')


def original(data, emotion):
    """Read only complete, matching archived whole-answer ×1 generations."""
    if data.task == 'livebench':
        return {}
    meta = data.ref['vectors'][emotion]
    path = ROOT / 'outputs' / meta['folder'] / 'deliveries.jsonl'
    if not path.exists():
        return {}
    rows = {}
    expected = {row_id(r): r for r in data.rows('test_ids')}
    for a in read_rows(path):
        # The original angry PBIF run only contains this one intervention.
        if (data.task, emotion) != ('pbif', 'angry') and a.get('vector_style') != emotion:
            continue
        key = row_id(dict(a, order=a.get('order', '')))
        if (key not in expected or key in rows or a['prompt'] != expected[key]['prompt']
                or a['audio_sha256'] != queue.overnight.natural.WAV_HASHES['neutral']
                or a.get('run_config_sha256') != meta['config']
                or a.get('vectors_sha256', a.get('vector_sha256')) != meta['artifact']):
            print(f'Skipping incompatible optional archive {path}')
            return {}
        rows[key] = a['response']
    return rows if rows.keys() == expected.keys() else {}


def score(data, emotion, final=False, strength=1):
    root = folder(data.task, emotion, strength)
    receipt = arm_receipt(data, emotion, strength)
    vector = digest(folder(data.task, emotion) / 'direction.pt')
    answers = []
    test = data.rows('test_ids')
    for r in test:
        path = root / 'answers' / (row_id(r) + '.json')
        if not path.exists():
            continue
        a = read(path)
        if (a['record'] != r or a['vector'] != vector or a['protocol'] != receipt
                or not isinstance(a['response'], str)):
            raise ValueError(f'Incompatible answer {path}')
        answers.append(a)
    if not answers or (final and len(answers) != len(test)):
        raise ValueError(f'Incomplete {data.task} {emotion} answer set')
    benchmark = import_module('v2.benchmarks.' + data.task)
    rows = [dict(a['record'], response=a['response']) for a in answers]
    old = original(data, emotion) if strength == 1 else {}
    if old:
        rows.extend(dict(a['record'], response=old[row_id(a['record'])]) for a in answers)
    metrics = benchmark.score(data.run / 'release', data.plan['bank'], rows)
    current, previous = metrics[:len(answers)], metrics[len(answers):]
    controls = data.ref['scores']
    natural = [controls[row_id(dict(a['record'], style=emotion))] for a in answers]
    result = dict(protocol=receipt, vector=vector, answers=len(answers),
                  results=queue.compare(current, controls, answers),
                  natural_vs_neutral=queue.compare(natural, controls, answers))
    if previous:
        matched = {row_id(a['record']): m for a, m in zip(answers, previous, strict=True)}
        result['original_x1_vs_neutral'] = queue.compare(previous, controls, answers)
        result['vs_original_x1'] = queue.compare(current, matched, answers)
    if final:
        atomic_bytes(root / 'scores.jsonl', ''.join(json.dumps(dict(a, metrics=m)) + '\n'
                     for a, m in zip(answers, current, strict=True)).encode())
        write_json(root / 'paired-summary.json', result)
    return result


def complete(data, emotion, strength=1):
    root = folder(data.task, emotion, strength)
    marker = root / 'paired-summary.json'
    if not marker.exists() or not (root / 'scores.jsonl').exists():
        return False
    result = read(marker)
    test = data.rows('test_ids')
    return (result['answers'] == len(test) and result['protocol'] == arm_receipt(data, emotion, strength)
            and result['vector'] == digest(folder(data.task, emotion) / 'direction.pt')
            and all((root / 'answers' / (row_id(r) + '.json')).is_file() for r in test))


def show(stats):
    for key, label in [('results', 'neutral → divergence ×1'), ('original_x1_vs_neutral', 'neutral → original ×1'),
                       ('vs_original_x1', 'original ×1 → divergence ×1'),
                       ('natural_vs_neutral', 'neutral → natural emotion')]:
        for r in stats.get(key, []):
            if r['metric'].startswith('instructions_'):
                continue
            ci = r.get('ci95_gain_pp', r.get('ci95_pp'))
            interval = f'95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]' if ci else 'CI unavailable'
            if 'mcnemar_exact_p' in r:
                detail = f"{r['wins']} rescued / {r['losses']} broken, McNemar p={r['mcnemar_exact_p']:.4g}"
            else:
                detail = f"paired t p={r['p']:.4g}" if r['p'] is not None else 'p unavailable'
            print(f"  {r['order']} {r['metric']} {label}: {r['native']:.1%} → {r['steered']:.1%} "
                  f"({r['gain_pp']:+.2f} pp), {interval}, {detail}")


def child(action, task, emotion):
    # IFEval and LiveBench import different official scorers under the same package name.
    subprocess.run([sys.executable, '-u', __file__, action, task, emotion], cwd=ROOT, check=True)


def summary():
    done = total = 0
    for task, emotion in JOBS:
        root = folder(task, emotion)
        fit, test = SIZES[task]
        orders = 2 if task == 'pbif' else 1
        count = len(list((root / 'answers').glob('*.json')))
        done += count
        total += test * orders
        print(f"{task} {emotion} · fit {len(list((root/'pairs').glob('*.pt')))}/{fit*orders} · "
              f"edits {count}/{test*orders} ({count/(test*orders):.1%})", flush=True)
        marker = root / 'paired-summary.json'
        if marker.exists() and read(marker)['answers'] == count:
            show(read(marker))
        elif count:
            child('live', task, emotion)
    print(f'Total {done}/{total} edits ({done/total:.1%}), including angry IFEval.')


def worker():
    from src.fast_dllm import diffa_generate as decoder
    if not callable(decoder.get_transfer_index_dynamic):
        raise ValueError('Expected the native dynamic decoder')
    with lock(OUT / 'worker.lock'), lock(pilot.OUT / 'worker.lock'):
        data = {task: cohort(task) for task in SIZES}
        pending = []
        for task, emotion in JOBS:
            current = data[task]
            current.protocol(emotion)
            if not complete(current, emotion):
                pending.append((task, emotion))
        if not pending:
            print('All 16 divergence settings already scored. Queue unchanged.')
            return
        for task in dict.fromkeys(t for t, _ in pending):
            child('check', task, 'angry')
        if any(data[t].settings != data['ifeval'].settings for t, _ in pending):
            raise ValueError('Checkpoints or decoder settings differ across benchmarks')
        print(f'Preflight passed. Taking priority for {len(pending)} settings.')
        with pilot.priority(resume_after=False), ExitStack() as stack, torch.inference_mode():
            model = None
            for task, emotion in pending:
                current = data[task]
                answers = folder(task, emotion) / 'answers'
                if any(not (answers / (row_id(r) + '.json')).exists() for r in current.rows('test_ids')):
                    if model is None:
                        stack.enter_context(gpu())
                        model = Diffa(1024, 'answer')
                    if model.settings != current.settings:
                        raise ValueError(f'{task} decoder mismatch')
                    generate(model, decoder, current, emotion)
                child('score', task, emotion)
                if not complete(current, emotion):
                    raise RuntimeError(f'Incomplete scoring for {task} {emotion}')
        print('All divergence runs scored. Original queues remain paused.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'run', 'summary', 'check', 'live', 'score'])
    parser.add_argument('task', nargs='?', choices=SIZES)
    parser.add_argument('emotion', nargs='?', choices=queue.EMOTIONS)
    args = parser.parse_args()
    os.chdir(ROOT)
    if (ROOT.parent / '.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent / '.hf_home'))
    if args.action == 'start':
        pilot.start(OUT, __file__, 'DIFFA 1k divergence L31 ×1')
    elif args.action == 'run':
        worker()
    elif args.action == 'summary':
        summary()
    elif not args.task or not args.emotion:
        parser.error('Internal scoring actions require a task and emotion')
    else:
        data = cohort(args.task)
        if args.action == 'check':
            example = data.rows('test_ids')[0]
            import_module('v2.benchmarks.' + args.task).score(
                data.run / 'release', data.plan['bank'], [dict(example, response='Test')])
            print(f'{args.task} scorer ready')
        else:
            show(score(data, args.emotion, final=args.action == 'score'))
