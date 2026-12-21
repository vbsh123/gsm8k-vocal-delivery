"""Natural Qwen2.5 spoken delivery on the MathIF and PBIF steering test splits."""
import argparse
import os
import subprocess

import qwen25_l20 as follow
from qwen25_reverse import BUDGET, STYLES, old, qwen
from v2.reverse_ifeval import read
from v2.utils import ROOT, digest, freeze, gpu, seed, write_json

OUT = ROOT/'outputs/qwen25-spoken-1024-natural-terrified'
TASKS = ('mathif', 'pbif')


def path(task, key, style):
    return OUT/task/'answers'/style/f'{key}.json'


def saved(task, key, q, order, style, receipt):
    file = path(task, key, style)
    if not file.exists():
        return None
    row = read(file)
    if ((row['protocol'], row['key'], row['q'], row['order'], row['style']) !=
            (receipt, key, q, order, style) or not isinstance(row['response'], str)):
        raise ValueError(f'Incompatible natural answer at {file}')
    return row


def prepare(task):
    spec, splits, paths = follow.source(task, natural_out=OUT)
    items = splits['test']
    # The prior run used neutral input for all arms. Only its unedited arm is natural.
    spec.pop('start')
    spec.update(model=qwen.MODEL, placement='spoken', styles=list(STYLES), items=items,
                instruction=follow.BENCH[task].INSTRUCTION, steering=False)
    protocol = OUT/task/'protocol.json'
    freeze(protocol, spec)
    receipt = digest(protocol)
    pending = []
    reused = 0
    for key, (q, order) in items.items():
        for style in STYLES:
            if saved(task, key, q, order, style, receipt) is not None:
                continue
            base = follow.previous(task, key, spec.get('prior')) if style == 'neutral' else None
            record = dict(protocol=receipt, key=key, q=q, order=order, style=style)
            if base is not None:
                write_json(path(task, key, style), dict(record, **base))
                reused += 1
            else:
                pending.append((record, paths[key, style]))
    print(f'{task}: copied {reused} neutral controls, {len(pending)} generations pending.')
    return pending


def generate(task, pending, model, processor):
    prompt = processor.apply_chat_template(qwen.conversation(follow.BENCH[task].INSTRUCTION),
                                           tokenize=False, add_generation_prompt=True)
    for i, (record, wav) in enumerate(pending, 1):
        inputs = qwen.prepare_inputs(model, processor, wav, prompt)
        text, tokens = qwen.generate_tokens(model, processor, inputs, BUDGET)
        write_json(path(task, record['key'], record['style']), dict(record, response=text, token_ids=tokens))
        print(f"{task} {i}/{len(pending)} ({i/len(pending):.1%}) {record['style']} "
              f"{record['q']} {record['order']} · {len(tokens)} tokens")


def score(task, final=False):
    folder = OUT/task
    spec = read(folder/'protocol.json')
    receipt = digest(folder/'protocol.json')
    if digest(follow.SOURCE/task/'plan.json') != spec['source']:
        raise ValueError(f'Changed audio plan for {task}')
    rows = []
    for key, (q, order) in spec['items'].items():
        pair = [saved(task, key, q, order, style, receipt) for style in STYLES]
        if None in pair:
            if final:
                raise ValueError(f'Incomplete natural pair for {task} {q} {order}')
            continue
        rows.extend(pair)
    if not rows:
        return {}
    scores = {s: {} for s in spec['orders']}
    for row, m in zip(rows, follow.metrics(task, rows), strict=True):
        scores[row['order']].setdefault(row['q'], {})[row['style']] = m
    results = {}
    for order, group in scores.items():
        if not group:
            continue
        for metric in next(iter(group.values()))['neutral']:
            if metric == 'instructions':
                continue
            values = [[pair[style][metric] for pair in group.values()] for style in STYLES]
            results[f'{order} {metric}'.strip()] = follow.compare(*values, binary=isinstance(values[0][0], bool))
    if final:
        write_json(folder/'paired.json', dict(protocol=receipt, scores=scores, results=results))
    return results


def summary():
    print('Qwen2.5 spoken · natural neutral → terrified · 1024 tokens · unadjusted paired tests')
    for task in TASKS:
        folder = OUT/task
        keys = [{p.stem for p in (folder/'answers'/style).glob('*.json')} for style in STYLES]
        n, total = len(keys[0] & keys[1]), follow.TOTAL[task]
        print(f'{task}: {n}/{total} pairs ({n/total:.1%})')
        if (folder/'paired.json').is_file():
            report = read(folder/'paired.json')
            if report['protocol'] != digest(folder/'protocol.json') or n != total:
                raise ValueError(f'Inconsistent {task} summary')
            follow.report(report['results'])
        elif n:
            follow.report(score(task))


def run():
    import torch
    pending = {task: prepare(task) for task in TASKS}
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    with gpu(), torch.inference_mode():
        seed()
        model = None
        for task, jobs in pending.items():
            if jobs:
                if model is None:
                    model, processor = qwen.load_model()
                generate(task, jobs, model, processor)
            subprocess.run([old.SCORER, '-u', __file__, 'score', task], env=env, check=True)
    print('Natural MathIF and PBIF complete. Stopping for review. No steering scheduled.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'run', 'score', 'summary'])
    parser.add_argument('task', nargs='?', choices=TASKS)
    args = parser.parse_args()
    if args.action == 'check':
        for task in TASKS:
            prepare(task)
    elif args.action == 'run':
        run()
    elif args.action == 'score':
        follow.report(score(args.task, final=True))
    else:
        summary()
