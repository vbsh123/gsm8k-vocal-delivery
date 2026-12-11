"""Spoken Qwen, 1024 tokens. Fit four task-specific directions and apply -1 at audio L19."""
import argparse
import fcntl
import os
import subprocess
import sys
from contextlib import nullcontext
from statistics import mean

import kimi_spoken_l12 as full_kimi
import qwen_ifeval_selected as previous
from qwen_ifeval_layer_sweep import audio_mask, capture, edit, natural, qwen, read, SCORER
from run_queues import kimi_x2_after_qwen as kimi
from run_queues import qwen_after_kimi as cache
from run_queues.kimi_phi_space import wait_for_space
from run_queues.kimi_spoken_audio import RUNS
from v2 import examples
from v2.benchmarks import ifeval, ifbench, mathif, pbif
from v2.experiment import row_id, save_tensor
from v2.recordings import clip_path
from v2.scoring import paired, paired_mean
from v2.utils import ROOT, digest, freeze, gpu, lock, read_rows, write_json

OUT = ROOT / 'outputs/qwen-spoken-1k-audio-l19-minus1'
TASKS = dict(ifeval=ifeval, ifbench=ifbench, mathif=mathif, pbif=pbif)
STYLES = ('neutral', 'angry', 'happy', 'sad', 'terrified')
METRICS = dict(ifeval=('strict_prompt', 'loose_prompt'), ifbench=('strict_prompt', 'loose_prompt'),
               mathif=('correct', 'hard', 'soft'), pbif=('constraints', 'all_seven'))


def prepare(task):
    src = RUNS / task
    folder = OUT / task
    plan = read(src / 'plan.json')
    if (plan['benchmark'], plan['placement'], plan['model']) != (task, 'spoken', 'kimi'):
        raise ValueError(f'Wrong spoken input plan: {src}')
    previous_receipt = None
    if task == 'ifeval':
        old = read(previous.OUT / 'protocol.json')
        fit, test = old['fit'], old['test']
        previous_receipt = digest(previous.OUT / 'protocol.json')
        if (old['budget'] != 1024 or old['start'] != 'neutral' or old['vector'] != 'terrified-minus-neutral'
                or old['arms']['audio-L19-x-1'] != ['audio', 19, -1]
                or old['audio_plan'] != digest(src / 'plan.json')):
            raise ValueError('Cannot reuse the selected IFEval run with these inputs')
    else:
        examples.canonical_split(folder, plan)
        fit, test = examples.split_ids(folder / 'split.json', plan['bank'], task)
    if set(fit) & set(test) or len(fit) + len(test) != len(set(fit + test)) or set(fit + test) != set(plan['bank']):
        raise ValueError('Invalid fitting/test partition')
    orders = pbif.ORDERS if task == 'pbif' else ('',)
    records = {(r['question_id'], r['order'], r['style']): r for r in plan['records']}
    expected = {(q, order, style) for q in fit + test for order in orders for style in STYLES}
    if set(records) != expected or len(records) != len(plan['records']):
        raise ValueError(f'Incomplete or duplicate spoken records: {task}')
    # Use the recordings verified in the complete Kimi run, never its responses as Qwen controls.
    source_digest = digest(src / 'plan.json')
    hashes = {row_id(a['record']): a['audio_sha256'] for a in read_rows(src / 'natural/scores.jsonl')
              if a['plan_sha256'] == source_digest}
    if set(hashes) != {row_id(r) for r in records.values()}:
        raise ValueError(f'Missing verified recording hashes: {task}')
    identity = dict(benchmark=task, budget=1024, layer=19, group='audio', strength=-1, start='neutral',
                    styles=list(STYLES), fit=fit, test=test, orders=list(orders), revision=qwen.REVISION,
                    system=qwen.SYSTEM_PROMPT, transformers=qwen.TRANSFORMERS, source=source_digest,
                    source_scores=digest(src / 'natural/scores.jsonl'), previous=previous_receipt)
    freeze(folder / 'protocol.json', identity)
    return identity, records, hashes


def answer(folder, receipt, row, style):
    path = folder / 'answers' / style / (row_id(row) + '.json')
    if path.exists():
        data = read(path)
        if (data['protocol'], data['row'], data['arm']) != (receipt, row_id(row), style) or not isinstance(data['response'], str):
            raise ValueError(f'Incompatible Qwen answer: {path}')
        return data['response']
    return None


def generate(task):
    import torch
    spec, records, hashes = prepare(task)
    src, folder = RUNS / task, OUT / task
    receipt = digest(folder / 'protocol.json')
    pending = {}
    for q in spec['test']:
        for order in spec['orders']:
            row = records[q, order, 'neutral']
            for style in STYLES:
                if answer(folder, receipt, row, style) is not None:
                    continue
                if task == 'ifeval' and style in ('neutral', 'terrified'):
                    old_arm = 'neutral' if style == 'neutral' else 'audio-L19-x-1'
                    old = previous.saved(old_arm, q, spec['previous'])
                    if old is not None:
                        write_json(folder / 'answers' / style / (row_id(row) + '.json'),
                                   dict(protocol=receipt, arm=style, row=row_id(row), response=old['response'],
                                        reused=str(previous.answer_path(old_arm, q).relative_to(ROOT))))
                        continue
                pending.setdefault((q, order), []).append(style)
    if not pending:
        return
    directions = [s for s in STYLES[1:] if any(s in arms for arms in pending.values())]
    with gpu(), torch.inference_mode():
        model, processor = qwen.load_model()
        layer = model.thinker.model.layers[19]

        def inputs(row):
            path = clip_path(src, row['clip'])
            if read(path.with_suffix('.json'))['audio_sha256'] != hashes[row_id(row)]:
                raise ValueError(f'Recording differs from scored source: {path}')
            text = processor.apply_chat_template(qwen.conversation(row['prompt']), tokenize=False,
                                                 add_generation_prompt=True)
            return qwen.prepare_inputs(model, processor, path, text)

        vectors = {}
        if directions:
            totals = {}
            for index, q in enumerate(spec['fit'], 1):
                for order in spec['orders']:
                    for style in ('neutral', *directions):
                        row = records[q, order, style]
                        key = row_id(row)
                        path = folder / 'fit' / (key + '.pt')
                        if not path.exists():
                            # Audio positions are captured only on prefill, before any answer tokens.
                            _, state = capture(model, processor, inputs(row), [layer], budget=1)
                            save_tensor(path, dict(protocol=receipt, row=key, value=state['audio'][0]))
                        item = torch.load(path, map_location='cpu', weights_only=True)
                        value = item['value']
                        if ((item['protocol'], item['row']) != (receipt, key)
                                or value.shape != (model.thinker.config.text_config.hidden_size,)
                                or not value.isfinite().all()):
                            raise ValueError(f'Invalid audio capture: {path}')
                        if style not in totals:
                            totals[style] = torch.zeros_like(value, dtype=torch.float64)
                        totals[style] += value
                print(f'{task}: fit {index}/{len(spec["fit"])}', flush=True)
            n = len(spec['fit']) * len(spec['orders'])
            vectors = {s: ((totals[s] - totals['neutral']) / n).float() for s in directions}
        for index, ((q, order), styles) in enumerate(pending.items(), 1):
            row = records[q, order, 'neutral']
            key = row_id(row)
            x = inputs(row)
            mask = audio_mask(model, x)
            for style in styles:
                hook = nullcontext() if style == 'neutral' else edit(layer, 'audio', vectors[style], mask, strength=-1)
                with hook:
                    text, tokens = qwen.generate_prepared(model, processor, x, spec['budget'])
                write_json(folder / 'answers' / style / (key + '.json'),
                           dict(protocol=receipt, row=key, arm=style, response=text, tokens=tokens))
            print(f'{task}: test {index}/{len(pending)} · {q} {order}', flush=True)


def paired_results(task, spec, records, *, live=False):
    folder = OUT / task
    receipt = digest(folder / 'protocol.json')
    src = RUNS / task
    if digest(src / 'plan.json') != spec['source']:
        raise ValueError(f'Spoken input plan changed for {task}')
    bank = read(src / 'plan.json')['bank']
    results = {}
    for order in spec['orders']:
        rows = {style: [] for style in STYLES}
        for q in spec['test']:
            row = records[q, order, 'neutral']
            texts = {s: answer(folder, receipt, row, s) for s in STYLES}
            missing = [s for s, text in texts.items() if text is None]
            if missing:
                if live:
                    continue
                raise ValueError(f'Missing {task} {order} {q} {missing}')
            for style, text in texts.items():
                rows[style].append(dict(row, response=text))
        n = len(rows['neutral'])
        if live:
            print(f'  Live {order or task}: {n}/{len(spec["test"])} prompts matched across all five conditions', flush=True)
        if not n:
            continue
        scores = {style: TASKS[task].score(src / 'release', bank, batch)
                  for style, batch in rows.items()}
        for style in STYLES[1:]:
            for metric in METRICS[task]:
                pairs = [(a[metric], b[metric]) for a,b in zip(scores['neutral'], scores[style], strict=True)]
                if len(pairs) != n:
                    raise ValueError(f'Scorer missed requests for {task}/{style}')
                if metric in ('soft', 'constraints'):
                    stats = paired_mean([b-a for a,b in pairs])
                else:
                    stats = paired(pairs)
                results[' '.join(filter(None, (order, style, metric)))] = dict(
                    neutral=mean(a for a,b in pairs), edited=mean(b for a,b in pairs), **stats)
    return results


def score(task):
    spec, records, _ = prepare(task)
    folder = OUT / task
    results = paired_results(task, spec, records)
    write_json(folder / 'paired.json', dict(protocol=digest(folder / 'protocol.json'), results=results))
    # A coordinator started before this update still launches a fresh scorer
    # per benchmark. Keep it blocked in the last scorer until the edit scores.
    run_half_if_ready()


def run_half_if_ready():
    if not (OUT / 'terrified-half.requested').exists() or not all(qwen_scored(t) for t in TASKS):
        return
    with lock(OUT / 'terrified-half.lock', wait=True):
        if previous.half_complete():
            return
        print('All four Qwen benchmarks scored. Running spoken IFEval audio L19 −0.5× away from terrified.', flush=True)
        subprocess.run(['conda', 'run', '--no-capture-output', '-n', 'qwen-omni', 'python', '-u',
                        previous.__file__, 'half-run'], cwd=ROOT, check=True)
        subprocess.run([SCORER, '-u', previous.__file__, 'half-score'], cwd=ROOT, check=True)
        if not previous.half_complete():
            raise RuntimeError('Missing Qwen −0.5× scores. Holding the Kimi 1k handoff.')


def summary():
    for task in TASKS:
        folder = OUT / task
        if not (folder / 'protocol.json').exists():
            print(f'{task}: pending')
            continue
        spec = read(folder / 'protocol.json')
        n = len(spec['test']) * len(spec['orders'])
        counts = {s: sum(1 for _ in (folder / 'answers' / s).glob('*.json')) for s in STYLES}
        print(task, ' · '.join(f'{s} {k}/{n}' for s, k in counts.items()), flush=True)
        if qwen_scored(task):
            results = read(folder / 'paired.json')['results']
        elif all(counts.values()):
            plan = read(RUNS / task / 'plan.json')
            records = {(r['question_id'], r['order'], r['style']): r for r in plan['records']}
            results = paired_results(task, spec, records, live=True)
        else:
            continue
        for name, stats in results.items():
            changes = ''
            if 'wins' in stats:
                changes = f", {stats['wins']} rescued / {stats['losses']} broken"
            print(f'  {name}: {stats["neutral"]:.1%} -> {stats["edited"]:.1%} ({stats["gain_pp"]:+.2f} pp){changes}')
    if (OUT / 'terrified-half.requested').exists():
        if previous.half_complete():
            print('Qwen IFEval audio L19 −0.5× scored.')
        else:
            pending = [task for task in TASKS if not qwen_scored(task)]
            if pending:
                print('Qwen IFEval audio L19 −0.5× requested. Waiting for ' + ', '.join(pending))
            else:
                print('Qwen IFEval audio L19 −0.5× requested. Awaiting final scores.')


def start(kimi_1k_after=False, terrified_half=False):
    OUT.mkdir(parents=True, exist_ok=True)
    # A worker started before the L12 upgrade can still own the old start lease.
    # The worker lock serializes both versions. Its next generate subprocess reads
    # the priority request below even when its parent already has the old code loaded.
    (OUT / 'kimi-l12-first.requested').touch()
    if terrified_half:
        (OUT / 'terrified-half.requested').touch()
        print('Requested Qwen IFEval audio L19 −0.5× away from terrified after all four benchmarks.')
    lease = 'kimi-1k-after.lock' if kimi_1k_after else 'l12-first-start.lock'
    logfile = 'kimi-1k-after.log' if kimi_1k_after else 'run.log'
    with (OUT / lease).open('a') as owner, (OUT / logfile).open('a') as log:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Already queued. Log: {log.name}')
            if terrified_half and all(qwen_scored(t) for t in TASKS) and not previous.half_complete():
                print('All four already scored. If Kimi has started, rerun this command after it finishes.')
            return
        cmd = [sys.executable, '-u', __file__, 'run']
        if kimi_1k_after:
            cmd.append('--kimi-1k-after')
        child = subprocess.Popen(cmd, cwd=ROOT,
                                 start_new_session=True, pass_fds=(owner.fileno(),),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        stages = 'Kimi 1k screen, Kimi 2k L12, Qwen 1k L19'
        if (OUT / 'terrified-half.requested').exists():
            stages += ', Qwen IFEval L19 −0.5×'
        if kimi_1k_after:
            stages += ', Kimi 1k L12'
        print(f'Queued {stages}, PID {child.pid}. Log: {log.name}')


def qwen_scored(task):
    folder = OUT / task
    result = folder / 'paired.json'
    return (result.is_file() and (folder / 'protocol.json').is_file()
            and read(result)['protocol'] == digest(folder / 'protocol.json'))


def worker(kimi_1k_after=False):
    if ROOT.parent.name != 'workspace':
        raise RuntimeError('Run this queue on Phi')
    os.environ.update(HF_HOME=str(cache.HUB.parent), HF_HUB_CACHE=str(cache.HUB),
                      HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0', HF_HUB_DISABLE_XET='1')
    print('Waiting for Kimi +2 sweeps and scoring.', flush=True)
    with lock(kimi.OUT / 'queue.lock', wait=True):
        # Join an active worker, or resume its missing work if it has exited.
        kimi.worker()
        full_kimi.run_tasks()
        todo = []
        for task in TASKS:
            spec, records, hashes = prepare(task)
            if qwen_scored(task):
                continue
            # Check the input recordings before reclaiming a checkpoint.
            for q, order, style in records:
                if q in spec['fit'] or style == 'neutral':
                    r = records[q, order, style]
                    path = clip_path(RUNS / task, r['clip'])
                    if read(path.with_suffix('.json'))['audio_sha256'] != hashes[row_id(r)]:
                        raise ValueError(f'Changed spoken recording: {path}')
            todo.append(task)
        if todo:
            with gpu():
                needed = cache.disk_target(cache.HUB, ready=True)
                cache.release_kimi_weights(needed)
                wait_for_space(ROOT, needed)
            for task in todo:
                subprocess.run(['conda', 'run', '--no-capture-output', '-n', 'qwen-omni', 'python', '-u',
                                __file__, 'generate', task], cwd=ROOT, check=True)
                subprocess.run([SCORER, '-u', __file__, 'score', task], cwd=ROOT, check=True)
        summary()
        # Also handle restarts when the four benchmark receipts already exist.
        run_half_if_ready()
        if kimi_1k_after:
            if not all(qwen_scored(t) for t in TASKS):
                raise RuntimeError('Qwen scoring is incomplete. Holding the Kimi 1k handoff.')
            print('Qwen finished scoring all four benchmarks. Starting Kimi spoken 1k L12.', flush=True)
            full_kimi.run_tasks(1024)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'run', 'generate', 'score', 'summary'))
    parser.add_argument('task', nargs='?', choices=TASKS)
    parser.add_argument('--kimi-1k-after', action='store_true', help='Follow completed Qwen scoring with Kimi L12 +2 at 1024 tokens')
    parser.add_argument('--terrified-half', action='store_true', help='Insert spoken IFEval audio L19 −0.5× before Kimi 1k')
    args = parser.parse_args()
    if args.terrified_half and args.action != 'start':
        parser.error('--terrified-half is a start option')
    if args.action == 'start':
        start(args.kimi_1k_after, args.terrified_half)
    elif args.action == 'run':
        with lock(OUT / 'worker.lock', wait=args.kimi_1k_after):
            worker(args.kimi_1k_after)
    elif args.action == 'summary':
        summary()
    elif args.task:
        # An already queued legacy coordinator may enter here after reclaiming
        # Kimi weights. Restore the normal model handoff before it starts Qwen.
        if (args.action == 'generate' and (OUT / 'kimi-l12-first.requested').exists()
                and not all(full_kimi.complete(task) for task in TASKS)):
            full_kimi.run_tasks()
            with gpu():
                needed = cache.disk_target(cache.HUB, ready=True)
                cache.release_kimi_weights(needed)
                wait_for_space(ROOT, needed)
        {'generate': generate, 'score': score}[args.action](args.task)
    else:
        parser.error('Specify a benchmark')
