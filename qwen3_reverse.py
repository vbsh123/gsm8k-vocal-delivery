"""Qwen3-Omni spoken IFEval. Reverse one first-divergence vector per layer."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys

import qwen3_ifeval as natural
from qwen3_ifeval import o
from kimi_ifeval_aligned_fit import partition, read, SPLIT
from v2.experiment import save_tensor

DEV_SIZE = 128
OUT = natural.OUT/f'reverse-spoken-dev{DEV_SIZE}'
LAYERS = tuple(range(48))
STYLES = ('neutral', 'angry')


def configure_emotion(emotion):
    global STYLES, OUT
    if emotion is None:
        selected = natural.selected_styles()
        emotion = selected[1] if len(selected) == 2 else 'angry'
    STYLES = natural.selected_styles(emotion)
    suffix = '' if emotion == 'angry' else '-' + emotion
    OUT = natural.OUT/f'reverse-spoken-dev{DEV_SIZE}{suffix}'


def plan():
    bank, hashes, ids = o.plan()
    config = read(natural.OUT/'protocol.json')
    mode = config['precision']
    if mode not in ('bf16', 'nf4') or config != natural.protocol(ids, mode):
        raise ValueError('Unexpected Qwen3 natural protocol')
    split = read(SPLIT)
    groups = partition(split)
    if split['official_revision'] != o.ifeval.REVISION or set(sum(groups.values(), [])) != set(ids):
        raise ValueError('Unexpected spoken IFEval split')
    # Extend the original 64-item dev set without touching any held-out ID.
    extra = set(random.Random(42).sample(groups['fit'], DEV_SIZE - len(groups['dev'])))
    groups['fit'] = [q for q in groups['fit'] if q not in extra]
    groups['dev'] = sorted(extra.union(groups['dev']))
    return bank, hashes, groups, mode


def controls(bank, hashes, groups, mode):
    o.OUT = natural.OUT
    rows, checksums = {}, {}
    for record, path, row in o.records(bank, hashes, sum(groups.values(), []), ('spoken',), styles=STYLES):
        q, style = record['question_id'], record['style']
        if row is None:
            raise ValueError(f'Incomplete spoken baseline at {path}. Resume the natural queue first.')
        tokens = row['token_ids']
        if (not 0 < len(tokens) <= natural.BUDGET or any(t in natural.STOP for t in tokens[:-1])
                or (len(tokens) < natural.BUDGET and tokens[-1] not in natural.STOP)):
            raise ValueError(f'Invalid saved prediction stream at {path}')
        rows[q, style] = row
        checksums[f'{q}/{style}'] = o.digest(path)
    spec = dict(version=1, source=o.digest(natural.OUT/'protocol.json'), precision=mode,
                groups=groups, controls=checksums, direction=f'{STYLES[1]}-minus-neutral',
                fit='first divergent prediction including EOS', layers=list(LAYERS),
                placement='spoken', schedule='all answer predictions', strength=-1)
    o.freeze(OUT/'protocol.json', spec)
    return rows, o.digest(OUT/'protocol.json')


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        raise ValueError('Unmatched token lengths without a differing prediction')
    return None


def prepared(model, processor, row):
    r = row['record']
    return natural.prepare_inputs(model, processor, r['prompt'], o.AUDIO/r['clip'])


def replay(model, processor, row, index):
    """Capture the last position predicting the disagreement, before consuming it."""
    import torch
    layers = model.model.layers
    hidden = {}
    counts = [0] * len(layers)

    def capture(i):
        def observe(module, args, output):
            if counts[i] == index:
                hidden[i] = output[0, -1].detach().float().clone()
            counts[i] += 1
        return observe

    with ExitStack() as hooks:
        for i, layer in enumerate(layers):
            hooks.callback(layer.register_forward_hook(capture(i)).remove)
        result = natural.generate_prepared(model, processor, prepared(model, processor, row), index+1)
    if result['token_ids'] != row['token_ids'][:index+1] or any(n != index+1 for n in counts):
        raise ValueError(f"Natural token replay changed for {row['record']['clip']}")
    return torch.stack([hidden[i] for i in range(len(layers))]).cpu()


def fit(model, processor, ids, rows, receipt):
    import torch
    path = OUT/'fit.pt'
    shape = (len(LAYERS), model.config.text_config.hidden_size)
    state = dict(receipt=receipt, steps=[], total=torch.zeros(shape, dtype=torch.float64))
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['receipt'] != receipt or state['total'].shape != shape or len(state['steps']) > len(ids):
            raise ValueError('Incompatible Qwen3 fit checkpoint')
    for q in ids[len(state['steps']):]:
        n, a = [rows[q, s] for s in STYLES]
        idx = first_difference(n['token_ids'], a['token_ids'])
        if idx is not None:
            delta = replay(model, processor, a, idx) - replay(model, processor, n, idx)
            if not delta.isfinite().all():
                raise ValueError(f'Non-finite vector for {q}')
            state['total'] += delta.double()
        state['steps'].append(None if idx is None else idx + 1)
        save_tensor(path, state)
        o.write_json(OUT/'progress.json', dict(done=len(state['steps']), total=len(ids)))
        print(f"Fit {len(state['steps'])}/{len(ids)} · {q} · first disagreement {state['steps'][-1]}")
    count = sum(i is not None for i in state['steps'])
    if not count:
        raise ValueError('No differing predictions in the fitting split')
    vectors = (state['total'] / count).float()
    if not vectors.isfinite().all() or not vectors.norm(dim=-1).all():
        raise ValueError('Invalid layer vectors')
    o.freeze(OUT/'fit.json', dict(receipt=receipt, steps=state['steps'], pairs=count,
                                norms=vectors.norm(dim=-1).tolist(), sha256=o.sha256(vectors.numpy().tobytes()).hexdigest()))
    print(f'Used {count}/{len(ids)} divergent pairs')
    return vectors


@contextmanager
def reverse(layer, vector):
    # Qwen3 returns a tensor directly. Only the last position predicts an answer.
    calls = []
    def edit(module, args, output):
        if output.ndim != 3 or output.shape[0] != 1 or (calls and output.shape[1] != 1):
            raise ValueError('Unexpected decoder positions during Qwen3 generation')
        calls.append(output.shape[1])
        result = output.clone()
        result[:, -1, :] -= vector.to(output)
        return result
    hook = layer.register_forward_hook(edit)
    try:
        yield calls
    finally:
        hook.remove()


def evaluate(model, processor, bank, rows, vectors, folder, start, ids, layers, evaluator):
    folder.mkdir(exist_ok=True, parents=True)
    receipt = o.digest(OUT/'fit.json')
    o.freeze(folder/'settings.json', dict(fit=receipt, start=start, ids=ids, layers=list(layers)))
    for j, q in enumerate(ids, 1):
        inputs = None
        for layer in layers:
            path = folder/f'L{layer:02d}'/f'{q}.json'
            if path.exists():
                continue
            if inputs is None:
                inputs = prepared(model, processor, rows[q, start])
            with reverse(model.model.layers[layer], vectors[layer]) as calls:
                answer = natural.generate_prepared(model, processor, inputs, natural.BUDGET)
            if len(calls) != len(answer['token_ids']):
                raise ValueError('Missing intervention during answer generation')
            scores = o.instruction_score(bank[q], answer['response'], evaluator)
            o.write_json(path, dict(fit=receipt, start=start, q=q, layer=layer, scores=scores, **answer))
            print(f'{folder.name} {start} {j}/{len(ids)} · {q} L{layer:02d} · {answer["output_tokens"]} tokens')


def results(folder, rows):
    settings = read(folder/'settings.json')
    start, ids = settings['start'], settings['ids']
    if settings['fit'] != o.digest(OUT/'fit.json'):
        raise ValueError(f'Changed fit at {folder}')
    data = {}
    for layer in settings['layers']:
        matched = []
        for q in ids:
            path = folder/f'L{layer:02d}'/f'{q}.json'
            if not path.is_file():
                continue
            row = read(path)
            if (row['fit'], row['q'], row['layer'], row['start']) != (settings['fit'], q, layer, start):
                raise ValueError(f'Incompatible steering result at {path}')
            matched.append((rows[q, start]['scores'], row['scores']))
        if not matched:
            continue
        metrics = {}
        for mode in ('strict', 'loose'):
            for key in ('prompt', 'instructions'):
                pairs = [(a[mode][key], b[mode][key]) for a, b in matched]
                if key == 'prompt':
                    stats = o.paired(pairs)
                    stats['p'] = stats['mcnemar_exact_p']
                else:
                    pairs = [(mean(a), mean(b)) for a, b in pairs]
                    stats = o.paired_mean([b-a for a, b in pairs])
                stats.update(n=len(pairs), before=mean(a for a, _ in pairs), after=mean(b for _, b in pairs))
                metrics[mode+'_'+key] = stats
        data[layer] = metrics
    return data


def select(data, n):
    if set(data) != set(LAYERS) or any(m['n'] != n for d in data.values() for m in d.values()):
        raise ValueError('Selection requires the complete dev sweep')
    return max(LAYERS, key=lambda i: (data[i]['strict_prompt']['steered_correct'],
                                      data[i]['loose_prompt']['steered_correct'], -i))


def report(folder, data):
    settings = read(folder/'settings.json')
    total = len(settings['ids']) * len(settings['layers'])
    done = sum(m['strict_prompt']['n'] for m in data.values())
    print(f"{folder.parent.name} ×−1 · {folder.name} · {done}/{total} ({done/total:.1%})")
    print('Layer    N  metric                 base    edited   gain pp  wins/losses    p')
    for layer, metrics in data.items():
        for name, m in metrics.items():
            flips = f"{m['wins']}/{m['losses']}" if 'wins' in m else '–'
            p = f"{m['p']:.4g}" if m['p'] is not None else 'n/a'
            print(f"L{layer:02d}    {m['n']:3}  {name:20} {m['before']:7.2%} {m['after']:8.2%} "
                  f"{m['gain_pp']:+8.2f} {flips:>11}   {p}")


def experiment(model, processor, bank, rows, groups, vectors, evaluator, start, full):
    root = OUT/start

    def sweep(name, ids, layers):
        folder = root/name
        evaluate(model, processor, bank, rows, vectors, folder, start, ids, layers, evaluator)
        data = results(folder, rows)
        o.write_json(folder/'paired.json', data)
        report(folder, data)
        return data

    if full:
        sweep('all-test', groups['test'], LAYERS)
    else:
        dev = sweep('dev', groups['dev'], LAYERS)
        winner = select(dev, len(groups['dev']))
        o.freeze(root/'selection.json', dict(layer=winner, dev=o.digest(root/'dev/paired.json'),
                                            ranking='strict prompt, loose prompt, lower layer index'))
        print(f'Frozen dev selection L{winner:02d}. Starting held-out evaluation.')
        sweep('test', groups['test'], (winner,))


def summary():
    if not (OUT/'protocol.json').exists():
        print('Waiting for spoken natural results. See', OUT/'run.log')
        return
    bank, hashes, groups, mode = plan()
    rows, _ = controls(bank, hashes, groups, mode)
    if not (OUT/'fit.json').exists():
        path = OUT/'progress.json'
        done = read(path)['done'] if path.exists() else 0
        print(f"Fit {done}/{len(groups['fit'])} ({done/len(groups['fit']):.1%}). See", OUT/'run.log')
        return
    print(f"Qwen3-Omni {mode} · spoken · away from {STYLES[1]} · {read(OUT/'fit.json')['pairs']}/{len(groups['fit'])} divergent fit pairs")
    print('Unadjusted paired tests. Exact McNemar for prompts and paired t for per-prompt instruction means.')
    for start in STYLES:
        for phase in ('dev', 'test', 'all-test'):
            folder = OUT/start/phase
            if (folder/'settings.json').exists():
                report(folder, results(folder, rows))


def worker(args):
    print('Waiting behind the natural Qwen3 queue, including written IFEval.')
    with o.lock(natural.OUT/'launch.lock', wait=True), o.lock(natural.OUT/'worker.lock', wait=True):
        bank, hashes, groups, mode = plan()
        rows, receipt = controls(bank, hashes, groups, mode)
    import torch
    import transformers
    if transformers.__version__ != '4.57.6':
        raise ValueError('Use the same Qwen3 packages as the natural queue')
    o.check_audio(bank, hashes, list(bank), ('spoken',), styles=STYLES)
    o.ifeval.release(o.CACHE)
    evaluator = o.ifeval.official_scorer(o.CACHE)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    path = natural.checkpoint()
    print('Waiting for the GPU.')
    with o.gpu():
        o.seed()
        model, processor = natural.load(path, mode)
        if len(model.model.layers) != len(LAYERS):
            raise ValueError('Expected 48 Qwen3-Omni decoder layers')
        with torch.inference_mode():
            vectors = fit(model, processor, groups['fit'], rows, receipt).to(model.device)
            for start in STYLES if args.input == 'both' else (args.input,):
                experiment(model, processor, bank, rows, groups, vectors, evaluator, start, args.all_test)


def start(args):
    _, _, groups, mode = plan()
    deps = natural.OUT/'packages-v1'
    if not (deps/f'{mode}.ready').exists():
        raise RuntimeError('Run this on the Qwen3 machine with the natural environment')
    n = len(LAYERS) * (len(groups['test']) if args.all_test else len(groups['dev']))
    if not args.all_test:
        n += len(groups['test'])
    print(f"Fit {len(groups['fit'])} · dev {len(groups['dev'])} · test {len(groups['test'])}")
    print(f"Spoken IFEval · {mode} · {STYLES[1]} minus neutral ×−1 · input {args.input} · "
          f"{n * (2 if args.input == 'both' else 1)} planned edits.")
    OUT.mkdir(exist_ok=True, parents=True)
    # The previous launcher may still be waiting behind the natural queue.
    legacy = natural.OUT/'reverse-spoken/worker.lock'
    if legacy.exists():
        try:
            with o.lock(legacy):
                pass
        except BlockingIOError:
            raise SystemExit('The 64-prompt reverse worker is still queued or running. No second sweep started.')
    with (OUT/'worker.lock').open('a') as lease, (OUT/'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Already queued or running.')
            return
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), 'worker', '--input', args.input, '--emotion', STYLES[1]]
        if args.all_test:
            cmd.append('--all-test')
        env = dict(os.environ, PYTHONPATH=str(deps), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
        child = subprocess.Popen(cmd, cwd=o.ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lease.fileno(),))
        print(f'Queued PID {child.pid}. Log at {log.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'worker', 'summary'))
    parser.add_argument('--emotion', choices=o.STYLES[1:], help='Default to the single natural emotion or angry')
    parser.add_argument('--input', choices=(*o.STYLES, 'both'), default='neutral')
    parser.add_argument('--all-test', action='store_true', help='Explore every layer on the 254 test items instead of selecting on dev')
    args = parser.parse_args()
    natural.configure()
    configure_emotion(args.emotion)
    if args.input not in (*STYLES, 'both'):
        parser.error(f'Use neutral, {STYLES[1]} or both as the input')
    if args.action == 'start':
        start(args)
    elif args.action == 'summary':
        summary()
    else:
        worker(args)
