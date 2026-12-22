"""Qwen2.5-Omni spoken IFEval, neutral audio, reverse first-divergence steering."""
import argparse
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
import random

import qwen_ifeval as natural
import qwen_ifeval_layer_sweep as old
import qwen_ifeval_selected as selected
import qwen_omni_text as qwen
from run_queues.qwen25_priority import priority
from v2 import reverse_ifeval as scoring
from v2.benchmarks import ifeval
from v2.experiment import save_tensor
from v2.scoring import instruction_score
from v2.utils import ROOT, digest, freeze, gpu, lock, seed, write_json

OUT = ROOT / 'outputs/qwen25-spoken-ifeval-1024-reverse-dev128'
LAYERS = tuple(range(28))
STYLES = ('neutral', 'terrified')
DEV_SIZE = 128
BUDGET = 1024


def plan():
    with gzip.open(natural.REFERENCE, 'rt') as stream:
        ref = json.load(stream)['ifeval']
    bank = ref['bank']
    pilot = random.Random(42).sample(sorted(bank), 200)
    fit, screen = old.split(pilot)
    pool, test = selected.split(bank, dict(fit=fit, test=screen))
    # Keep the historical Qwen test IDs separate. All fit clips are in the old 200.
    groups = dict(fit=pool[:-DEV_SIZE], dev=pool[-DEV_SIZE:], test=test)
    if (list(map(len, groups.values())) != [126, 128, 254] or
            len(set(sum(groups.values(), []))) != 508):
        raise ValueError('Unexpected spoken IFEval partition')
    return bank, groups, {(q, style): h for q, order, style, h, _ in ref['clips'] if not order}


def verified_clips(groups, hashes, *, extra_audio=None):
    # Both the original Kimi bank and the 200-question Qwen subset use hashed names.
    clips = {}
    for root in (natural.SPOKEN, old.SOURCE/'audio'):
        if not root.is_dir():
            continue
        index = root.parent/'plan.json'
        if index.is_file():
            for r in scoring.read(index)['records']:
                clips.setdefault((r['question_id'], r['style']), []).append(root/(r['clip']+'.wav'))
    paths, missing = {}, []
    for phase, ids in groups.items():
        for q in ids:
            for style in STYLES if phase == 'fit' else ('neutral',):
                key = q, style
                candidates = [OUT/'audio'/q/(style+'.wav'), *clips.get(key, []),
                              ROOT/'outputs/omni-ifeval/audio'/q/(style+'.wav')]
                if extra_audio is not None:
                    candidates.append(extra_audio/q/(style+'.wav'))
                path = next((p for p in candidates if p.is_file() and digest(p) == hashes[key]), None)
                if path is None:
                    missing.append(key)
                else:
                    paths[key] = path
    if missing:
        raise ValueError(f'Missing {len(missing)} verified clips, e.g. {missing[0]}. '
                         'Use the Kimi machine with the original spoken IFEval recordings.')
    print(f'Verified {len(paths)} WAVs.')
    return paths


def protocol(groups, torch_version):
    return dict(model=qwen.MODEL, revision=qwen.REVISION, transformers=qwen.TRANSFORMERS,
                torch=torch_version, prompt=ifeval.INSTRUCTION, system=qwen.SYSTEM_PROMPT,
                source=digest(natural.REFERENCE), scorer=ifeval.REVISION, groups=groups,
                styles=list(STYLES), placement='spoken', input='neutral', budget=BUDGET,
                layers=list(LAYERS), direction='terrified-minus-neutral', strength=-1,
                fit='first differing prediction including EOS', schedule='all answer predictions')


def capture(model, processor, inputs):
    """Record the state predicting each generated ID. Keep only one pair in GPU memory."""
    import torch
    layers = model.thinker.model.layers
    mask = old.audio_mask(model, inputs)
    states = torch.empty((len(layers), BUDGET, model.thinker.config.text_config.hidden_size),
                         device=model.device, dtype=model.dtype)
    counts = [0] * len(layers)

    def hook(i):
        def record(module, args, output):
            h = output[0]
            step = counts[i]
            old.check_shape(h, mask, step == 0)
            states[i, step].copy_(h[0, -1].detach())
            counts[i] += 1
        return record

    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            stack.callback(layer.register_forward_hook(hook(i)).remove)
        text, ids = qwen.generate_tokens(model, processor, inputs, BUDGET)
    if not ids or any(n != len(ids) for n in counts):
        raise ValueError('Qwen2.5 capture count differs from generated tokens')
    return dict(response=text, token_ids=ids), states


def fit_pair(model, processor, inputs, q):
    pair = {}
    pair['neutral'], neutral = capture(model, processor, inputs(q, 'neutral'))
    pair['terrified'], terrified = capture(model, processor, inputs(q, 'terrified'))
    index = scoring.first_difference(pair['neutral']['token_ids'], pair['terrified']['token_ids'])
    if index is None:
        return pair, None, None
    delta = (terrified[:, index].float() - neutral[:, index].float()).cpu()
    if not delta.isfinite().all():
        raise ValueError(f'Non-finite difference at {q}')
    return pair, index + 1, delta


def fit(model, processor, inputs, ids, receipt, *, out=None):
    import torch
    out = OUT if out is None else out
    path = out/'fit.pt'
    shape = (len(LAYERS), model.thinker.config.text_config.hidden_size)
    state = dict(receipt=receipt, steps=[], total=torch.zeros(shape, dtype=torch.float64))
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['receipt'] != receipt or state['total'].shape != shape or len(state['steps']) > len(ids):
            raise ValueError('Incompatible Qwen2.5 fit checkpoint')
    for q in ids[len(state['steps']):]:
        pair, step, delta = fit_pair(model, processor, inputs, q)
        if delta is not None:
            state['total'] += delta.double()
        state['steps'].append(step)
        write_json(out/'pairs'/f'{q}.json', dict(protocol=receipt, q=q, step=step, answers=pair))
        save_tensor(path, state)
        done = len(state['steps'])
        print(f'Fit {done}/{len(ids)} · {q} · first disagreement {step}')
    count = sum(s is not None for s in state['steps'])
    if not count:
        raise ValueError('No divergent predictions in fit pairs')
    vectors = (state['total'] / count).float()
    if not vectors.isfinite().all() or not vectors.norm(dim=-1).all():
        raise ValueError('Invalid steering vectors')
    freeze(out/'fit.json', dict(protocol=receipt, steps=state['steps'], pairs=count,
                                norms=vectors.norm(dim=-1).tolist(),
                                sha256=sha256(vectors.numpy().tobytes()).hexdigest()))
    return vectors


def control(q, receipt):
    path = OUT/'neutral'/'controls'/f'{q}.json'
    if path.exists():
        row = scoring.read(path)
        if (row['protocol'], row['q'], row['start']) != (receipt, q, 'neutral'):
            raise ValueError(f'Invalid saved control at {path}')
        return row


def phase_results(folder, receipt, *, out=None):
    out = OUT if out is None else out
    rows = {(q, 'neutral'): control(q, receipt) for q in scoring.read(folder/'settings.json')['ids']}
    data = scoring.results(folder, rows, out/'fit.json')
    scoring.report(folder, data)
    return data


def sweep(model, processor, inputs, bank, evaluator, vectors, receipt, phase, ids, layers, *, out=None):
    # A new fit can share the original neutral controls, but never its edited answers.
    out = OUT if out is None else out
    folder = out/'neutral'/phase
    checksum = digest(out/'fit.json')
    freeze(folder/'settings.json', dict(fit=checksum, start='neutral', ids=ids, layers=list(layers)))
    for j, q in enumerate(ids, 1):
        pending = [i for i in layers if not (folder/f'L{i:02d}'/f'{q}.json').exists()]
        base = control(q, receipt)
        if base is None and out != OUT:
            raise ValueError(f'Missing original control for {q}')
        if base is not None and not pending:
            continue
        x = inputs(q, 'neutral')
        mask = old.audio_mask(model, x)

        def answer():
            text, tokens = qwen.generate_tokens(model, processor, x, BUDGET)
            return dict(q=q, start='neutral', response=text, token_ids=tokens,
                        scores=instruction_score(bank[q], text, evaluator))

        if base is None:
            write_json(OUT/'neutral'/'controls'/f'{q}.json', dict(protocol=receipt, **answer()))
        for i in pending:
            with old.edit(model.thinker.model.layers[i], 'answer', vectors[i], mask, strength=-1):
                row = answer()
            write_json(folder/f'L{i:02d}'/f'{q}.json', dict(fit=checksum, layer=i, **row))
            print(f'{phase} {j}/{len(ids)} · {q} L{i:02d} · {len(row["token_ids"])} tokens')
    data = phase_results(folder, receipt, out=out)
    if set(data) != set(layers) or any(r['strict_prompt']['n'] != len(ids) for r in data.values()):
        raise ValueError(f'Incomplete {phase} scores')
    write_json(folder/'paired.json', data)
    return data


def experiment(model, processor, inputs, bank, groups, evaluator, receipt):
    vectors = fit(model, processor, inputs, groups['fit'], receipt).to(model.device)
    args = model, processor, inputs, bank, evaluator, vectors, receipt
    dev = sweep(*args, 'dev', groups['dev'], LAYERS)
    winner = scoring.select(dev, len(groups['dev']), LAYERS)
    freeze(OUT/'neutral/selection.json', dict(layer=winner, dev=digest(OUT/'neutral/dev/paired.json'),
                                             ranking='strict prompt, loose prompt, lower layer index'))
    print(f'Frozen dev winner L{winner:02d}. Starting test.')
    sweep(*args, 'test', groups['test'], (winner,))


def run(bank, groups, paths):
    import torch
    with lock(OUT/'worker.lock'):
        freeze(OUT/'protocol.json', protocol(groups, torch.__version__))
        receipt = digest(OUT/'protocol.json')
        if (OUT/'neutral/test/paired.json').is_file():
            summary(groups)
            return
        cache = OUT/'release'
        ifeval.release(cache)
        evaluator = ifeval.official_scorer(cache)
        print('Taking GPU priority over Kimi after preflight.')
        with priority(), gpu(), torch.inference_mode():
            seed()
            model, processor = qwen.load_model()
            if len(model.thinker.model.layers) != len(LAYERS):
                raise ValueError('Expected 28 Qwen2.5-Omni decoder layers')
            prompt = processor.apply_chat_template(qwen.conversation(ifeval.INSTRUCTION),
                                                   tokenize=False, add_generation_prompt=True)

            def inputs(q, style):
                return qwen.prepare_inputs(model, processor, paths[q, style], prompt)

            experiment(model, processor, inputs, bank, groups, evaluator, receipt)


def summary(groups):
    print('Qwen2.5-Omni · spoken IFEval · first divergence · terrified − neutral ×−1')
    done = len(list((OUT/'pairs').glob('*.json')))
    print(f"Fit {done}/{len(groups['fit'])} · log {OUT/'run.log'}")
    if not (OUT/'fit.json').exists():
        return
    receipt = digest(OUT/'protocol.json')
    print(f"{scoring.read(OUT/'fit.json')['pairs']} divergent pairs. Unadjusted paired tests.")
    for phase in ('dev', 'test'):
        folder = OUT/'neutral'/phase
        if phase == 'test' and (folder.parent/'selection.json').is_file():
            print(f"Frozen dev winner L{scoring.read(folder.parent/'selection.json')['layer']:02d}")
        if (folder/'settings.json').is_file():
            phase_results(folder, receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'run', 'summary'))
    args = parser.parse_args()
    bank, groups, hashes = plan()
    if args.action == 'summary':
        summary(groups)
    else:
        print('126 fit · 28 layers × 128 dev · 1 layer × 254 test · 3,838 edits')
        paths = verified_clips(groups, hashes)
        if args.action == 'run':
            run(bank, groups, paths)
