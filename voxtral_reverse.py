"""Voxtral Mini 3B written IFEval. Subtract angry-minus-neutral at one decoder layer at a time."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import random

import voxtral_screen as v
from v2 import reverse_ifeval as scoring
from v2.experiment import save_tensor
from v2.scoring import instruction_score
from v2.utils import digest, freeze, gpu, lock, write_json

OUT = v.OUT/'written-reverse-dev128'
DEV = OUT/'written/dev'
LAYERS = tuple(range(30))


def plan():
    banks, jobs, parent = v.plan()
    bank = banks['ifeval']
    original = scoring.read(v.OUT/'protocol.json')['splits']['ifeval']
    extra = random.Random(42).sample(original['fit'], 64)
    groups = dict(fit=[q for q in original['fit'] if q not in extra],
                  dev=original['dev'] + extra, test=original['test'])
    if list(map(len, groups.values())) != [126, 128, 254] or set(sum(groups.values(), [])) != set(bank):
        raise ValueError('Unexpected Voxtral IFEval partition')
    carriers = {j['style']: j for j in jobs if j['task'] == 'ifeval' and j['placement'] == 'written'}
    if list(carriers) != ['neutral', 'angry']:
        raise ValueError('Expected neutral and angry written carriers')

    def job(q, style):
        return dict(carriers[style], q=q, prompt=v.ifeval.prompts(bank[q])[''])

    settings = dict(parent=parent, groups=groups, placement='written', start='neutral',
                    strength=-1, layers=list(LAYERS), direction='angry-minus-neutral',
                    fit='first differing greedy prediction including EOS',
                    schedule='last position for each answer prediction',
                    carriers=[carriers[s]['sha256'] for s in v.STYLES])
    return bank, job, settings


def hidden(output):
    h = output[0] if isinstance(output, tuple) else output
    if h.ndim != 3 or h.shape[0] != 1:
        raise ValueError('Expected single-example decoder hidden states')
    return h


def first_difference(model, batches):
    """Decode separately in lockstep. Save only the two current states per layer."""
    import torch
    layers = model.language_model.model.layers
    width = model.config.text_config.hidden_size
    states = torch.empty(2, len(layers), width, dtype=model.dtype, device=model.device)
    counts = [0] * len(layers)

    def record(i):
        def hook(module, args, output):
            states[side, i].copy_(hidden(output)[0, -1])
            counts[i] += 1
        return hook

    if len(batches) != 2 or any('attention_mask' in x and not x['attention_mask'].all() for x in batches):
        raise ValueError('Expected two unpadded inputs')
    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            stack.callback(layer.register_forward_hook(record(i)).remove)
        for step in range(1, v.BUDGET+1):
            tokens, next_batches = [], []
            for side, batch in enumerate(batches):
                out = model(**batch, use_cache=True, logits_to_keep=1, return_dict=True)
                token = out.logits[:, -1].argmax(-1, keepdim=True)
                tokens.append(token.item())
                next_batches.append(dict(input_ids=token, past_key_values=out.past_key_values))
            if any(n != 2*step for n in counts):
                raise ValueError('Missed a decoder capture')
            if tokens[0] != tokens[1]:
                return step, tokens, (states[1].float() - states[0].float()).cpu()
            if tokens[0] == 2:
                break
            batches = next_batches
    return None, tokens, None


def fit(model, inputs, ids, receipt, *, folder=None):
    import torch
    folder = OUT if folder is None else folder
    path = folder/'fit.pt'
    shape = (len(LAYERS), model.config.text_config.hidden_size)
    state = dict(protocol=receipt, pairs=[], total=torch.zeros(shape, dtype=torch.float64))
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        done = [r['q'] for r in state['pairs']]
        if state['protocol'] != receipt or state['total'].shape != shape or done != ids[:len(done)]:
            raise ValueError('Incompatible Voxtral fit checkpoint')
    pairs = state['pairs']
    for q in ids[len(pairs):]:
        step, tokens, delta = first_difference(model, [inputs(q, s) for s in v.STYLES])
        if delta is not None:
            if not delta.isfinite().all():
                raise ValueError(f'Non-finite difference at {q}')
            state['total'] += delta.double()
        pairs.append(dict(q=q, step=step, tokens=tokens))
        save_tensor(path, state)
        print(f'Fit {len(pairs)}/{len(ids)} · {q} · first disagreement {step}')
    count = sum(r['step'] is not None for r in pairs)
    if not count:
        raise ValueError('No divergent fit pairs')
    vectors = (state['total']/count).float()
    if not vectors.isfinite().all() or not vectors.norm(dim=-1).all():
        raise ValueError('Invalid steering directions')
    freeze(folder/'fit.json', dict(protocol=receipt, pairs=pairs, divergent=count,
                                norms=vectors.norm(dim=-1).tolist(),
                                sha256=sha256(vectors.numpy().tobytes()).hexdigest()))
    return vectors


def reverse(model, processor, batch, layer, vector):
    calls = 0

    def edit(module, args, output):
        nonlocal calls
        h = hidden(output).clone()
        h[:, -1] -= vector.to(h)
        calls += 1
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = layer.register_forward_hook(edit)
    try:
        answer = v.generate_batch(model, processor, batch)
    finally:
        handle.remove()
    if not calls or calls != len(answer['token_ids']):
        raise ValueError('Unexpected Voxtral edit count')
    return answer


def control(q, receipt):
    path = OUT/'controls'/f'{q}.json'
    if path.exists():
        row = scoring.read(path)
        if (row['q'], row['protocol'], row['start']) != (q, receipt, 'neutral'):
            raise ValueError(f'Incompatible control at {path}')
        return row


def summary():
    print('Voxtral Mini 3B · written IFEval · neutral − (angry − neutral) · unadjusted development tests')
    if not (DEV/'settings.json').exists():
        print('Waiting for fit. Planned 30 layers × 128 prompts = 3,840 edits.')
        return
    receipt = digest(OUT/'protocol.json')
    info = scoring.read(OUT/'fit.json')
    if info['protocol'] != receipt:
        raise ValueError('Mismatched fit protocol')
    print(f"Fit {len(info['pairs'])} pairs · {info['divergent']} divergent")
    rows = {(q, 'neutral'): control(q, receipt) for q in scoring.read(DEV/'settings.json')['ids']}
    data = scoring.results(DEV, rows, OUT/'fit.json')
    scoring.report(DEV, data)
    if (OUT/'selection.json').exists():
        winner = scoring.read(OUT/'selection.json')['layer']
        print(f'Frozen dev winner L{winner:02d}. Stopped before test.')
    return data


def sweep(model, processor, bank, job, settings, evaluator):
    layers = model.language_model.model.layers
    if len(layers) != len(LAYERS):
        raise ValueError('Unexpected Voxtral decoder depth')
    receipt = digest(OUT/'protocol.json')
    groups = settings['groups']

    def inputs(q, style):
        return v.inputs(processor, job(q, style)).to(model.device, dtype=model.dtype)

    vectors = fit(model, inputs, groups['fit'], receipt).to(model.device, dtype=model.dtype)
    checksum = digest(OUT/'fit.json')
    ids = groups['dev']
    freeze(DEV/'settings.json', dict(fit=checksum, start='neutral', ids=ids, layers=list(LAYERS)))
    for j, q in enumerate(ids, 1):
        pending = [i for i in LAYERS if not (DEV/f'L{i:02d}'/f'{q}.json').exists()]
        base = control(q, receipt)
        if base and not pending:
            continue
        batch = inputs(q, 'neutral')

        def scored(answer):
            scores = instruction_score(bank[q], answer['response'], evaluator)
            return dict(q=q, start='neutral', scores=scores, **answer)

        if not base:
            saved = v.saved(job(q, 'neutral'), settings['parent'])
            answer = saved or v.generate_batch(model, processor, batch)
            write_json(OUT/'controls'/f'{q}.json', dict(scored(answer), protocol=receipt, reused=bool(saved)))
        for i in pending:
            answer = reverse(model, processor, batch, layers[i], vectors[i])
            write_json(DEV/f'L{i:02d}'/f'{q}.json', dict(fit=checksum, layer=i, **scored(answer)))
            k = (j-1)*len(layers)+i+1
            print(f'{k}/{len(ids)*len(layers)} · {q} L{i:02d} · {answer["output_tokens"]} tokens')
    data = summary()
    winner = scoring.select(data, len(ids), LAYERS)
    write_json(DEV/'paired.json', data)
    freeze(OUT/'selection.json', dict(layer=winner, dev=digest(DEV/'paired.json'),
                                      ranking='strict prompt, loose prompt, lower layer index'))
    print(f'Frozen dev winner L{winner:02d}. Stopped before test.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'run', 'summary'])
    action = parser.parse_args().action
    if action == 'summary' or (OUT/'selection.json').exists():
        summary()
        return
    bank, job, settings = plan()
    ids = settings['groups']['dev']
    for style in v.STYLES:
        carrier = job(ids[0], style)
        if digest(v.omni.AUDIO/carrier['clip']) != carrier['sha256']:
            raise ValueError(f'Wrong {style} WAV for the written task')
    reused = sum(v.saved(job(q, 'neutral'), settings['parent']) is not None for q in ids)
    print(f'126 fit, 128 dev, 254 test reserved. Reusing {reused}/128 controls. 3,840 edits.')
    cache = v.cache('ifeval')
    v.ifeval.release(cache)
    evaluator = v.ifeval.official_scorer(cache)
    instruction_score(bank[ids[0]], 'Preflight.', evaluator)
    if action == 'check':
        return
    print('Waiting for the Voxtral spoken follow-up, screen and GPU.')
    import torch
    with (lock(OUT/'worker.lock'), lock(v.OUT/'spoken-followup/launch.lock', wait=True),
          lock(v.OUT/'launch.lock', wait=True), lock(v.OUT/'worker.lock', wait=True),
          gpu(), torch.inference_mode()):
        freeze(OUT/'protocol.json', settings)
        model, processor = v.load_model()
        sweep(model, processor, bank, job, settings, evaluator)


if __name__ == '__main__':
    main()
