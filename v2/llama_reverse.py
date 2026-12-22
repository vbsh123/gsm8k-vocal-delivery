"""First divergent token and last-position reverse edits for Llama-style audio decoders."""
from contextlib import ExitStack
from hashlib import sha256

from .experiment import save_tensor
from .utils import freeze


def hidden(output):
    h = output[0] if isinstance(output, tuple) else output
    if h.ndim != 3 or h.shape[0] != 1:
        raise ValueError('Expected single-example decoder hidden states')
    return h


def first_difference(model, batches, *, budget, stops, **forward_kwargs):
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
        for step in range(1, budget+1):
            tokens, next_batches = [], []
            for side, batch in enumerate(batches):
                out = model(**batch, use_cache=True, return_dict=True, **forward_kwargs)
                token = out.logits[:, -1].argmax(-1, keepdim=True)
                tokens.append(token.item())
                next_batches.append(dict(input_ids=token, past_key_values=out.past_key_values))
            if any(n != 2*step for n in counts):
                raise ValueError('Missed a decoder capture')
            if tokens[0] != tokens[1]:
                return step, tokens, (states[1].float() - states[0].float()).cpu()
            if tokens[0] in stops:
                break
            batches = next_batches
    return None, tokens, None


def fit(model, inputs, ids, receipt, *, folder, styles, capture):
    import torch
    path = folder/'fit.pt'
    shape = (len(model.language_model.model.layers), model.config.text_config.hidden_size)
    state = dict(protocol=receipt, pairs=[], total=torch.zeros(shape, dtype=torch.float64))
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        done = [r['q'] for r in state['pairs']]
        if state['protocol'] != receipt or state['total'].shape != shape or done != ids[:len(done)]:
            raise ValueError('Incompatible divergence fit checkpoint')
    pairs = state['pairs']
    for q in ids[len(pairs):]:
        step, tokens, delta = capture(model, [inputs(q, s) for s in styles])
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


def reverse(layer, vector, generate):
    calls = 0

    def edit(module, args, output):
        nonlocal calls
        h = hidden(output).clone()
        h[:, -1] -= vector.to(h)
        calls += 1
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = layer.register_forward_hook(edit)
    try:
        answer = generate()
    finally:
        handle.remove()
    if not calls or calls != len(answer['token_ids']):
        raise ValueError('Unexpected decoder edit count')
    return answer
