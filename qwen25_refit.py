"""Exploratory Qwen2.5-Omni, 254 fit / 254 evaluation, spoken IFEval ×−1."""
import argparse
from hashlib import sha256

import qwen25_l20 as follow
import qwen25_reverse as base
from run_queues.qwen25_priority import pause_old_sweeps
from v2.reverse_ifeval import read
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, seed

OUT = ROOT / 'outputs/qwen25-spoken-ifeval-1024-reverse-fit254'


def clips(groups, hashes, archives):
    # The first 126 are already in the accumulated fit. Only the extra 128 need both styles.
    needed = {'fit': groups['dev'], 'test': groups['test']}
    try:
        return base.verified_clips(needed, hashes, extra_audio=OUT/'audio')
    except ValueError:
        from omni_ifeval import recordings
        wanted = {hashes[q, style]: OUT/'audio'/q/(style+'.wav')
                  for q in groups['dev'] for style in base.STYLES}
        for path in archives.glob('jenny-terrified-math-ifeval*.zip'):
            for audio in recordings(path):
                target = wanted.pop(sha256(audio).hexdigest(), None)
                if target is not None:
                    atomic_bytes(target, audio)
        return base.verified_clips(needed, hashes, extra_audio=OUT/'audio')


def prepare(groups):
    import torch
    parent = base.OUT/'protocol.json'
    if read(parent) != base.protocol(groups, torch.__version__):
        raise ValueError('Original model, split or generation settings changed')
    original = digest(parent)
    fit = groups['fit'] + groups['dev']
    test = groups['test']
    if len(fit) != 254 or len(test) != 254 or len(set(fit + test)) != 508:
        raise ValueError('Expected 254 fit and 254 disjoint evaluation prompts')
    controls = {}
    for q in test:
        if base.control(q, original) is None:
            raise ValueError(f'Missing original neutral answer for {q}')
        controls[q] = digest(base.OUT/'neutral/controls'/f'{q}.json')

    # Validate the old normalized vector hash, then carry forward the float64 sum
    # and first-divergence steps. Each divergent prompt still has equal weight.
    follow.load_vectors(base.OUT, original, len(groups['fit']))
    spec = base.protocol(dict(fit=fit, test=test), torch.__version__)
    spec.update(parent=original, initial_fit=digest(base.OUT/'fit.json'), controls=controls)
    freeze(OUT/'protocol.json', spec)
    receipt = digest(OUT/'protocol.json')
    checkpoint = OUT/'fit.pt'
    prior = torch.load(base.OUT/'fit.pt', map_location='cpu', weights_only=True)
    if not checkpoint.exists():
        if (OUT/'fit.json').exists():
            raise ValueError('Missing completed refit checkpoint')
        base.save_tensor(checkpoint, dict(prior, receipt=receipt))
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    n = len(state['steps'])
    if (state['receipt'] != receipt or n > len(fit) or state['steps'][:len(groups['fit'])] != prior['steps']
            or state['total'].shape != prior['total'].shape or state['total'].dtype != torch.float64
            or not state['total'].isfinite().all()):
        raise ValueError('Incompatible refit checkpoint')
    if (OUT/'fit.json').exists():
        follow.load_vectors(OUT, receipt, len(fit))
    print(f'Fit {n}/254 · {sum(s is not None for s in state["steps"])} divergent pairs so far. '
          f'Reusing 254 neutral answers. 28 layers × 254 prompts = 7112 edits.')
    return original, receipt, fit


def summary():
    print('Qwen2.5 spoken IFEval · terrified ×−1 · exploratory · unadjusted tests')
    if not (OUT/'protocol.json').exists():
        print('Refit has not started.')
        return
    spec = read(OUT/'protocol.json')
    if not (OUT/'fit.json').exists():
        print(f"Fit {126 + len(list((OUT/'pairs').glob('*.json')))}/254 including 126 reused.")
        return
    print(f"Fit 254/254 · {read(OUT/'fit.json')['pairs']} divergent pairs")
    folder = OUT/'neutral/test'
    if (folder/'settings.json').exists():
        base.phase_results(folder, spec['parent'], out=OUT)


def run(action):
    import torch
    bank, groups, hashes = base.plan()
    original, receipt, fit = prepare(groups)
    if (OUT/'neutral/test/paired.json').exists():
        summary()
        return
    paths = clips(groups, hashes, ROOT.parent)
    evaluator = base.ifeval.official_scorer(base.OUT/'release')
    if action == 'refit-check':
        return
    if action == 'refit-prepare':
        pause_old_sweeps(base.OUT/'neutral/exploratory-layers', follow.OUT/'x2')
        return
    print('Waiting for GPU.')
    with gpu(), torch.inference_mode():
        seed()
        model, processor = base.qwen.load_model()
        if len(model.thinker.model.layers) != len(base.LAYERS):
            raise ValueError('Unexpected decoder depth')
        prompt = processor.apply_chat_template(base.qwen.conversation(base.ifeval.INSTRUCTION),
                                               tokenize=False, add_generation_prompt=True)

        def inputs(q, style):
            return base.qwen.prepare_inputs(model, processor, paths[q, style], prompt)

        vectors = base.fit(model, processor, inputs, fit, receipt, out=OUT).to(model.device)
        base.sweep(model, processor, inputs, bank, evaluator, vectors, original,
                   'test', groups['test'], base.LAYERS, out=OUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['refit', 'refit-check', 'refit-prepare', 'refit-summary'])
    args = parser.parse_args()
    if args.action == 'refit-summary':
        summary()
    else:
        run(args.action)
