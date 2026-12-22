"""Exploratory spoken IFEval reverse sweep. Preserve the original single-layer test."""
import argparse

import qwen25_l20 as follow
from qwen25_reverse import digest, freeze, gpu, ifeval, lock, qwen, scoring, seed
import qwen25_reverse as sweep

PHASE = 'exploratory-layers'


def prepare(groups, receipt):
    """Copy only the frozen winner into an independent, resumable sweep."""
    winner = follow.test_setup(groups)
    root = sweep.OUT / 'neutral'
    folder = root / PHASE
    fit = digest(sweep.OUT / 'fit.json')
    ids = groups['test']
    freeze(folder / 'settings.json', dict(fit=fit, start='neutral', ids=ids, layers=list(sweep.LAYERS)))
    for q in ids:
        if sweep.control(q, receipt) is None:
            raise ValueError(f'Missing original neutral answer for {q}')
        name = f'L{winner:02d}/{q}.json'
        row = scoring.read(root / 'test' / name)
        if (row['q'], row['start'], row['layer'], row['fit']) != (q, 'neutral', winner, fit):
            raise ValueError(f'Wrong frozen answer for {q}')
        freeze(folder / name, row)
    return folder, winner


def summary():
    folder = sweep.OUT / 'neutral' / PHASE
    print('Exploratory spoken IFEval · terrified ×−1 · unadjusted paired tests')
    if not (folder / 'settings.json').exists():
        print('No exploratory results yet.')
        return
    sweep.phase_results(folder, digest(sweep.OUT / 'protocol.json'))


def run(check=False):
    import torch
    bank, groups, hashes = sweep.plan()
    protocol = sweep.OUT / 'protocol.json'
    if scoring.read(protocol) != sweep.protocol(groups, torch.__version__):
        raise ValueError('Changed Qwen2.5 protocol')
    receipt = digest(protocol)
    folder, winner = prepare(groups, receipt)
    ids = groups['test']
    vectors = follow.load_vectors(sweep.OUT, receipt, len(groups['fit']))
    paths = sweep.verified_clips({'test': ids}, hashes)
    rows = {(q, 'neutral'): sweep.control(q, receipt) for q in ids}
    results = scoring.results(folder, rows, sweep.OUT / 'fit.json')
    pending = len(ids) * len(sweep.LAYERS) - sum(r['strict_prompt']['n'] for r in results.values())
    print(f'Reusing {len(ids)} controls and L{winner:02d} answers. {pending} edits pending.')
    if check:
        return
    if not pending:
        sweep.write_json(folder / 'paired.json', results)
        summary()
        return
    print('Waiting for the ×±2 worker to exit, then for the GPU.', flush=True)
    with lock(follow.OUT / 'x2/worker.lock', wait=True):
        print('×±2 worker lock released.')
    evaluator = ifeval.official_scorer(sweep.OUT / 'release')
    with gpu(), torch.inference_mode():
        seed()
        model, processor = qwen.load_model()
        if tuple(vectors.shape) != (len(model.thinker.model.layers), model.thinker.config.text_config.hidden_size):
            raise ValueError('Decoder dimensions differ from fitted vectors')
        prompt = processor.apply_chat_template(qwen.conversation(ifeval.INSTRUCTION),
                                               tokenize=False, add_generation_prompt=True)

        def inputs(q, style):
            return qwen.prepare_inputs(model, processor, paths[q, style], prompt)

        sweep.sweep(model, processor, inputs, bank, evaluator, vectors.to(model.device),
                    receipt, PHASE, ids, sweep.LAYERS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['layers', 'layers-check', 'layers-summary'])
    action = parser.parse_args().action
    if action == 'layers-summary':
        summary()
    else:
        run(check=action == 'layers-check')
