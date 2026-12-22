"""Ultravox spoken IFEval development sweep. Subtract the angry direction at one decoder layer per run."""
import argparse
from pathlib import Path
import time

import ultravox_ifeval as u
from v2 import llama_reverse as steering, reverse_ifeval as scoring
from v2.scoring import instruction_score
from v2.utils import digest, freeze, gpu, lock, seed, write_json

OUT = u.OUT/'spoken-angry-reverse-dev128'
DEV = OUT/'spoken/dev'
LAYERS = tuple(range(32))
STYLES = ('neutral', 'angry')


def plan():
    bank, hashes, dev = u.plan()
    pool, test = u.split_ids(u.o.ROOT/'configs/ifeval-spoken508-split.json', bank, 'ifeval')
    fit = [q for q in pool if q not in dev]
    if (len(fit), len(dev), len(test)) != (126, 128, 254) or set(fit+dev+test) != set(bank):
        raise ValueError('Unexpected Ultravox IFEval split')
    parent = u.OUT/'protocol.json'
    if scoring.read(parent) != u.protocol(dev):
        raise ValueError('Expected the matching Ultravox natural screen')
    controls, checksums = {}, {}
    for q, style, place, clip, prompt in u.o.jobs(bank, dev, ('spoken',), styles=('neutral',)):
        path = u.OUT/place/q/'neutral.json'
        row = scoring.read(path)
        expected = dict(question_id=q, style=style, placement=place, clip=clip,
                        audio_sha256=hashes[clip], prompt=prompt)
        if row['record'] != expected or 'scores' not in row:
            raise ValueError(f'Incompatible Ultravox control at {path}')
        controls[q, style] = row
        checksums[q] = digest(path)
    clips = {clip: hashes[clip] for _, _, _, clip, _ in u.o.jobs(bank, fit, ('spoken',), styles=STYLES)}
    settings = dict(parent=digest(parent), controls=checksums, fit_clips=clips,
                    groups=dict(fit=fit, dev=dev, test=test), prompt=u.o.ifeval.INSTRUCTION,
                    placement='spoken', start='neutral', strength=-1, layers=list(LAYERS),
                    direction='angry-minus-neutral', fit='first differing greedy prediction including EOS',
                    schedule='last position for each answer prediction')
    return bank, hashes, controls, settings


def first_difference(model, batches):
    # Transformers 4.48 uses num_logits_to_keep for the Llama backbone.
    return steering.first_difference(model, batches, budget=u.BUDGET, stops=u.STOP, num_logits_to_keep=1)


def summary(controls, settings):
    print('Ultravox · spoken IFEval · angry ×−1 on neutral · unadjusted paired development tests')
    if (OUT/'protocol.json').exists() and scoring.read(OUT/'protocol.json') != settings:
        raise ValueError('Changed protocol or neutral screen answers')
    if not (DEV/'settings.json').exists():
        print('Waiting for fit. Planned 32 layers × 128 prompts = 4,096 edits.')
        return
    info = scoring.read(OUT/'fit.json')
    if info['protocol'] != digest(OUT/'protocol.json'):
        raise ValueError('Incompatible Ultravox fit')
    print(f"Fit {len(info['pairs'])} pairs · {info['divergent']} divergent")
    data = scoring.results(DEV, controls, OUT/'fit.json')
    scoring.report(DEV, data)
    if (OUT/'selection.json').exists():
        winner = scoring.read(OUT/'selection.json')['layer']
        print(f'Frozen dev winner L{winner:02d}. Stopped before test.')
    return data


def sweep(model, processor, bank, controls, settings, evaluator):
    layers = model.language_model.model.layers
    if len(layers) != len(LAYERS):
        raise ValueError('Unexpected Ultravox decoder depth')

    def inputs(q, style):
        return u.prepare(processor, settings['prompt'], u.o.AUDIO/q/f'{style}.wav').to(model.device)

    groups = settings['groups']
    vectors = steering.fit(model, inputs, groups['fit'], digest(OUT/'protocol.json'), folder=OUT,
                           styles=STYLES, capture=first_difference).to(model.device, dtype=model.dtype)
    checksum = digest(OUT/'fit.json')
    ids = groups['dev']
    freeze(DEV/'settings.json', dict(fit=checksum, start='neutral', ids=ids, layers=list(LAYERS)))
    total = len(ids)*len(layers)
    for j, q in enumerate(ids):
        pending = [i for i in LAYERS if not (DEV/f'L{i:02d}'/f'{q}.json').exists()]
        if not pending:
            continue
        batch = inputs(q, 'neutral')
        for i in pending:
            started = time.monotonic()
            answer = steering.reverse(layers[i], vectors[i], lambda: u.generate_batch(model, processor, batch))
            scores = instruction_score(bank[q], answer['response'], evaluator)
            elapsed = time.monotonic() - started
            write_json(DEV/f'L{i:02d}'/f'{q}.json', dict(q=q, start='neutral', fit=checksum, layer=i,
                       scores=scores, seconds=elapsed, **answer))
            k = j*len(layers)+i+1
            print(f'{k}/{total} ({k/total:.1%}) {q} L{i:02d} · {answer["output_tokens"]} tokens · {elapsed:.1f}s')
    data = summary(controls, settings)
    winner = scoring.select(data, len(ids), LAYERS)
    write_json(DEV/'paired.json', data)
    freeze(OUT/'selection.json', dict(layer=winner, dev=digest(DEV/'paired.json'),
                                     ranking='strict prompt, loose prompt, lower layer index'))
    print(f'Frozen dev winner L{winner:02d}. Stopped before test.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'run', 'summary'])
    parser.add_argument('--archives', type=Path, default=Path('/workspace'))
    args = parser.parse_args()
    bank, hashes, controls, settings = plan()
    if args.action == 'summary' or (OUT/'selection.json').exists():
        summary(controls, settings)
        return
    groups = settings['groups']
    for ids, styles in [(groups['fit'], STYLES), (groups['dev'], ('neutral',))]:
        u.o.stage_audio(bank, hashes, ids, args.archives, ('spoken',), styles=styles)
        u.o.check_audio(bank, hashes, ids, ('spoken',), styles=styles)
    u.o.ifeval.release(u.o.CACHE)
    evaluator = u.o.ifeval.official_scorer(u.o.CACHE)
    for (q, _), row in controls.items():
        if instruction_score(bank[q], row['response'], evaluator) != row['scores']:
            raise ValueError(f'Neutral score mismatch at {q}')
    print('126 fit · 128 verified neutral controls · 254 test reserved · 4,096 edits.')
    if args.action == 'check':
        return
    import torch
    with lock(OUT/'worker.lock'):
        freeze(OUT/'protocol.json', settings)
        torch.set_num_threads(min(4, torch.get_num_threads()))
        paths = u.checkpoint()
        print('Waiting for the shared GPU lock and an idle GPU.')
        with gpu():
            seed()
            model, processor = u.load(*paths)
            with torch.inference_mode():
                sweep(model, processor, bank, controls, settings, evaluator)


if __name__ == '__main__':
    main()
