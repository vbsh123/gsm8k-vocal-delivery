"""Written PBIF ×−1 with a PBIF direction at the frozen Voxtral IFEval layer."""
import argparse
from statistics import mean

import voxtral_reverse as r
import voxtral_screen as v
from v2.reverse_ifeval import read, select
from v2.utils import digest, freeze, gpu, lock, write_json

OUT = r.OUT/'pbif'


def winner():
    selection = r.OUT/'selection.json'
    if not selection.is_file():
        raise ValueError('Finish the written IFEval sweep before starting PBIF.')
    settings = r.plan()[2]
    if read(r.OUT/'protocol.json') != settings:
        raise ValueError('Incompatible IFEval protocol')
    path = r.DEV/'paired.json'
    scores = {int(k): values for k, values in read(path).items()}
    layer = select(scores, len(settings['groups']['dev']), r.LAYERS)
    saved = read(selection)
    if saved['dev'] != digest(path) or saved['layer'] != layer:
        raise ValueError('IFEval winner disagrees with development results')
    return layer


def plan():
    layer = winner()
    banks, jobs, parent = v.plan()
    bank = banks['pbif']
    fit, test = v.examples.split_ids(v.OUT/'pbif/split.json', bank, 'pbif')
    if len(fit) != 99 or len(test) != 99:
        raise ValueError('Unexpected PBIF split')
    carriers = {j['style']: j for j in jobs if j['task'] == 'pbif' and j['placement'] == 'written'}

    def job(key, style):
        q, order = key.split('/')
        return dict(carriers[style], q=q, order=order, prompt=v.pbif.prompts(bank[q])[order])

    def keys(ids):
        return [f'{q}/{order}' for q in ids for order in v.pbif.ORDERS]

    settings = dict(parent=parent, selection=digest(r.OUT/'selection.json'), layer=layer,
                    placement='written', direction='angry-minus-neutral', strength=-1,
                    fit=keys(fit), test=keys(test), benchmark='pbif',
                    extraction='first differing greedy prediction including EOS',
                    schedule='last position for each answer prediction')
    return bank, job, settings


def path(key, arm):
    return OUT/'answers'/key/(arm+'.json')


def saved(key, arm, checksum):
    file = path(key, arm)
    if file.exists():
        row = read(file)
        if (row['fit'], row['key'], row['arm']) != (checksum, key, arm):
            raise ValueError(f'Incompatible PBIF answer at {file}')
        return row


def summary(final=False):
    if not (OUT/'fit.json').is_file():
        print('Written PBIF · waiting for the PBIF fit.')
        return
    spec = read(OUT/'protocol.json')
    info = read(OUT/'fit.json')
    if info['protocol'] != digest(OUT/'protocol.json') or spec['selection'] != digest(r.OUT/'selection.json'):
        raise ValueError('Changed PBIF protocol or IFEval layer selection')
    checksum = digest(OUT/'fit.json')
    pairs = {o: [] for o in v.pbif.ORDERS}
    for key in spec['test']:
        base = saved(key, 'neutral', checksum)
        edit = saved(key, 'reverse', checksum)
        if base and edit:
            pairs[key.split('/')[1]].append((base['scores'], edit['scores']))
    done = sum(map(len, pairs.values()))
    total = len(spec['test'])
    print(f"Written PBIF · L{spec['layer']:02d} ×−1 · {info['divergent']} divergent pairs · "
          f"{done}/{total} edits ({done/total:.1%}) · unadjusted paired tests")
    results = {}
    for order, rows in pairs.items():
        if not rows:
            continue
        for metric in ('constraints', 'all_seven'):
            values = [(a[metric], b[metric]) for a, b in rows]
            before, after = map(mean, zip(*values))
            stats = (v.paired(values) if metric == 'all_seven'
                     else v.paired_mean([b-a for a, b in values]))
            p = stats.get('mcnemar_exact_p', stats.get('p'))
            pv = 'n/a' if p is None else f'{p:.4g}'
            print(f"  {order} {metric} N={len(rows)} {before:.2%} → {after:.2%} "
                  f"({stats['gain_pp']:+.2f} pp) p={pv}")
            results[f'{order} {metric}'] = dict(n=len(rows), before=before, after=after, **stats)
    if final:
        if done != total:
            raise ValueError('Incomplete held-out PBIF run')
        write_json(OUT/'paired.json', dict(fit=checksum, results=results))


def evaluate(model, processor, bank, job, settings):
    layers = model.language_model.model.layers
    if len(layers) != len(r.LAYERS):
        raise ValueError('Unexpected Voxtral decoder depth')

    def inputs(key, style):
        return v.inputs(processor, job(key, style)).to(model.device, dtype=model.dtype)

    vectors = r.fit(model, inputs, settings['fit'], digest(OUT/'protocol.json'), folder=OUT)
    i = settings['layer']
    vector = vectors[i].to(model.device, dtype=model.dtype)
    checksum = digest(OUT/'fit.json')
    for j, key in enumerate(settings['test'], 1):
        batch = None
        for arm in ('neutral', 'reverse'):
            if saved(key, arm, checksum):
                continue
            if batch is None:
                batch = inputs(key, 'neutral')
            answer = (v.generate_batch(model, processor, batch) if arm == 'neutral'
                      else r.reverse(model, processor, batch, layers[i], vector))
            q = key.split('/')[0]
            scores, = v.pbif.score(v.cache('pbif'), bank, [dict(question_id=q, response=answer['response'])])
            write_json(path(key, arm), dict(fit=checksum, key=key, arm=arm, scores=scores, **answer))
            print(f"{j}/{len(settings['test'])} {key} {arm} · {answer['output_tokens']} tokens")
    summary(final=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'run', 'summary'])
    action = parser.parse_args().action
    if action == 'summary':
        summary()
        return
    bank, job, settings = plan()
    print(f"Frozen IFEval L{settings['layer']:02d} · written PBIF ×−1 · 99 fit and 99 held out, both orders.")
    if (OUT/'paired.json').is_file():
        summary(final=True)
        return
    for style in v.STYLES:
        carrier = job(settings['fit'][0], style)
        if digest(v.omni.AUDIO/carrier['clip']) != carrier['sha256']:
            raise ValueError(f'Wrong {style} carrier')
    v.pbif.score(v.cache('pbif'), bank, [dict(question_id=settings['fit'][0].split('/')[0],
                                            response='Preflight.')])
    if action == 'check':
        return
    import torch
    with lock(OUT/'worker.lock'), gpu(), torch.inference_mode():
        freeze(OUT/'protocol.json', settings)
        evaluate(*v.load_model(), bank, job, settings)


if __name__ == '__main__':
    main()
