"""Paired spoken IFEval scoring and layer selection for the Qwen reverse sweeps."""
import json
from statistics import mean

from .scoring import paired, paired_mean
from .utils import digest


def read(path):
    return json.loads(path.read_text())


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        raise ValueError('Unmatched token lengths without a differing prediction')
    return None


def results(folder, rows, fit_file):
    settings = read(folder/'settings.json')
    start, ids = settings['start'], settings['ids']
    if settings['fit'] != digest(fit_file):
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
                    stats = paired(pairs)
                    stats['p'] = stats['mcnemar_exact_p']
                else:
                    pairs = [(mean(a), mean(b)) for a, b in pairs]
                    stats = paired_mean([b-a for a, b in pairs])
                stats.update(n=len(pairs), before=mean(a for a, _ in pairs), after=mean(b for _, b in pairs))
                metrics[mode+'_'+key] = stats
        data[layer] = metrics
    return data


def select(data, n, layers):
    if set(data) != set(layers) or any(m['n'] != n for d in data.values() for m in d.values()):
        raise ValueError('Selection requires the complete dev sweep')
    return max(layers, key=lambda i: (data[i]['strict_prompt']['steered_correct'],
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
