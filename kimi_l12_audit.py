"""Kimi spoken IFEval L12. Audit the saved fit on CPU or compare fit and edit schedules on dev."""
import argparse
from contextlib import contextmanager, nullcontext
import os

from kimi_ifeval_2k_layers_x2 import BASE
import kimi_ifeval_aligned_fit as fit
from v2.kimi import steer_layer
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT/'outputs/kimi-spoken-ifeval-l12-fit-comparison-2048'
LAYER = 12
# At x2, vary only one factor at a time. Keep the additional strength on the old method.
ARMS = [('aligned-five', LAYER, 2), ('whole-five', LAYER, 2), ('aligned-all', LAYER, 2),
        ('whole-all', LAYER, 1.5), ('whole-all', LAYER, 2)]


def geometry(x):
    """Compare each paired difference to a direction fitted without that question."""
    import torch
    import torch.nn.functional as F
    x = x.double()
    lengths = x.norm(dim=1)
    other = x.sum(0) - x
    valid = (lengths > 0) & (other.norm(dim=1) > 0)
    cos = F.cosine_similarity(x[valid], other[valid], dim=1)
    # Randomly reverse the paired differences to estimate cancellation with no consistent sign.
    signs = torch.randint(2, (2000, len(x)), generator=torch.Generator().manual_seed(42)).double()*2 - 1
    null = ((signs @ (x @ x.T)) * signs).sum(1).clamp_min(0).sqrt() / len(x)
    return dict(norm=x.mean(0).norm().item(), average_norm=lengths.mean().item(),
                null95=torch.quantile(null, .95).item(), positive=int((cos > 0).sum()),
                valid=len(cos), median=cos.quantile(.5).item() if len(cos) else None)


def audit():
    import torch
    spec = fit.read(BASE/'protocol.json')
    ids = fit.partition(fit.read(fit.SPLIT))
    if (spec['splits'] != ids or spec['layers'] != list(fit.ALL_LAYERS)
            or spec['prefix_lengths'] != list(fit.POSITIONS)):
        raise ValueError('Unexpected Kimi 2k archive')
    vectors = torch.load(BASE/'vectors.pt', map_location='cpu', weights_only=True)
    deltas = {k: [] for k in ('aligned', 'whole')}
    for q in ids['fit']:
        pair = torch.load(BASE/'pairs'/f'{q}.pt', map_location='cpu', weights_only=True)
        if pair['q'] != q:
            raise ValueError(f'Wrong pair for {q}')
        for k in deltas:
            if pair[k].shape != (28, 3584) or not pair[k][LAYER].isfinite().all():
                raise ValueError(f'Invalid fit for {q}')
            deltas[k].append(pair[k][LAYER].clone())
    result = {}
    for k, rows in deltas.items():
        x = torch.stack(rows)
        v = x.double().mean(0).float()
        if not torch.equal(v, vectors[k][LAYER]):
            raise ValueError(f'Archive {k} vector disagrees with the {len(x)} saved pairs')
        result[k] = v
        g = geometry(x)
        print(f"{k} L12 verified from {len(x)} pairs. Norm of mean {g['norm']:.4g}, "
              f"mean norm {g['average_norm']:.4g}, random sign-flip 95th percentile {g['null95']:.4g}. "
              f"Leave-one-out cosine positive {g['positive']}/{g['valid']}, median {g['median']}.")
    a, b = result.values()
    if min(a.norm(), b.norm()) == 0:
        raise ValueError('Zero steering direction')
    print(f'Cosine between L12 directions {torch.nn.functional.cosine_similarity(a,b,dim=0):.4f}.')
    return result


def prepare():
    receipt = digest(BASE/'protocol.json')
    splits, controls = fit.prepare(fit.SOURCE, BASE, fit.ALL_LAYERS)
    freeze(OUT/'protocol.json', dict(base=receipt, vectors=digest(BASE/'vectors.pt'),
           budget=2048, start='neutral', target='angry', dev=splits['dev'],
           arms=[list(a) for a in ARMS], positions=list(fit.POSITIONS)))
    return splits['dev'], controls


def intervention(model, vectors, arm):
    method, layer, strength = arm
    name, schedule = method.split('-')
    if schedule == 'five':
        return fit.edit(model, layer, vectors[name], strength)
    if schedule == 'all':
        return steer_layer(model.layers[layer], vectors[name], strength, schedule='all')
    raise ValueError(f'Unknown schedule {schedule}')


@contextmanager
def backend():
    import torch
    from phi4_spoken_if import HANDOFF, space
    os.environ.update(HF_HOME=str(space.HUB.parent), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    with lock(OUT/'worker.lock'), lock(HANDOFF/'queue.lock', wait=True), gpu(), torch.inference_mode():
        model = fit.Kimi(2048)
        if model.settings != fit.read(fit.SOURCE/'model.json'):
            raise ValueError('Different decoder settings')
        yield model


def positions():
    """Short forced-prefix replay. No held-out examples or generation of full responses."""
    import torch
    ids, controls = fit.prepare(fit.SOURCE, BASE, fit.ALL_LAYERS)
    audit()
    samples = {i: {} for i in fit.POSITIONS}
    with backend() as model:
        from kimia_infer.utils.sampler import KimiASampler
        for n, q in enumerate(ids['fit'], 1):
            neutral = fit.checked_input(fit.SOURCE, controls[q, 'neutral'])
            angry = fit.checked_input(fit.SOURCE, controls[q, 'angry'])
            base = fit.trace(model, KimiASampler, neutral, short=True, layers=(LAYER,))
            donor = fit.trace(model, KimiASampler, angry, forced=base['ids'], layers=(LAYER,))
            pooled, indices = fit.aligned_difference(base, donor, (LAYER,))
            original = torch.load(BASE/'pairs'/f'{q}.pt', map_location='cpu', weights_only=True)
            if indices != original['positions'] or not torch.equal(pooled[0].cpu(), original['aligned'][LAYER]):
                raise ValueError(f'Prefix replay disagrees with saved pair {q}')
            for i in indices:
                samples[i][q] = (donor['snapshots'][LAYER, i] - base['snapshots'][LAYER, i]).cpu()
            if n % 10 == 0:
                print(f'Verified {n}/{len(ids["fit"])} fit pairs.', flush=True)
    # Use the same questions at every position, accounting for answers that ended early.
    keys = list(fit.POSITIONS)
    common = sorted(set.intersection(*(set(samples[i]) for i in keys)))
    if len(common) < 2:
        raise ValueError('Need at least two complete matched prefixes')
    means = []
    for i in keys:
        x = torch.stack([samples[i][q] for q in common])
        means.append(x.double().mean(0))
        g = geometry(x)
        print(f"After {i} tokens, N={len(common)}: mean direction norm {g['norm']:.4g}, "
              f"leave-one-out cosine positive {g['positive']}/{g['valid']}, median {g['median']}.")
    means = torch.stack(means)
    norm = means.norm(dim=1).mean()
    if norm == 0:
        raise ValueError('All mean shifts are zero')
    print(f'Norm of pooled vector / mean position norm {means.mean(0).norm()/norm:.3f}.')
    unit = torch.nn.functional.normalize(means, dim=1)
    print(f'Cosines by prefix length {keys}:')
    print(unit @ unit.T)


def run():
    ids, controls = prepare()
    vectors = audit()
    with backend() as model:
        for i, q in enumerate(ids, 1):
            row = controls[q, 'neutral']
            inputs = fit.checked_input(fit.SOURCE, row)
            for arm in [None, *ARMS]:
                name = fit.arm_name(arm) if arm else 'neutral'
                path = OUT/'screen'/name/f'{q}.json'
                if path.exists():
                    saved = fit.read(path)
                    if (saved['q'], saved['arm']) != (q, name):
                        raise ValueError(f'Wrong saved response {path}')
                    response = saved['response']
                else:
                    with intervention(model, vectors, arm) if arm else nullcontext():
                        response = model.generate(*inputs)['response']
                if not arm and response != row['response']:
                    raise ValueError(f'Unedited 2k replay differs from archive on {q}')
                if not path.exists():
                    write_json(path, dict(q=q, arm=name, response=response))
            print(f'{i}/{len(ids)} dev questions complete.', flush=True)


def summary():
    if not (OUT/'protocol.json').exists():
        print('L12 comparison has not started.')
        return
    ids, controls = prepare()
    common = [q for q in ids if all((OUT/'screen'/fit.arm_name(a)/f'{q}.json').is_file() for a in ARMS)]
    print(f'{len(common)}/{len(ids)} matched development questions. Exploratory, 2k.')
    if not common:
        return
    results = fit.score(OUT, fit.SOURCE, 'screen', common, controls, ARMS)
    for arm, r in results.items():
        s = r['strict_prompt']
        print(f"{arm} strict {s['baseline_correct']} -> {s['steered_correct']}, "
              f"{s['wins']} rescued / {s['losses']} broken, {s['recovered']}/{s['angry_only']} angry-only. "
              f"Loose {r['loose_prompt']['steered_correct']}/{len(common)}.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'positions', 'run', 'summary'))
    dict(audit=audit, positions=positions, run=run, summary=summary)[parser.parse_args().action]()
