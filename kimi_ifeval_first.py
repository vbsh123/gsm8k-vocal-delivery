"""Kimi spoken IFEval 2k. Angry-minus-neutral L12 fits, neutral-only development edits."""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

import kimi_ifeval_aligned_fit as fit
import kimi_ifeval_2k_layers_x2 as old
from run_queues import kimi_phi_space as space
from run_queues.kimi_x2_after_qwen import KIMI_PYTHON, OUT as HANDOFF, SCORER
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT/'outputs/kimi-spoken-ifeval-2k-angry-first'
LAYER = 12
ARMS = {f'{label}-x{strength}': (mode, strength)
        for label, mode in [('first', 'first'), ('divergence-first', 'divergence'), ('position-1to5', 'positions')]
        for strength in (1, 1.5, 2)}
ARMS['aligned-first-x2'] = ('aligned', 2)
BASELINE = ('aligned', LAYER, 2)
REFERENCES = {'aligned-five-x1': (old.BASE/'dev', ('aligned', LAYER, 1)),
              'aligned-five-x2': (old.OUT/'screen', BASELINE)}


def prepare(check_audio=False):
    source = digest(old.BASE/'protocol.json')
    splits, controls = fit.prepare(fit.SOURCE, old.BASE, fit.ALL_LAYERS)
    frozen = digest(old.BASE/'vectors.pt')
    screen = fit.read(old.OUT/'protocol.json')
    if (screen['base_protocol'] != source or screen['vectors'] != frozen or screen['dev'] != splits['dev']
            or screen['budget'] != 2048 or screen['target'] != 'angry' or screen['start'] != 'neutral'
            or screen['positions'] != list(fit.POSITIONS) or list(BASELINE) not in screen['arms']):
        raise ValueError('Different reference screen')
    if check_audio:
        for q in splits['fit'] + splits['dev']:
            fit.checked_input(fit.SOURCE, controls[q, 'neutral'])
            if q in splits['fit']:
                fit.checked_input(fit.SOURCE, controls[q, 'angry'])
                if not (old.BASE/'pairs'/f'{q}.pt').is_file():
                    raise ValueError(f'Missing archived fit pair {q}')
    freeze(OUT/'protocol.json', dict(version=1, source=source, vectors=frozen, layer=LAYER,
           budget=2048, fit=splits['fit'], dev=splits['dev'], target='angry', start='neutral',
           arms={name:list(setting) for name,setting in ARMS.items()}))
    return splits, controls, digest(OUT/'protocol.json')


def collect(model, sampler, neutral, angry, archived):
    """Compare native predictions at every shared prefix, including the first and EOS."""
    import torch
    # Extend identical prefixes only. Never infer a token boundary from decoded text.
    for cap in (17, 64, 256, 2048):
        with patch.object(model, 'budget', cap):
            n = fit.trace(model, sampler, neutral, layers=(LAYER,), positions=range(cap))
            a = fit.trace(model, sampler, angry, layers=(LAYER,), positions=range(cap), forced=n['ids'])
        pooled, indices = fit.aligned_difference(n, a, (LAYER,))
        if indices != archived['positions'] or not torch.equal(pooled[0].cpu(), archived['aligned'][LAYER]):
            raise ValueError('Early matched-prefix states differ from archived L12 fit')
        first = next((i for i, pair in enumerate(zip(n['ids'], a['ids'], strict=True))
                      if pair[0] != pair[1]), None)
        if first is not None or len(n['ids']) < cap or cap == 2048:
            break

    def difference(i):
        return (a['snapshots'][LAYER, i] - n['snapshots'][LAYER, i]).cpu()

    return dict(early=torch.stack([difference(i) for i in range(min(5, len(n['ids'])))]),
                prediction=None if first is None else first+1,
                divergence=None if first is None else difference(first))


def average(pairs):
    import torch
    columns = [[p['early'][i] for p in pairs if i < len(p['early'])] for i in range(5)]
    divergent = [p['divergence'] for p in pairs if p['prediction'] is not None]
    if not divergent or not all(columns):
        raise ValueError('Insufficient fitting predictions')
    def avg(rows):
        return torch.stack(rows).double().mean(0).float()
    return torch.stack([avg(col) for col in columns]), avg(divergent)


def directions(model, sampler, ids, controls, receipt):
    import torch
    pairs = []
    for j, q in enumerate(ids, 1):
        path = OUT/'pairs'/f'{q}.pt'
        if not path.exists():
            archived = torch.load(old.BASE/'pairs'/f'{q}.pt', map_location='cpu', weights_only=True)
            if archived['q'] != q:
                raise ValueError(f'Wrong archived pair for {q}')
            data = collect(model, sampler, fit.checked_input(fit.SOURCE, controls[q,'neutral']),
                           fit.checked_input(fit.SOURCE, controls[q,'angry']), archived)
            fit.save_tensor(path, dict(q=q, protocol=receipt, **data))
        p = torch.load(path, map_location='cpu', weights_only=True)
        pos, d, e = p['prediction'], p['divergence'], p['early']
        if ((p['q'], p['protocol']) != (q, receipt) or e.ndim != 2 or e.shape[1] != 3584
                or not 1 <= len(e) <= 5 or not e.isfinite().all() or (pos is None) != (d is None)
                or (d is not None and (not 1 <= pos <= 2048 or d.shape != (3584,) or not d.isfinite().all()))):
            raise ValueError(f'Invalid fitting pair {path}')
        pairs.append(p)
        if j % 10 == 0:
            print(f'Fit {j}/{len(ids)}', flush=True)
    early, divergence = average(pairs)
    aligned = torch.load(old.BASE/'vectors.pt', map_location='cpu', weights_only=True)['aligned'][LAYER].clone()
    vectors = dict(first=early[:1], positions=early, divergence=divergence[None], aligned=aligned[None])
    path = OUT/'vectors.pt'
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['protocol'] != receipt or any(not torch.equal(saved['vectors'][k], v) for k,v in vectors.items()):
            raise ValueError('Frozen vectors changed')
    else:
        fit.save_tensor(path, dict(protocol=receipt, vectors=vectors))
    pred = [p['prediction'] for p in pairs]
    stats = dict(first=pred.count(1), by_five=sum(i is not None and i <= 5 for i in pred),
                 divergent=len(ids)-pred.count(None), total=len(ids),
                 counts=[sum(len(p['early']) > i for p in pairs) for i in range(5)],
                 first_cosines={k:torch.nn.functional.cosine_similarity(v, early[:1], dim=1).tolist()
                                for k,v in vectors.items()})
    write_json(OUT/'fit.json', stats)
    print(stats, flush=True)
    return vectors


@contextmanager
def edit(layer, vectors, strength):
    index = 0

    def hook(module, args, outputs):
        nonlocal index
        i = index
        index += 1
        if i < len(vectors):
            h = outputs[0].clone()
            h[:, -1] += strength * vectors[i].to(h)
            return (h, *outputs[1:])

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def answer(q, arm, receipt):
    path = OUT/'answers'/arm/f'{q}.json'
    if not path.exists():
        return None
    row = fit.read(path)
    if (row['protocol'], row['q'], row['arm']) != (receipt, q, arm) or not isinstance(row['response'], str):
        raise ValueError(f'Wrong answer {path}')
    return row


def evaluate(model, sampler, ids, controls, receipt, vectors):
    for j, q in enumerate(ids, 1):
        neutral = controls[q, 'neutral']
        inputs = fit.checked_input(fit.SOURCE, neutral)
        for name in ('neutral', *ARMS):
            if answer(q, name, receipt) is not None:
                continue
            context = nullcontext()
            if name in ARMS:
                mode, strength = ARMS[name]
                context = edit(model.layers[LAYER], vectors[mode], strength)
            with context:
                trace = fit.trace(model, sampler, inputs)
            if name == 'neutral' and trace['answer'] != neutral['response']:
                raise ValueError(f'Neutral replay differs from the 2k reference on {q}')
            write_json(OUT/'answers'/name/f'{q}.json', dict(protocol=receipt, q=q, arm=name,
                       response=trace['answer'], first_token=trace['ids'][0]))
        print(f'Dev {j}/{len(ids)}', flush=True)


def generate():
    import torch
    splits, controls, receipt = prepare()
    with gpu(), torch.inference_mode():
        model = fit.Kimi(2048)
        from kimia_infer.utils.sampler import KimiASampler
        if model.settings != fit.read(fit.SOURCE/'model.json'):
            raise ValueError('Different decoder settings')
        vectors = directions(model, KimiASampler, splits['fit'], controls, receipt)
        evaluate(model, KimiASampler, splits['dev'], controls, receipt, vectors)


def summary(final=False):
    print(f"Fit {len(list((OUT/'pairs').glob('*.pt')))}/190 pairs.")
    if (OUT/'fit.json').is_file():
        f = fit.read(OUT/'fit.json')
        print(f"First difference at token 1: {f['first']}, by token 5: {f['by_five']}, "
              f"anywhere: {f['divergent']}/{f['total']}.")
        for k, vals in f['first_cosines'].items():
            print(f"  Cosine of first-token fit with {k}: " + ' '.join(f'{v:.3f}' for v in vals))
    if not (OUT/'protocol.json').is_file() and not final:
        return
    splits, controls, receipt = prepare()
    ids = splits['dev']
    answers = {(q,a):answer(q,a,receipt) for q in ids for a in ('neutral', *ARMS)}
    common = [q for q in ids if all(answers[q,a] for a in ('neutral', *ARMS))]
    count = sum(answers[q,a] is not None for q in ids for a in ARMS)
    print(f'{count}/{len(ids)*len(ARMS)} edits. {len(common)}/{len(ids)} fully matched dev prompts.')
    if final and common != ids:
        raise RuntimeError('Incomplete Kimi development answers')
    if not common:
        return
    bank = fit.read(fit.SOURCE/'plan.json')['bank']
    reference = {name:dict(old.answers(folder, arm, common)) for name,(folder,arm) in REFERENCES.items()}
    arms = [*REFERENCES, *ARMS]
    rows = [dict(question_id=q, response=reference[a][q] if a in reference else answers[q,a]['response'])
            for a in arms for q in common]
    scores = iter(fit.ifeval.score(fit.SOURCE/'release', bank, rows))
    metrics = {(a,q):next(scores) for a in arms for q in common}
    results = {}
    for metric in ('strict_prompt', 'loose_prompt'):
        b = [controls[q,'neutral']['metrics'][metric] for q in common]
        angry = [controls[q,'angry']['metrics'][metric] for q in common]
        print(f'{metric}: neutral {sum(b)}, angry {sum(angry)} of {len(common)}. Unadjusted dev comparisons.')
        for a in arms:
            y = [metrics[a,q][metric] for q in common]
            stats = fit.paired(list(zip(b, y)))
            for ref in REFERENCES:
                stats[f'vs_{ref}'] = fit.paired([(metrics[ref,q][metric],v) for q,v in zip(common,y)])
            stats['angry_only'] = sum(g and not x for x,g in zip(b,angry))
            stats['recovered'] = sum(t and g and not x for x,g,t in zip(b,angry,y))
            changed = ''
            if a in ARMS:
                stats['changed_first'] = sum(answers[q,a]['first_token'] != answers[q,'neutral']['first_token']
                                             for q in common)
                changed = f", first token changed {stats['changed_first']}"
            lo, hi = stats['ci95_gain_pp']
            print(f"  {a}: {sum(y)} ({stats['gain_pp']:+.2f} pp), {stats['wins']} rescued / "
                  f"{stats['losses']} broken, angry-only {stats['recovered']}/{stats['angry_only']}, "
                  f"95% CI [{lo:+.2f}, {hi:+.2f}] pp, p={stats['mcnemar_exact_p']:.4g}{changed}")
            results.setdefault(a, {})[metric] = stats
    if final:
        write_json(OUT/'paired.json', dict(protocol=receipt, results=results))


def worker(release):
    from phi4_spoken_if import MODEL, SPOKEN_OUT
    from phi4_livebench import OUT as live
    for previous in (SPOKEN_OUT, ROOT/'outputs/phi4-flipped-native-1024', live):
        print(f'Waiting for {previous.name} if active.', flush=True)
        with lock(previous/'worker.lock', wait=True):
            pass
    with lock(HANDOFF/'queue.lock', wait=True):
        splits, _, receipt = prepare(check_audio=True)
        for folder, arm in REFERENCES.values():
            old.answers(folder, arm, splits['dev'])
        if any(answer(q,a,receipt) is None for q in splits['dev'] for a in ('neutral', *ARMS)):
            os.environ.update(HF_HOME=str(space.HUB.parent), HF_HUB_CACHE=str(space.HUB),
                              HUGGINGFACE_HUB_CACHE=str(space.HUB), HF_HUB_DISABLE_XET='1',
                              HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0')
            os.environ.pop('TRANSFORMERS_CACHE', None)
            needed = space.space_needed(space.HUB.parent, installed=True)
            with gpu():
                if release and shutil.disk_usage(ROOT).free < needed:
                    print('Releasing verified Phi checkpoint weights as needed for Kimi.', flush=True)
                    space.reclaim_weights(MODEL['model'], needed, revision=MODEL['revision'])
                if shutil.disk_usage(ROOT).free < needed:
                    raise RuntimeError(f'Need {needed/space.GIB:.2f} GiB free for Kimi. '
                                       'Free space or retry with --release-phi-weights.')
            subprocess.run([KIMI_PYTHON, '-u', __file__, 'generate'], cwd=ROOT, check=True)
        summary(final=True)


def start(release):
    if ROOT.parent != Path('/workspace') or not KIMI_PYTHON.is_file() or not SCORER.is_file():
        raise RuntimeError('Start from the Phi checkout with the Kimi and DIFFA environments installed.')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'worker.lock').open('a') as lease, (OUT/'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Already queued. Log: {log.name}')
            return
        if (OUT/'paired.json').is_file() and fit.read(OUT/'paired.json')['protocol'] == prepare()[-1]:
            print('Kimi pilot already scored.')
            return
        cmd = [SCORER, '-u', __file__, 'worker']
        if release:
            cmd.append('--release-phi-weights')
        child = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True, pass_fds=(lease.fileno(),),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued spoken Kimi IFEval L12, PID {child.pid}. Log: {log.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'worker', 'generate', 'summary'))
    parser.add_argument('--release-phi-weights', action='store_true',
                        help='After Phi exits, reclaim verified Phi weights only if Kimi needs space.')
    args = parser.parse_args()
    if args.action == 'start':
        start(args.release_phi_weights)
    elif args.action == 'worker':
        worker(args.release_phi_weights)
    elif args.action == 'generate':
        generate()
    else:
        summary()
