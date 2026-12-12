"""Spoken Kimi 1k IFEval. Try frozen angry L02 and L02 + L12 if L12 alone fails."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import os
import subprocess

import kimi_spoken_l12 as full
from kimi_spoken_l12 import aligned, ifeval, screens, short
from v2.experiment import row_id
from v2.scoring import paired
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / 'outputs/kimi-spoken-ifeval-1k-angry-l02-l12'
BASE = full.output_root(1024) / 'ifeval'
SOURCE = full.RUNS / 'ifeval'
ARMS = {'L02-x2': [[2, 2]], 'L02+L12-x1': [[2, 1], [12, 1]], 'L02+L12-x2': [[2, 2], [12, 2]]}
read = aligned.read


def overlap():
    """Compare pilot rescues against actual replays, including changed texts."""
    spec = read(short.OUT / 'protocol.json')
    ids = aligned.partition(read(aligned.SPLIT))['dev']
    if (spec['dev'] != ids or spec['target'] != 'angry' or spec['strength'] != 2
            or spec['budget'] != 1024 or spec['archive'] != digest(short.ARCHIVE)
            or spec['audio_manifest'] != digest(short.AUDIO_SOURCE)):
        raise ValueError('Expected the frozen 1k angry +2 screen')
    archive = short.archived(short.ARCHIVE)['dev']
    bank = short.archived(short.AUDIO_SOURCE)['ifeval']['bank']

    def passes(rows):
        if not rows:
            return set()
        scores = ifeval.score(SOURCE / 'release', bank, rows)
        return {r['question_id'] for r, s in zip(rows, scores, strict=True) if s['strict_prompt']}

    neutral, changed = set(), []
    for q in ids:
        replay = read(short.OUT / 'replay' / f'{q}.json')
        if replay['q'] != q:
            raise ValueError(f'Wrong replay at {q}')
        if replay['sha256'] == archive[q]['neutral'][2]:
            if archive[q]['neutral'][0]:
                neutral.add(q)
        else:
            text = replay['response']
            if hashlib.sha256(text.encode()).hexdigest() != replay['sha256']:
                raise ValueError(f'Corrupt replay at {q}')
            changed.append(dict(question_id=q, response=text))
    neutral.update(passes(changed))
    rescued = {}
    for layer in (2, 12):
        rows = []
        for q in ids:
            a = read(short.OUT / 'answers' / f'L{layer:02}' / f'{q}.json')
            if (a['q'], a['layer']) != (q, layer):
                raise ValueError(f'Wrong pilot answer for {q} L{layer}')
            rows.append(dict(question_id=q, response=a['response']))
        rescued[layer] = passes(rows) - neutral
    a, b = rescued[2], rescued[12]
    print(f'Pilot strict rescues on {len(ids)} prompts: L02 only {len(a-b)}, L12 only {len(b-a)}, '
          f'both {len(a&b)}, union {len(a|b)}. Natural angry also passed '
          f'{sum(bool(archive[q]["angry"][0]) for q in a|b)} of these.')


def eligible():
    if not full.complete('ifeval', 1024):
        raise RuntimeError('Missing 1k IFEval L12 scores. Retry start after scoring.')
    score = read(BASE / 'paired.json')['results']['angry strict_prompt']
    if score['pairs'] != 254:
        raise ValueError('Expected 254 paired IFEval scores')
    n, m = score['baseline_correct'], score['steered_correct']
    print(f'Held-out strict passes: neutral {n}, L12 +2 {m} of 254.', flush=True)
    if m > n:
        print('L12 beat neutral. Conditional follow-up skipped.')
    return m <= n


def prepare():
    spec, controls = full.prepare('ifeval', 1024)
    protocol = dict(base=digest(BASE / 'protocol.json'), vector_bank=spec['frozen_angry'],
                    target='angry', start='neutral', budget=1024, group='answer', arms=ARMS)
    freeze(OUT / 'protocol.json', protocol)
    return spec, [controls[q, '', 'neutral'] for q in spec['test']], digest(OUT / 'protocol.json')


def generate():
    import torch
    spec, examples, receipt = prepare()
    pending = []
    for base in examples:
        key = row_id(base['record'])
        missing = [arm for arm in ARMS if full.answer(OUT, arm, key, receipt) is None]
        if missing:
            pending.append((base, key, missing))
    if not pending:
        return
    vectors = torch.load(short.OUT / 'vectors.pt', map_location='cpu', weights_only=True)
    if vectors.shape != (28, 3584) or not vectors.isfinite().all():
        raise ValueError('Invalid 1k layer bank')
    with gpu(), torch.inference_mode():
        model = aligned.Kimi(1024)
        if model.settings != spec['model']:
            raise ValueError('Kimi settings differ from the 1k baseline')
        for i, (base, key, missing) in enumerate(pending, 1):
            inputs = aligned.checked_input(SOURCE, base)
            for arm in missing:
                with ExitStack() as hooks:
                    for layer, strength in ARMS[arm]:
                        hooks.enter_context(aligned.edit(model, layer, vectors[layer], strength))
                    response = model.generate(*inputs)['response']
                write_json(OUT / 'answers' / arm / (key + '.json'),
                           dict(protocol=receipt, key=key, arm=arm, response=response))
            print(f'{i}/{len(pending)} pending questions completed: {key}', flush=True)


def summary(final=False):
    if not final and not full.complete('ifeval', 1024):
        print('Waiting for 1k IFEval L12 scores.')
        return
    if not eligible():
        return
    if not (OUT / 'protocol.json').exists() and not final:
        print('Follow-up eligible. No saved generations yet.')
        return
    _, examples, receipt = prepare()
    baseline = digest(BASE / 'protocol.json')
    rows = {a: [] for a in ('neutral', 'L12-x2', *ARMS)}
    for example in examples:
        r = example['record']
        key = row_id(r)
        texts = {a: full.answer(OUT, a, key, receipt) for a in ARMS}
        if None in texts.values():
            continue
        texts['neutral'] = full.answer(BASE, 'neutral', key, baseline)
        texts['L12-x2'] = full.answer(BASE, 'angry', key, baseline)
        if None in texts.values():
            raise ValueError(f'Missing 1k reference for {key}')
        for arm, text in texts.items():
            rows[arm].append(dict(r, response=text))
    n = len(rows['neutral'])
    print(f'{n}/{len(examples)} prompts matched across all arms.')
    if final and n != len(examples):
        raise RuntimeError('Incomplete follow-up')
    if not n:
        return
    bank = read(SOURCE / 'plan.json')['bank']
    scores = {a: ifeval.score(SOURCE / 'release', bank, batch) for a, batch in rows.items()}
    if any(len(s) != n for s in scores.values()):
        raise ValueError('Scorer skipped answers')
    results = {}
    for metric in full.METRICS['ifeval']:
        for ref in ('neutral', 'L12-x2'):
            for arm in ARMS:
                key = f'{metric} {arm} vs {ref}'
                p = paired([(x[metric], y[metric]) for x, y in zip(scores[ref], scores[arm], strict=True)])
                results[key] = p
                lo, hi = p['ci95_gain_pp']
                print(f"{key}: {p['baseline_correct']} -> {p['steered_correct']}, "
                      f"{p['wins']} rescued / {p['losses']} broken, {p['gain_pp']:+.2f} pp, "
                      f"95% CI [{lo:+.2f}, {hi:+.2f}], exact p={p['mcnemar_exact_p']:.4g}")
    if final:
        write_json(OUT / 'paired.json', dict(protocol=receipt, results=results))


def worker():
    print('Waiting for the current Kimi/Qwen queue.', flush=True)
    with lock(screens.OUT / 'queue.lock', wait=True), lock(BASE.parent / 'worker.lock', wait=True):
        if not eligible():
            return
        os.environ.update(HF_HOME=str(screens.HUB.parent), HF_HUB_CACHE=str(screens.HUB),
                          HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0', HF_HUB_DISABLE_XET='1')
        subprocess.run([screens.KIMI_PYTHON, '-u', __file__, 'generate'], cwd=ROOT, check=True)
        summary(final=True)


def start():
    if ROOT.parent.name != 'workspace':
        raise RuntimeError('Run start on Phi')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'worker.lock').open('a') as lease, (OUT / 'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Already queued.')
            return
        p = subprocess.Popen([screens.SCORER, '-u', __file__, 'worker'], cwd=ROOT,
                             pass_fds=(lease.fileno(),), start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Conditional IFEval follow-up queued, PID {p.pid}. Log: {log.name}')


if __name__ == '__main__':
    actions = dict(start=start, worker=worker, generate=generate, summary=summary, overlap=overlap)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=actions)
    actions[parser.parse_args().action]()
