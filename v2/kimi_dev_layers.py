"""Retrospective Kimi IFEval development sweep with the original 190-prompt fit."""
import argparse
import fcntl
import os
import subprocess
import tarfile

import kimi_ifeval_1k_sweep as sweep
from v2.utils import ROOT, digest, freeze, gpu, lock

SPLIT = 'dev-layers-x1'
ARMS = sweep.layer_plan('divergence-all-x1')
REUSE = {'neutral': 'neutral', 'angry': 'angry', 'divergence-all-L12-x1': 'divergence-all-x1'}
LEASE = ROOT.parent / 'diffa-mix/outputs/diffa-mix-1024/six-task/launch.lock'
ARCHIVE = ROOT.parent / 'kimi-dev64-layers.tar.gz'
MODULE = 'v2.kimi_dev_layers'
read = sweep.fit.read


def prepare():
    """Bind this separate run to the original inputs, fit and L12 pilot only."""
    original = sweep.OUT
    for file in ('protocol.json', 'vectors.pt', 'selection.json', 'dev/paired.json'):
        if not (original / file).is_file():
            raise FileNotFoundError(original / file)
    spec, inputs, receipt = sweep.prepare()
    ids = spec['splits']['dev']
    pilot = read(original / 'dev/paired.json')
    selection = read(original / 'selection.json')
    if (len(spec['splits']['fit']) != 190 or len(ids) != 64 or
            len(set(ids + spec['splits']['fit'])) != 254 or
            (pilot['protocol'], pilot['ids'], pilot['arms']) != (receipt, ids, sweep.DEV) or
            selection['protocol'] != receipt or selection['dev'] != digest(original / 'dev/paired.json') or
            selection['vectors'] != digest(original / 'vectors.pt')):
        raise ValueError('Expected the original 190 fit and 64 development prompts and pilot files')
    folder = original / SPLIT
    path = folder / 'protocol.json'
    freeze(path, dict(original=receipt, vectors=selection['vectors'], pilot=selection['dev'],
                      ids=ids, arms=ARMS, reuse=REUSE, seed=42,
                      analysis='retrospective development sweep; report all strict prompt ties'))
    token = digest(path)
    for name, source in REUSE.items():
        for q in ids:
            row = read(original / 'dev' / source / (q + '.json'))
            if ((row['protocol'], row['arm'], row['q']) != (receipt, source, q)
                    or not isinstance(row['response'], str)):
                raise ValueError(f'Unexpected pilot answer for {q}/{source}')
            freeze(folder / name / (q + '.json'), dict(row, arm=name, protocol=token,
                                                       source_protocol=receipt, source_arm=source))
    return spec, inputs, receipt, token


def generate():
    import torch

    spec, inputs, receipt, token = prepare()
    saved = sweep.overnight.tensor(sweep.OUT / 'vectors.pt')
    vectors = saved['vectors']
    if ((saved['protocol'], saved['ids']) != (receipt, spec['splits']['fit']) or
            vectors.shape != (28, sweep.overnight.WIDTH) or not vectors.isfinite().all()
            or not vectors.norm(dim=1).all()):
        raise ValueError('Incompatible 190-prompt bank')
    ids = spec['splits']['dev']
    records = sweep.checked_inputs({(q, 'neutral'): inputs[q, 'neutral'] for q in ids})
    print('Verified original vectors and recordings. Waiting for GPU.', flush=True)
    with lock(LEASE, wait=True), gpu(), torch.inference_mode():
        model = sweep.fit.Kimi(sweep.BUDGET)
        if model.settings != spec['model'] or len(model.layers) != len(sweep.LAYERS):
            raise ValueError('Original Kimi model and decoder required')
        sweep.evaluate(model, records, SPLIT, ids, token, ARMS, vectors)


def report(results):
    if not results:
        return
    scores = sorted(((-r['strict_prompt']['steered_correct'], ARMS[k][1],
                      r['loose_prompt']['steered_correct']) for k, r in results.items()))
    base = next(iter(results.values()))['strict_prompt']
    n = base['pairs']
    print(f"Spoken IFEval development, Angry +1, {n}/64 matched. Neutral strict "
          f"{base['baseline_correct']}/{n} ({100*base['baseline_correct']/n:.1f}%)")
    print("Layer   Strict         Loose")
    for neg, layer, loose in scores:
        print(f"L{layer:02d}     {-neg:2d} ({-100*neg/n:5.1f}%)    {loose:2d} ({100*loose/n:5.1f}%)")
    if n == 64 and len(scores) == 28:
        print('Highest strict score:', ', '.join(f'L{i:02d}' for s, i, _ in scores if s == scores[0][0]))


def summary(final=False):
    folder = sweep.OUT / SPLIT
    path = folder / 'protocol.json'
    if not path.exists() and not final:
        print('No development sweep yet.')
        return
    spec = read(path)
    if spec['arms'] != ARMS or spec['ids'] != sweep.fit.partition(read(sweep.fit.SPLIT))['dev']:
        raise ValueError('Unexpected development plan')
    report(sweep.score(SPLIT, spec['ids'], digest(path), ARMS, final=final))
    if final:
        paired = read(folder / 'paired.json')
        pilot = read(sweep.OUT / 'dev/paired.json')
        for name, source in REUSE.items():
            if paired['metrics'][name] != pilot['metrics'][source]:
                raise ValueError(f'Development rescoring mismatch for {source}')
        tmp = ARCHIVE.with_suffix('.tmp')
        with tarfile.open(tmp, 'w:gz') as out:
            for p in sorted(folder.rglob('*.json')):
                out.add(p, arcname=str(p.relative_to(sweep.OUT)))
        tmp.replace(ARCHIVE)
    if ARCHIVE.is_file():
        print('Download', ARCHIVE)
    print('Log', folder / 'run.log')


def worker():
    spec, _, _, _ = prepare()
    folder = sweep.OUT / SPLIT
    if any(not (folder / arm / (q + '.json')).exists()
           for arm in ARMS for q in spec['splits']['dev']):
        subprocess.run([sweep.overnight.KIMI_PYTHON, '-u', '-m', MODULE, 'generate'],
                       cwd=ROOT, check=True)
    summary(final=True)


def start():
    for path in (sweep.overnight.SCORER, sweep.overnight.KIMI_PYTHON):
        if not path.is_file():
            raise FileNotFoundError(path)
    folder = sweep.OUT / SPLIT
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'worker.lock').open('a') as lease, (folder / 'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Already queued.', log.name)
            return
        prepare()
        if (folder / 'paired.json').exists() and ARCHIVE.is_file():
            summary()
            return
        env = dict(os.environ, HF_HOME=str(sweep.HUB.parent), HF_HUB_DISABLE_XET='1')
        env.pop('TRANSFORMERS_CACHE', None)
        env['NLTK_DATA'] = os.pathsep.join([str(ROOT/'outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk'),
                                            env.get('NLTK_DATA', '')])
        child = subprocess.Popen([sweep.overnight.SCORER, '-u', '-m', MODULE, 'worker'],
                                 cwd=ROOT, env=env, start_new_session=True, pass_fds=(lease.fileno(),),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued Kimi dev64, PID {child.pid}. Log {log.name}')


if __name__ == '__main__':
    actions = dict(start=start, worker=worker, generate=generate, summary=summary)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=actions)
    actions[parser.parse_args().action]()
