"""Queue full-answer divergence ×1 after the frozen 1k Kimi IFEval ×2 sweep."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

# Allow dropping this single file in /workspace and launching from the repo root.
if __name__ == '__main__' and Path('kimi_ifeval_1k_sweep.py').is_file():
    sys.path.insert(0, str(Path.cwd()))

import kimi_ifeval_1k_sweep as sweep
from run_queues.kimi_x2_after_qwen import KIMI_PYTHON, SCORER
from v2.utils import ROOT, digest, freeze, gpu, lock

SPLIT = 'test-x1'
ARMS = sweep.layer_plan('divergence-all-x1')
SCRIPT = Path(__file__).resolve()


def plan():
    spec, inputs, receipt = sweep.prepare()
    _, decision = sweep.selection(spec, receipt)
    if not decision or decision['winner'] != 'divergence-all-x2':
        raise ValueError('Expected the frozen divergence-all-x2 pilot winner.')
    return spec, inputs, receipt, digest(sweep.OUT / 'selection.json')


def completed_x2(ids, selection):
    path = sweep.OUT / 'test/paired.json'
    if not path.is_file():
        raise RuntimeError('×2 did not finish scoring. Resume kimi_ifeval_1k_sweep.py start first.')
    saved = sweep.fit.read(path)
    expected = sweep.layer_plan('divergence-all-x2')
    if (saved['protocol'], saved['ids'], saved['arms']) != (selection, ids, expected):
        raise ValueError('Wrong ×2 sweep or test split.')
    for key in (*sweep.STYLES, *expected):
        if len(saved['metrics'][key]) != len(ids):
            raise ValueError(f'Incomplete ×2 scores for {key}')
    return saved


def prepare_followup(ids, selection):
    completed_x2(ids, selection)
    folder = sweep.OUT / SPLIT
    path = folder / 'protocol.json'
    freeze(path, dict(selection=selection, x2=digest(sweep.OUT / 'test/paired.json'), arms=ARMS))
    receipt = digest(path)
    # Reuse controls without changing the original files or asking Kimi to replay them.
    for style in sweep.STYLES:
        for q in ids:
            rel = Path(style) / f'{q}.json'
            row = sweep.fit.read(sweep.OUT / 'test' / rel)
            if ((row['protocol'], row['arm'], row['q']) != (selection, style, q)
                    or not isinstance(row['response'], str)):
                raise ValueError(f'Wrong ×2 control for {style} on {q}')
            freeze(folder / rel, dict(row, protocol=receipt, source_protocol=selection))
    return receipt


def generate():
    import torch
    spec, inputs, receipt, selection = plan()
    ids = spec['splits']['test']
    followup = prepare_followup(ids, selection)
    saved = sweep.overnight.tensor(sweep.OUT / 'vectors.pt')
    if (saved['protocol'], saved['ids']) != (receipt, spec['splits']['fit']):
        raise ValueError('Wrong 1k divergence bank.')
    records = sweep.checked_inputs({(q, 'neutral'): inputs[q, 'neutral'] for q in ids})
    with gpu(), torch.inference_mode():
        model = sweep.fit.Kimi(sweep.BUDGET)
        if model.settings != spec['model'] or len(model.layers) != len(sweep.LAYERS):
            raise ValueError('Decoder differs from ×2.')
        sweep.evaluate(model, records, SPLIT, ids, followup, ARMS, saved['vectors'])


def summary(final=False):
    spec, _, _, selection = plan()
    ids = spec['splits']['test']
    folder = sweep.OUT / SPLIT
    if not final and not (folder / 'protocol.json').exists():
        print('×1 has not started generating. Check', folder / 'run.log')
        return
    x2 = completed_x2(ids, selection)
    path = folder / 'protocol.json'
    if sweep.fit.read(path) != dict(selection=selection, x2=digest(sweep.OUT / 'test/paired.json'), arms=ARMS):
        raise ValueError('The ×2 scores or selection changed.')
    print('1k divergence-all ×1. Exploratory comparisons with unadjusted p-values.')
    results = sweep.score(SPLIT, ids, digest(path), ARMS, final=final)
    sweep.report(results)
    if (folder / 'paired.json').is_file():
        print('×1 minus ×2 on the same prompts, in percentage points.')
        for name in ARMS:
            other = name.removesuffix('x1') + 'x2'
            print(name, *(f"{m} {results[name][m]['gain_pp'] - x2['results'][other][m]['gain_pp']:+.2f}"
                          for m in sweep.overnight.METRICS))


def worker():
    print('Waiting for the 1k ×2 worker to finish scoring.', flush=True)
    with lock(sweep.OUT / 'worker.lock', wait=True):
        spec, _, _, selection = plan()
        ids = spec['splits']['test']
        completed_x2(ids, selection)
    folder = sweep.OUT / SPLIT
    if not all((folder / arm / f'{q}.json').is_file() for q in ids for arm in ARMS):
        with lock(sweep.overnight.HANDOFF / 'queue.lock', wait=True):
            env = dict(os.environ, HF_HOME=str(sweep.HUB.parent), HF_HUB_DISABLE_XET='1')
            env.pop('TRANSFORMERS_CACHE', None)
            subprocess.run([KIMI_PYTHON, '-u', SCRIPT, 'generate'], cwd=ROOT, env=env, check=True)
    summary(final=True)


def start():
    if not SCORER.is_file() or not KIMI_PYTHON.is_file():
        raise RuntimeError('Run on the Kimi machine with both environments.')
    spec, _, _, selection = plan()
    folder = sweep.OUT / SPLIT
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'worker.lock').open('a') as lease, (folder / 'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'×1 already queued or running. Log: {log.name}')
            return
        if (folder / 'paired.json').is_file():
            print('×1 already scored. Run summary.')
            return
        try:
            with lock(sweep.OUT / 'worker.lock'):
                completed_x2(spec['splits']['test'], selection)
        except BlockingIOError:
            pass  # The original worker still holds its lease.
        child = subprocess.Popen([SCORER, '-u', SCRIPT, 'worker'], cwd=ROOT,
                                 start_new_session=True, pass_fds=(lease.fileno(),),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued 1k divergence-all ×1 after ×2, PID {child.pid}. Log: {log.name}')


if __name__ == '__main__':
    actions = dict(start=start, worker=worker, generate=generate, summary=summary)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=actions)
    actions[parser.parse_args().action]()
