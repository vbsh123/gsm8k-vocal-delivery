"""Spoken Kimi IFEval 2k. Apply frozen angry L12 directions on every answer prediction."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess

import kimi_ifeval_first as pilot
import kimi_ifeval_aligned_fit as fit
import kimi_l12_audit as audit
from run_queues.kimi_x2_after_qwen import KIMI_PYTHON, OUT as HANDOFF, SCORER
from v2.kimi import steer_layer
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / 'outputs/kimi-spoken-ifeval-2k-angry-full'
MODES = ('divergence', 'aligned', 'first')
ARMS = {f'{mode}-all-x{s}': (mode, s) for mode in MODES for s in (0.5, 1, 1.5, 2)}
LAYER = pilot.LAYER
BUDGET = 2048


def prepare():
    splits, controls, source = pilot.prepare()
    ids = splits['dev']
    if len(ids) != 64 or len(splits['fit']) != 190:
        raise ValueError('Unexpected first-token pilot split')
    weights = digest(pilot.OUT / 'vectors.pt')
    freeze(OUT / 'protocol.json', dict(version=1, source=source, vectors=weights,
           layer=LAYER, group='answer', schedule='all', budget=BUDGET,
           start='neutral', target='angry', dev=ids,
           arms={key: list(setting) for key, setting in ARMS.items()}))
    return ids, controls, source, digest(OUT / 'protocol.json')


def load_vectors(source):
    import torch
    saved = torch.load(pilot.OUT / 'vectors.pt', weights_only=True, map_location='cpu')
    if saved['protocol'] != source:
        raise ValueError('Fitted directions belong to another pilot')
    vectors = {}
    for mode in MODES:
        v = saved['vectors'][mode]
        if v.shape != (1, 3584) or not v.isfinite().all() or not v.any():
            raise ValueError(f'Invalid L12 {mode} direction')
        vectors[mode] = v[0]
    return vectors


def answer(q, name, receipt):
    path = OUT / 'answers' / name / f'{q}.json'
    if not path.exists():
        return None
    r = fit.read(path)
    if (r['q'], r['arm'], r['protocol']) != (q, name, receipt) or not isinstance(r['response'], str):
        raise ValueError(f'Incompatible saved answer {path}')
    return r


def save(q, name, receipt, response, **metadata):
    write_json(OUT / 'answers' / name / f'{q}.json',
               dict(q=q, arm=name, protocol=receipt, response=response, **metadata))


def reuse_audit(ids, controls, receipt):
    """The earlier L12 audit optionally ran one identical arm."""
    arm = ('aligned-all', LAYER, 2)
    name = 'aligned-all-x2'
    folder = audit.OUT / 'screen' / fit.arm_name(arm)
    if not folder.is_dir() or not (audit.OUT / 'protocol.json').is_file():
        return
    spec = fit.read(audit.OUT / 'protocol.json')
    if (spec.get('base') != digest(audit.BASE / 'protocol.json') or
            spec.get('vectors') != digest(audit.BASE / 'vectors.pt') or spec.get('dev') != ids or
            spec.get('budget') != BUDGET or spec.get('start') != 'neutral' or
            spec.get('target') != 'angry' or list(arm) not in spec.get('arms', [])):
        return
    for q in ids:
        path = folder / f'{q}.json'
        neutral = folder.parent / 'neutral' / path.name
        if path.exists() and neutral.exists() and answer(q, name, receipt) is None:
            row, replay = fit.read(path), fit.read(neutral)
            if ((row['q'], row['arm']) == (q, folder.name) and (replay['q'], replay['arm']) == (q, 'neutral')
                    and replay['response'] == controls[q, 'neutral']['response'] and isinstance(row['response'], str)):
                save(q, name, receipt, row['response'], audit_sha256=digest(path))


def evaluate(model, sampler, ids, controls, source, receipt, vectors):
    for j, q in enumerate(ids, 1):
        pending = [a for a in ARMS if answer(q, a, receipt) is None]
        if not pending:
            continue
        inputs = fit.checked_input(fit.SOURCE, controls[q, 'neutral'])
        for name in pending:
            mode, strength = ARMS[name]
            with steer_layer(model.layers[LAYER], vectors[mode], strength, group='answer', schedule='all'):
                trace = fit.trace(model, sampler, inputs)
            # Predictions must coincide until the two schedules first differ.
            prefix = {'first': 'first', 'aligned': 'aligned-first', 'divergence': 'divergence-first'}[mode]
            previous = f'{prefix}-x{strength}'
            token = trace['ids'][0]
            if previous in pilot.ARMS:
                prior = pilot.answer(q, previous, source)
                if prior and token != prior['first_token']:
                    raise ValueError(f'First prediction differs from {previous} for {q}')
            save(q, name, receipt, trace['answer'], first_token=token)
        print(f'{j}/{len(ids)} matched development prompts through {q}', flush=True)


def generate():
    import torch
    ids, controls, source, receipt = prepare()
    vectors = load_vectors(source)
    with gpu(), torch.inference_mode():
        model = fit.Kimi(BUDGET)
        from kimia_infer.utils.sampler import KimiASampler
        if model.settings != fit.read(fit.SOURCE / 'model.json'):
            raise ValueError('Decoder settings differ from the original run')
        evaluate(model, KimiASampler, ids, controls, source, receipt, vectors)


def summary(final=False):
    if not final and not (OUT / 'protocol.json').exists():
        print('0/768 full-answer edits. No full-answer protocol yet.')
        if (OUT / 'run.log').exists():
            print('Latest log:', (OUT / 'run.log').read_text().splitlines()[-1:] or 'empty')
        return
    ids, controls, _, receipt = prepare()
    answers = {(q, a): answer(q, a, receipt) for q in ids for a in ARMS}
    common = [q for q in ids if all(answers[q, a] for a in ARMS)]
    done = sum(r is not None for r in answers.values())
    print(f'{done}/{len(answers)} full-answer edits. {len(common)}/{len(ids)} matched dev prompts.')
    if final and common != ids:
        raise RuntimeError('Incomplete Kimi full-answer run')
    if not common:
        return
    bank = fit.read(fit.SOURCE / 'plan.json')['bank']
    rows = [dict(question_id=q, response=answers[q, a]['response']) for a in ARMS for q in common]
    scores = iter(fit.ifeval.score(fit.SOURCE / 'release', bank, rows))
    metrics = {(a, q): next(scores) for a in ARMS for q in common}
    results = {}
    for key in ('strict_prompt', 'loose_prompt'):
        base = [controls[q, 'neutral']['metrics'][key] for q in common]
        angry = [controls[q, 'angry']['metrics'][key] for q in common]
        print(f'{key}: neutral {sum(base)}, angry {sum(angry)} of {len(common)}. Unadjusted dev comparisons.')
        for a in ARMS:
            edited = [metrics[a, q][key] for q in common]
            s = fit.paired(list(zip(base, edited)))
            s['angry_only'] = sum(g and not x for g, x in zip(angry, base))
            s['recovered'] = sum(y and g and not x for y, g, x in zip(edited, angry, base))
            lo, hi = s['ci95_gain_pp']
            print(f"  {a}: {sum(edited)}/{len(common)} ({sum(edited)/len(common):.1%}), "
                  f"{s['gain_pp']:+.2f} pp, {s['wins']} rescued / {s['losses']} broken, "
                  f"angry-only {s['recovered']}/{s['angry_only']}, 95% CI [{lo:+.2f}, {hi:+.2f}] pp, "
                  f"p={s['mcnemar_exact_p']:.4g}")
            results.setdefault(a, {})[key] = s
    if final:
        write_json(OUT / 'paired.json', dict(protocol=receipt, results=results))


def worker():
    print('Waiting for the first-token pilot to release its worker lock.', flush=True)
    with lock(pilot.OUT / 'worker.lock', wait=True), lock(HANDOFF / 'queue.lock', wait=True):
        ids, controls, source, receipt = prepare()
        for q in ids:
            replay = pilot.answer(q, 'neutral', source)
            if replay is None or replay['response'] != controls[q, 'neutral']['response']:
                raise ValueError(f'Missing or mismatched neutral replay for {q}. Resume the first pilot.')
        reuse_audit(ids, controls, receipt)
        if any(answer(q, a, receipt) is None for q in ids for a in ARMS):
            print('Starting full-answer L12 edits using saved directions.', flush=True)
            env = dict(os.environ, HF_HOME=str(pilot.space.HUB.parent), HF_HUB_CACHE=str(pilot.space.HUB),
                       HUGGINGFACE_HUB_CACHE=str(pilot.space.HUB), HF_HUB_DISABLE_XET='1',
                       HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0')
            env.pop('TRANSFORMERS_CACHE', None)
            subprocess.run([KIMI_PYTHON, '-u', __file__, 'generate'], cwd=ROOT, env=env, check=True)
        summary(final=True)


def start():
    if ROOT.parent != Path('/workspace') or not KIMI_PYTHON.is_file() or not SCORER.is_file():
        raise RuntimeError('Start from the Phi checkout with the Kimi and DIFFA environments installed.')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'worker.lock').open('a') as lease, (OUT / 'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Already queued. Log: {log.name}')
            return
        if (OUT / 'paired.json').is_file() and fit.read(OUT / 'paired.json')['protocol'] == prepare()[-1]:
            print('Full-answer run already scored.')
            return
        child = subprocess.Popen([SCORER, '-u', __file__, 'worker'], cwd=ROOT,
                                 start_new_session=True, pass_fds=(lease.fileno(),),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued Kimi full-answer L12, PID {child.pid}. Log: {log.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = dict(start=start, worker=worker, generate=generate, summary=summary)
    parser.add_argument('action', choices=actions)
    actions[parser.parse_args().action]()
