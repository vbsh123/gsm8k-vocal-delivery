"""Spoken Qwen IFEval at 1024 tokens: 254 fitting questions and 254 fresh test questions."""
import argparse
import fcntl
import gzip
import json
import os
import random
import subprocess
import sys
from contextlib import nullcontext

import qwen_ifeval_layer_sweep as sweep
from qwen_ifeval_layer_sweep import natural, qwen
from run_queues import kimi_x2_after_qwen as kimi
from run_queues import qwen_after_kimi as cache
from run_queues.kimi_phi_space import wait_for_space
from v2.benchmarks import ifeval
from v2.experiment import save_tensor
from v2.scoring import paired
from v2.utils import ROOT, digest, freeze, gpu, lock, read_rows, write_json

OUT = ROOT / 'outputs/qwen-spoken-ifeval-508-away-terrified'
SELECTED = [('answer', 4), ('audio', 19), ('audio', 18), ('audio', 9), ('audio', 15)]
ARMS = {f'{g}-L{i:02}-x{s}': (g, i, s) for g, i in SELECTED for s in (-1, -1.5)}
HALF = 'audio-L19-x-0.5'


def half_protocol():
    # Keep the selected-layer protocol immutable. Its digest also identifies
    # the archived fit pairs, split, neutral answers and comparison arms.
    return dict(selected=digest(OUT / 'protocol.json'), arm=HALF,
                group='audio', layer=19, strength=-0.5, budget=1024)


def half_complete():
    folder = OUT / 'half'
    return ((folder / 'paired.json').is_file() and (folder / 'protocol.json').is_file()
            and sweep.read(folder / 'protocol.json') == half_protocol()
            and sweep.read(folder / 'paired.json')['protocol'] == digest(folder / 'protocol.json'))


def split(ids, pilot):
    fit, screen = pilot['fit'], pilot['test']
    old = set(fit + screen)
    if len(ids) != 508 or len(fit) != 100 or len(screen) != 100 or len(old) != 200 or not old <= set(ids):
        raise ValueError('Expected the original 100 fit and 100 screen questions in the 508-question bank')
    fresh = sorted(set(ids) - old)
    random.Random(42).shuffle(fresh)
    return fit + screen + fresh[:54], fresh[54:]


def prepare():
    pilot = sweep.read(sweep.OUT / 'protocol.json')
    pilot_hash = digest(sweep.OUT / 'protocol.json')
    source = sweep.read(sweep.SOURCE / 'plan.json')
    if (digest(sweep.SOURCE / 'plan.json') != pilot['source_plan']
            or digest(sweep.SOURCE / 'model.json') != pilot['model']
            or digest(sweep.SOURCE / 'natural/scores.jsonl') != pilot['scores']
            or pilot['budget'] != natural.BUDGET or pilot['vector'] != 'terrified-minus-neutral'
            or sweep.split(source['bank']) != (pilot['fit'], pilot['test'])):
        raise ValueError('Original Qwen run differs from its frozen protocol')
    with gzip.open(natural.REFERENCE, 'rt') as f:
        ref = json.load(f)['ifeval']
    plan = sweep.read(natural.SPOKEN.parent / 'plan.json')
    if plan['placement'] != 'spoken' or plan['bank'] != ref['bank']:
        raise ValueError('Spoken IFEval bank differs from the historical recordings')
    fit, test = split(ref['bank'], pilot)
    protocol = dict(fit=fit, test=test, pilot=pilot_hash, reference=digest(natural.REFERENCE),
                    audio_plan=digest(natural.SPOKEN.parent / 'plan.json'), budget=natural.BUDGET,
                    arms=ARMS, vector=pilot['vector'], start='neutral')
    # freeze compares the JSON representation on resume.
    freeze(OUT / 'protocol.json', json.loads(json.dumps(protocol)))
    hashes = {(q, s): h for q, order, s, h, size in ref['clips'] if not order}
    rows = {(r['question_id'], r['style']): r for r in plan['records']}
    old_rows = {(r['question_id'], r['style']): r for r in source['records']}
    clips = {}
    old_fit = set(pilot['fit'])
    for questions, styles in [(fit, ('neutral', 'terrified')), (test, ('neutral',))]:
        for qid in questions:
            for style in styles:
                key = qid, style
                row = rows[key]
                if row['prompt'] != ifeval.INSTRUCTION or (key in old_rows and old_rows[key] != row):
                    raise ValueError(f'Incompatible prompt for {key}')
                if qid in old_fit:
                    continue  # These pairs were already captured and replay-checked.
                paths = [directory / (row['clip'] + '.wav') for directory in
                         (natural.SPOKEN, sweep.SOURCE / 'audio')]
                path = next((p for p in paths if p.is_file() and digest(p) == hashes[key]), None)
                if path is None:
                    raise ValueError(f'Missing verified {style} WAV for {qid}: {paths[0]}')
                clips[key] = path
    return pilot, fit, test, clips


def fit_vectors(model, processor, layers, inputs, pilot, ids, receipt):
    import torch
    old_ids = set(pilot['fit'])
    old_receipt = digest(sweep.OUT / 'protocol.json')
    controls = {(a['record']['question_id'], a['record']['style']): a['response']
                for a in read_rows(sweep.SOURCE / 'natural/scores.jsonl')}
    total = torch.zeros(len(SELECTED), model.thinker.config.text_config.hidden_size, dtype=torch.float64)
    for n, qid in enumerate(ids, 1):
        if qid in old_ids:
            path = sweep.OUT / 'pairs' / f'{qid}.pt'
            pair = torch.load(path, map_location='cpu', weights_only=True)
            if pair['protocol'] != old_receipt or pair['q'] != qid:
                raise ValueError(f'Incompatible archived pair {path}')
            delta = torch.stack([pair[group][index] for group, index in SELECTED])
        else:
            path = OUT / 'pairs' / f'{qid}.pt'
            if not path.exists():
                means = {}
                for style in ('neutral', 'terrified'):
                    text, state = sweep.capture(model, processor, inputs(qid, style),
                                                [layers[index] for _, index in SELECTED])
                    if (qid, style) in controls and text != controls[qid, style]:
                        raise ValueError(f'Qwen natural replay mismatch: {qid}/{style}')
                    means[style] = torch.stack([state[g][j] for j, (g, _) in enumerate(SELECTED)])
                save_tensor(path, dict(q=qid, protocol=receipt, delta=means['terrified'] - means['neutral']))
            pair = torch.load(path, map_location='cpu', weights_only=True)
            if pair['q'] != qid or pair['protocol'] != receipt:
                raise ValueError(f'Incompatible fit pair {path}')
            delta = pair['delta']
        if delta.shape != total.shape or not delta.isfinite().all():
            raise ValueError(f'Invalid fit activations in {path}')
        total += delta.double()
        if n >= len(old_ids):
            print(f'Fit {n}/{len(ids)}', flush=True)
    return dict(zip(SELECTED, (total / len(ids)).float(), strict=True))


def answer_path(arm, qid):
    folder = OUT / 'half' if arm == HALF else OUT
    return folder / 'answers' / arm / f'{qid}.json'


def saved(arm, qid, receipt):
    path = answer_path(arm, qid)
    if path.exists():
        a = sweep.read(path)
        if (a['protocol'], a['arm'], a['q']) != (receipt, arm, qid) or not isinstance(a['response'], str):
            raise ValueError(f'Incompatible answer {path}')
        return a


def run(half=False):
    import torch
    pilot, fit, test, clips = prepare()
    fit_receipt = receipt = digest(OUT / 'protocol.json')
    edits = ARMS
    arms = ['neutral', *edits]
    if half:
        spec = half_protocol()
        if natural.BUDGET != spec['budget']:
            raise ValueError('The half-strength run requires 1024 tokens')
        freeze(OUT / 'half/protocol.json', spec)
        receipt = digest(OUT / 'half/protocol.json')
        edits = {HALF: (spec['group'], spec['layer'], spec['strength'])}
        arms = [HALF]
    pending = {q: [a for a in arms if saved(a, q, receipt) is None] for q in test}
    if not any(pending.values()):
        return
    with gpu(), torch.inference_mode():
        needed = cache.disk_target(cache.HUB, True)
        cache.release_kimi_weights(needed)
        wait_for_space(ROOT, needed)
        model, processor = qwen.load_model()
        layers = model.thinker.model.layers
        prompt = processor.apply_chat_template(qwen.conversation(ifeval.INSTRUCTION), tokenize=False,
                                               add_generation_prompt=True)

        def inputs(qid, style):
            return qwen.prepare_inputs(model, processor, clips[qid, style], prompt)

        vectors = fit_vectors(model, processor, layers, inputs, pilot, fit, fit_receipt)
        for n, qid in enumerate(test, 1):
            if not pending[qid]:
                continue
            x = inputs(qid, 'neutral')
            mask = sweep.audio_mask(model, x)
            for arm in pending[qid]:
                hook = nullcontext()
                if arm != 'neutral':
                    group, i, strength = edits[arm]
                    hook = sweep.edit(layers[i], group, vectors[group, i], mask, strength=strength)
                with hook:
                    response, tokens = qwen.generate_prepared(model, processor, x, natural.BUDGET)
                write_json(answer_path(arm, qid), dict(protocol=receipt, arm=arm, q=qid,
                                                       response=response, tokens=tokens))
            print(f'Test {n}/{len(test)} · {qid}', flush=True)


def half_summary(*, finalize=False):
    folder = OUT / 'half'
    protocol = folder / 'protocol.json'
    if not protocol.exists() and not finalize:
        print('Waiting for the Qwen spoken IFEval audio L19 −0.5× run.')
        return
    spec = half_protocol()
    if sweep.read(protocol) != spec:
        raise ValueError('Half-strength run differs from the selected Qwen fit')
    test = sweep.read(OUT / 'protocol.json')['test']
    receipt = digest(protocol)
    comparisons = ('neutral', 'audio-L19-x-1', 'audio-L19-x-1.5')
    rows = {a: [] for a in (*comparisons, HALF)}
    for q in test:
        edited = saved(HALF, q, receipt)
        if edited is None:
            continue
        rows[HALF].append(dict(question_id=q, response=edited['response']))
        for arm in comparisons:
            ref = saved(arm, q, spec['selected'])
            if ref is None:
                raise ValueError(f'Missing archived {arm} answer for {q}')
            rows[arm].append(dict(question_id=q, response=ref['response']))
    n = len(rows[HALF])
    print(f'{HALF}: {n}/{len(test)} matched prompts', flush=True)
    if finalize and (not n or n != len(test)):
        raise ValueError('Incomplete Qwen half-strength answers')
    if not n:
        return
    with gzip.open(natural.REFERENCE, 'rt') as f:
        bank = json.load(f)['ifeval']['bank']
    scores = {a: ifeval.score(sweep.SOURCE / 'release', bank, batch) for a, batch in rows.items()}
    results = {}
    for metric in ('strict_prompt', 'loose_prompt'):
        for arm in comparisons:
            pairs = [(a[metric], b[metric]) for a, b in zip(scores[arm], scores[HALF], strict=True)]
            if len(pairs) != n:
                raise ValueError('Scorer missed Qwen answers')
            p = results[f'{metric} vs {arm}'] = paired(pairs)
            print(f"  {metric} vs {arm}: {p['baseline_correct']} -> {p['steered_correct']}, "
                  f"{p['wins']}/{p['losses']} rescued/broken, {p['gain_pp']:+.2f} pp, "
                  f"95% CI [{p['ci95_gain_pp'][0]:+.2f}, {p['ci95_gain_pp'][1]:+.2f}], "
                  f"exact p={p['mcnemar_exact_p']:.4g}")
    if finalize:
        write_json(folder / 'paired.json', dict(protocol=receipt, results=results))


def summary():
    protocol = OUT / 'protocol.json'
    if not protocol.exists():
        print('Waiting for full Qwen fit preparation.')
        return
    test = sweep.read(protocol)['test']
    receipt = digest(protocol)
    archived = len(list((sweep.OUT / 'pairs').glob('*.pt')))
    new = len(list((OUT / 'pairs').glob('*.pt')))
    print(f'Fit: {archived} archived + {new}/154 additional pairs. Test: {len(test)} fresh prompts.')
    data = {}
    keys = {}
    for arm in ['neutral', *ARMS]:
        data[arm] = {}
        for qid in test:
            a = saved(arm, qid, receipt)
            if a is not None:
                key = (qid, a['response'])
                keys[key] = None
                data[arm][qid] = key
    if not keys:
        print('0 test answers saved.')
        return
    with gzip.open(natural.REFERENCE, 'rt') as f:
        bank = json.load(f)['ifeval']['bank']
    rows = [dict(question_id=q, response=text) for q, text in keys]
    scores = dict(zip(keys, ifeval.score(sweep.SOURCE / 'release', bank, rows), strict=True))
    for arm in ARMS:
        ids = sorted(data['neutral'].keys() & data[arm].keys())
        print(f'{arm}: {len(ids)}/{len(test)} paired')
        if ids:
            for metric in ('strict_prompt', 'loose_prompt'):
                p = paired([(scores[data['neutral'][q]][metric], scores[data[arm][q]][metric]) for q in ids])
                print(f"  {metric}: {p['baseline_correct']} -> {p['steered_correct']}, "
                      f"{p['wins']}/{p['losses']} rescued/broken, {p['gain_pp']:+.2f} pp, "
                      f"95% CI [{p['ci95_gain_pp'][0]:+.2f}, {p['ci95_gain_pp'][1]:+.2f}], "
                      f"exact p={p['mcnemar_exact_p']:.4g}")


def worker():
    # Join an already-running Kimi handoff before touching either checkpoint.
    # Otherwise reserve its queue for the entire Qwen -> Kimi sequence.
    print('Waiting for any already-running Kimi handoff.', flush=True)
    with lock(kimi.OUT / 'queue.lock', wait=True):
        os.environ.update(HF_HOME=str(cache.HUB.parent), HF_HUB_CACHE=str(cache.HUB),
                          HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0', HF_HUB_DISABLE_XET='1')
        subprocess.run(['conda', 'run', '--no-capture-output', '-n', 'qwen-omni', 'python',
                        '-u', __file__, 'run'], cwd=ROOT, check=True)
        subprocess.run([sweep.SCORER, '-u', __file__, 'summary'], cwd=ROOT, check=True)
        print('Qwen scored. Continuing with the Kimi +2 queues.', flush=True)
        with (kimi.OUT / 'run.log').open('ab') as log:
            subprocess.run([sys.executable, '-u', '-m', 'run_queues.kimi_x2_after_qwen', 'worker'],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def start():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'queue.lock').open('a') as lease, (OUT / 'run.log').open('ab') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Already queued. Log: {OUT / "run.log"}')
            return
        p = subprocess.Popen([sys.executable, '-u', __file__, 'worker'], cwd=ROOT, start_new_session=True,
                             pass_fds=(lease.fileno(),), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued PID {p.pid}. Log: {OUT / "run.log"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'worker', 'run', 'summary', 'half-run', 'half-score', 'half-summary'])
    action = parser.parse_args().action
    if action in ('run', 'half-run'):
        with lock(OUT / 'worker.lock'):
            run(half=action == 'half-run')
    elif action in ('half-score', 'half-summary'):
        half_summary(finalize=action == 'half-score')
    else:
        {'start': start, 'worker': worker, 'summary': summary}[action]()
