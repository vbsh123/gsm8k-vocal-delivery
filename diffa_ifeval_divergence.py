"""Priority DIFFA IFEval experiment. Fit angry at first proposal divergence, steer neutral at L31 ×1."""
import argparse
from contextlib import contextmanager
import json
import os
import subprocess
import sys
from unittest.mock import patch

import torch

import diffa_flipped_1k_queue as queue
import diffa_livebench_steering as combined
from diffa_ifeval_active_2k import stop_session
from diffa_ifeval_first_decision import DecisionMeasured, snapshot
from diffa_multiarith_angry_gap import start
from v2.benchmarks import ifeval
from v2.diffa import Diffa
from v2.experiment import row_id, save_tensor
from v2.recordings import clip_path
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, read_rows, write_json

RUN = queue.OUT / 'ifeval'
OUT = queue.OUT / 'ifeval-angry-divergence'
LAYER = 31
read = queue.read


def measure(backend, decoder, paths, prompt, emotion='angry'):
    """Compare eligible proposals at equal answer offsets, replaying neutral commits until disagreement."""
    select = decoder.get_transfer_index_dynamic
    hidden = None

    def capture(module, args, output):
        nonlocal hidden
        h = output[0]
        if hidden is not None or h.ndim != 3 or h.shape[0] != 1 or h.shape[1] < backend.budget:
            raise ValueError('Expected one full-buffer L31 capture per decoder step')
        hidden = h[0, -backend.budget:].detach()

    def observe(logits, temperature, remasking, mask_index, x, *args, **kwargs):
        nonlocal hidden, step, timing_changes, result
        ids, chosen = select(logits, temperature, remasking, mask_index, x, *args, **kwargs)
        state = snapshot(ids, chosen, mask_index, x, backend.budget)
        sites = state['eligible']
        if hidden is None or not sites or not state['committed']:
            raise ValueError('Missing L31 activations or eligible native decision')
        values = hidden[sites].float().cpu()
        hidden = None
        step += 1
        if style == 'neutral':
            history.append((state, values))
        else:
            ref, base = history[step - 1]
            if state['buffer'] != ref['buffer'] or sites != ref['eligible']:
                raise ValueError('Mismatched answer history before proposal divergence')
            indices = [i for i, p in enumerate(sites) if state['proposed'][p] != ref['proposed'][p]]
            if indices:
                positions = [sites[i] for i in indices]
                result = dict(step=step, positions=positions, eligible=len(sites),
                              neutral=[ref['proposed'][p] for p in positions],
                              neutral_commits=list(ref['committed']),
                              delta=(values[indices] - base[indices]).mean(0))
                result[emotion] = [state['proposed'][p] for p in positions]
                result[emotion + '_commits'] = list(state['committed'])
                raise DecisionMeasured
            if ref['committed'] != state['committed']:
                # Same token predictions, different confidence ordering. Keep the next inputs matched.
                timing_changes += 1
                chosen = torch.zeros_like(chosen)
                chosen[0, [x.shape[1] - backend.budget + p for p in ref['committed']]] = True
        if step == limit:
            raise DecisionMeasured
        return ids, chosen

    with backend.layers[LAYER].register_forward_hook(capture), \
            patch.object(decoder, 'get_transfer_index_dynamic', observe):
        # Stop both traces early in the common case. Expand only if the shared prefix continues.
        for limit in (1, 8, None):
            history = []
            timing_changes = 0
            result = None
            for style in ('neutral', emotion):
                step = 0
                try:
                    backend.generate(paths[style], prompt)
                except DecisionMeasured:
                    pass
                if not step or hidden is not None:
                    raise ValueError('Native dynamic decoder hook did not run as expected')
            if result is not None:
                return dict(result, timing_changes=timing_changes)
            if step != len(history):
                raise ValueError('Different trace lengths without proposal divergence')
            if step != limit:
                return dict(step=None, positions=[], delta=None, timing_changes=timing_changes)


def prepare():
    plan = read(RUN / 'plan.json')
    settings = read(RUN / 'model.json')
    ref = queue.reference()['ifeval']
    split = ref['split']
    fit, test = split['collection_ids'], split['test_ids']
    if ((plan['benchmark'], plan['model'], plan['placement'], plan['budget']) != ('ifeval', 'diffa', 'flipped', 1024)
            or settings['checkpoint'] != ref['checkpoint'] or settings['budget'] != 1024
            or read(RUN / 'split.json') != split or (len(fit), len(test)) != (270, 271)
            or len(set(fit + test)) != 541 or set(fit + test) != plan['bank'].keys()):
        raise ValueError('Expected the original written-task DIFFA 1k IFEval plan and 270/271 split')
    paths, records = {}, {}
    for r in plan['records']:
        q, style = r['question_id'], r['style']
        if style not in ('neutral', 'angry'):
            continue
        if (r['order'] or r['prompt'] != plan['bank'][q]['prompt'] or (q, style) in records
                or (q in test and row_id(r) not in ref['scores'])):
            raise ValueError(f'Invalid record or missing control for {q} {style}')
        if style not in paths:
            path = clip_path(RUN, r['clip'])
            if digest(path) != queue.overnight.natural.WAV_HASHES[style]:
                raise ValueError(f'Wrong {style} carrier')
            paths[style] = path
        if paths[style].stem != r['clip']:
            raise ValueError(f'Inconsistent {style} recordings')
        records[q, style] = r
    if len(records) != 2 * len(plan['bank']):
        raise ValueError('Expected exactly two paired deliveries per question')
    freeze(OUT / 'protocol.json', dict(plan=digest(RUN / 'plan.json'), settings=settings, split=split,
           control=digest(queue.DATA / 'reference.json.gz'), fit='first-eligible-proposal-difference-v1',
           history='neutral', pooling='mean sites then mean divergent questions', sign='angry-neutral',
           layer=LAYER, strength=1, group='answer', schedule='all', input_style='neutral'))
    return plan, settings, ref, paths, records, digest(OUT / 'protocol.json')


def collect(backend, decoder, paths, records, questions, protocol):
    deltas, events = [], {}
    for i, q in enumerate(questions, 1):
        path = OUT / 'pairs' / (q + '.pt')
        if not path.is_file():
            event = measure(backend, decoder, paths, records[q, 'neutral']['prompt'])
            save_tensor(path, dict(question=q, protocol=protocol, **event))
        event = torch.load(path, weights_only=True, map_location='cpu')
        delta = event.pop('delta')
        if (event['question'] != q or event['protocol'] != protocol
                or (delta is None) != (event['step'] is None)):
            raise ValueError(f'Incompatible fitting pair {q}')
        if delta is not None:
            if delta.shape != (4096,) or not delta.isfinite().all():
                raise ValueError(f'Invalid L31 contrast for {q}')
            deltas.append(delta)
        events[q] = event
        if i % 10 == 0 or i == len(questions):
            print(f'Fit {i}/{len(questions)}, {len(deltas)} divergent')
    return save_fit(OUT, protocol, events, deltas)


def save_fit(folder, protocol, events, deltas):
    if not deltas:
        raise ValueError('No divergent fitting pairs')
    direction = torch.stack(deltas).double().mean(0).float()
    if not direction.isfinite().all() or not direction.any():
        raise ValueError('Degenerate mean direction')
    freeze(folder / 'fit.json', dict(events=events, used=len(deltas), norm=direction.norm().item(),
                                     first=sum(r['step'] == 1 for r in events.values())))
    path = folder / 'direction.pt'
    if not path.exists():
        save_tensor(path, dict(protocol=protocol, direction=direction))
    saved = torch.load(path, weights_only=True, map_location='cpu')
    if saved['protocol'] != protocol or not torch.equal(direction, saved['direction']):
        raise ValueError('Stored vector differs from reconstructed fit')
    return direction


def generate():
    from src.fast_dllm import diffa_generate as decoder
    _, settings, ref, paths, records, protocol = prepare()
    with gpu(), torch.inference_mode():
        backend = Diffa(1024, 'answer')
        if backend.settings != settings:
            raise ValueError('DIFFA checkpoint or generation settings changed')
        direction = collect(backend, decoder, paths, records, ref['split']['collection_ids'], protocol)
        vector = digest(OUT / 'direction.pt')
        test = ref['split']['test_ids']
        with backend.steer(LAYER, direction, 1.0):
            for i, q in enumerate(test, 1):
                r = records[q, 'neutral']
                path = OUT / 'answers' / (row_id(r) + '.json')
                if not path.exists():
                    answer = backend.generate(paths['neutral'], r['prompt'])
                    write_json(path, dict(record=r, protocol=protocol, vector=vector, **answer))
                if i % 10 == 0 or i == len(test):
                    print(f'Neutral + angry divergence {i}/{len(test)}')


def original_scores(plan, ref, records):
    """Use the original whole-answer ×1 arm if archived locally. Never regenerate it."""
    archive = ref['vectors']['angry']
    path = ROOT / 'outputs' / archive['folder'] / 'deliveries.jsonl'
    if not path.exists():
        return {}
    rows = {}
    for r in read_rows(path):
        if r['condition'] != 'angry':
            continue
        q = r['question_id']
        if (q in rows or q not in ref['split']['test_ids'] or r['style'] != 'neutral'
                or r['vector_style'] != 'angry' or r['prompt'] != records[q, 'neutral']['prompt']
                or r['run_config_sha256'] != archive['config'] or r['vectors_sha256'] != archive['artifact']
                or r['audio_sha256'] != queue.overnight.natural.WAV_HASHES['neutral']):
            print('Original ×1 archive mismatch, skipping optional comparison')
            return {}
        rows[q] = r
    if len(rows) != len(ref['split']['test_ids']):
        return {}
    return dict(zip(rows, ifeval.score(RUN / 'release', plan['bank'], list(rows.values())), strict=True))


def report(final=False):
    files = sorted((OUT / 'answers').glob('*.json'))
    print(f"Fit {len(list((OUT/'pairs').glob('*.pt')))}/270, held out {len(files)}/271 ({len(files)/271:.1%})")
    if (OUT / 'fit.json').is_file():
        fit = read(OUT / 'fit.json')
        print(f"Used {fit['used']} divergent pairs, {fit['first']} on forward 1, norm {fit['norm']:.4g}")
    if final and len(files) != 271:
        raise ValueError('Incomplete held-out generation')
    if not files:
        return
    plan, _, ref, _, records, protocol = prepare()
    vector = digest(OUT / 'direction.pt')
    answers, controls, angry = [], {}, []
    for path in files:
        a = read(path)
        r = a['record']
        q = r['question_id']
        if (q not in ref['split']['test_ids'] or r != records[q, 'neutral'] or path.stem != row_id(r)
                or a['protocol'] != protocol or a['vector'] != vector or not isinstance(a['response'], str)):
            raise ValueError(f'Incompatible answer {path}')
        answers.append(a)
        controls[row_id(r)] = ref['scores'][row_id(r)]
        angry.append(ref['scores'][row_id(records[q, 'angry'])])
    metrics = ifeval.score(RUN / 'release', plan['bank'], [dict(a['record'], response=a['response']) for a in answers])
    results = queue.compare(metrics, controls, answers)
    old = original_scores(plan, ref, records)
    previous, original = [], []
    if old:
        # The archive is complete even when the live divergence run is partial.
        matched = [old[a['record']['question_id']] for a in answers]
        original = queue.compare(matched, controls, answers)
        previous = queue.compare(metrics, {row_id(a['record']): m for a, m in zip(answers, matched, strict=True)}, answers)
    else:
        print('Original ×1 archive unavailable. Showing the neutral comparison only.')
    for metric in ('strict_prompt', 'loose_prompt'):
        print(f"Natural angry {metric} on matched prompts: {sum(a[metric] for a in angry)}/{len(angry)}")
        for label, rows in [('neutral → divergence ×1', results), ('neutral → original ×1', original),
                            ('original ×1 → divergence ×1', previous)]:
            if not rows:
                continue
            r = next(row for row in rows if row['metric'] == metric)
            lo, hi = r['ci95_gain_pp']
            print(f"{metric} {label}: {r['native']:.1%} → {r['steered']:.1%} "
                  f"({r['gain_pp']:+.2f} pp), {r['wins']} rescued / {r['losses']} broken, "
                  f"95% CI [{lo:+.2f}, {hi:+.2f}] pp, McNemar p={r['mcnemar_exact_p']:.4g}")
    if final:
        atomic_bytes(OUT / 'scores.jsonl', ''.join(json.dumps(dict(a, metrics=m))+'\n'
                     for a, m in zip(answers, metrics, strict=True)).encode())
        write_json(OUT / 'paired-summary.json', dict(protocol=protocol, vector=vector, answers=len(files),
                                                    results=results, original_x1_vs_neutral=original,
                                                    vs_original_x1=previous))


@contextmanager
def priority(*, resume_after=True):
    """Pause only a recognized 1k launcher. Leave unrelated GPU owners alone."""
    resume = OUT / 'resume-1k'
    flag = queue.OUT / 'priority.requested'
    try:
        stopped = stop_session(combined.OUT, ['-u', str(ROOT / 'diffa_livebench_steering.py'), 'run'])
        if not stopped:
            stopped = stop_session(queue.OUT, ['-u', str(ROOT / 'diffa_flipped_1k_queue.py'), 'run'])
        if stopped and resume_after:
            resume.touch()
        with lock(combined.OUT / 'start.lock'), lock(combined.OUT / 'worker.lock', wait=True), \
                lock(queue.OUT / 'start.lock'), lock(queue.OUT / 'worker.lock', wait=True), lock(queue.GATE, wait=True):
            existing = flag.exists()
            flag.touch()
            try:
                yield
            finally:
                if not existing and not resume.exists():
                    flag.unlink(missing_ok=True)
    finally:
        if resume_after and resume.exists():
            print('Resuming saved 1k work without IFBench, then LiveBench ×1. 2k stays paused.')
            combined.launch(skip_ifbench=True)
            resume.unlink()


def worker():
    with lock(OUT / 'worker.lock'):
        plan, _, ref, _, _, _ = prepare()
        if (OUT / 'resume-1k').exists() and len(list((OUT / 'answers').glob('*.json'))) == 271:
            combined.launch(skip_ifbench=True)
            (OUT / 'resume-1k').unlink()
        if (OUT / 'paired-summary.json').exists():
            report()
            return
        # Fail before interrupting a running queue if the native decoder or scorer is unavailable.
        from src.fast_dllm import diffa_generate as decoder
        if not callable(decoder.get_transfer_index_dynamic):
            raise ValueError('Expected DIFFA dynamic decoder')
        ifeval.score(RUN / 'release', plan['bank'], [dict(question_id=ref['split']['test_ids'][0], response='Test')])
        if len(list((OUT / 'answers').glob('*.json'))) < 271:
            with priority():
                subprocess.run([sys.executable, '-u', __file__, 'generate'], cwd=ROOT, check=True)
        report(final=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'run', 'generate', 'summary'))
    action = parser.parse_args().action
    os.chdir(ROOT)
    if (ROOT.parent / '.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent / '.hf_home'))
    if action == 'start':
        prepare()
        start(OUT, __file__, 'DIFFA 1k IFEval angry divergence L31 ×1')
    elif action == 'run':
        worker()
    elif action == 'generate':
        generate()
    else:
        report()
