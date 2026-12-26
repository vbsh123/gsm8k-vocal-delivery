"""Original DIFFA host. Add only transfers involving Tracking 3 or Temporal Sequences."""
import argparse
from collections import deque
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from unittest.mock import patch

import diffa_mix as mix
import diffa_transfer_six as six
from v2.utils import ROOT, digest, freeze, gpu, lock, read_rows

OUT = ROOT / 'outputs/diffa-transfer-bbh'
TRACK = 'tracking_shuffled_objects_three_objects'
TEMPORAL = 'temporal_sequences'
NEW = (TRACK, TEMPORAL)
SIZES = {**six.SIZES, TRACK: 125, TEMPORAL: 125}
NUMERIC = ROOT / 'outputs/diffa-reasoning-numeric-512'


def schedule():
    # First score every new 125-question target. Then transfer back to the six old tasks.
    for targets, sources in ((NEW, SIZES), (six.SIZES, NEW)):
        for emotion in mix.STYLES:
            for source in sources:
                for target in targets:
                    if source != target:
                        yield mix.Arm(target, source, emotion)


def fingerprint(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def accuracy(metrics):
    return {k: metrics[k] for k in ('strict-match', 'flexible-extract')}


def capture_bbh(task, ref):
    """Check the saved split, neutral answers and any existing within-task vectors."""
    import torch
    import diffa_bbh_mmlu as bbh
    folder = bbh.ROUND2 if task == TRACK else bbh.OUT
    base = folder / task
    plan = bbh.original_plan(task, ref, folder)
    if six.read(base/'plan.json') != plan or len(plan['test_ids']) != SIZES[task]:
        raise ValueError(f'Wrong split or prompt for {task}')
    rows = bbh.AlternatingRun(task, plan, ref.paths).rows('test_ids')
    controls, vectors = {}, {}
    for style in ('neutral', *mix.STYLES):
        root = base
        arm = 'neutral' if style == 'neutral' else 'steered-' + style
        if style not in ('neutral', 'angry'):
            root = bbh.FOLLOWUP/style/task
            if not (root/arm/'direction.pt').exists():
                continue
            expected = dict(plan, emotion=style, neutral_source=digest(base/'neutral/scores.jsonl'),
                            arms={'neutral': ['neutral', None], 'natural-'+style: [style, None],
                                  arm: ['neutral', style]},
                            audio={s: digest(ref.paths[s]) for s in ('neutral', style)})
            if six.read(root/'plan.json') != expected:
                raise ValueError(f'Wrong follow-up plan at {root}')
        path = root/arm
        sign = None if style == 'neutral' else style + '-neutral'
        protocol = path/'protocol.json'
        if six.read(protocol) != dict(plan=digest(root/'plan.json'), arm=arm, sign=sign):
            raise ValueError(f'Wrong treatment at {path}')
        receipt, vector = digest(protocol), None
        if sign:
            saved = torch.load(path/'direction.pt', map_location='cpu', weights_only=True)
            v = saved['direction']
            if saved['protocol'] != receipt or v.shape != (4096,) or not v.isfinite().all() or not v.any():
                raise ValueError(f'Invalid direction at {path}')
            vector = digest(path/'direction.pt')
            vectors[style] = dict(values=v.tolist(), sha256=vector, protocol=receipt)
            if not (path/'scores.jsonl').exists():
                continue
        scores = []
        for row, item in zip(rows, read_rows(path/'scores.jsonl'), strict=True):
            if (item['protocol'], item['vector'], item['record']) != (receipt, vector, row):
                raise ValueError(f'Wrong saved response at {path}')
            scores.append(accuracy(item['metrics']))
        controls['+'+style if sign else style] = scores
    return dict(plan=plan, bank=plan['bank'], rows=rows, controls=controls, vectors=vectors,
                scorer=six.read(base/'scorer.json'))


def evaluate(task, data, responses):
    if task in NEW:
        from diffa_bbh_mmlu import BBHScorer
        cache = OUT/'scorers'/task
        freeze(cache/'scorer.json', data['scorer'])
        docs = [dict(input=data['bank'][r['question_id']]['question'],
                     target=data['bank'][r['question_id']]['answer']) for r in data['rows']]
        scores = BBHScorer(task, cache).score(responses, docs)
        return [accuracy({k: v[i]['correct'] for k, v in scores.items()}) for i in range(len(docs))]
    if task in mix.TASKS:
        from diffa_divergence_1k import queue
        module = import_module('v2.benchmarks.' + task)
        answers = [dict(r, response=s) for r, s in zip(data['rows'], responses, strict=True)]
        return module.score(queue.OUT/task/'release', data['bank'], answers)
    if task == 'math500':
        import diffa_reasoning_extra as extra
        pairs = [(data['bank'][r['question_id']]['answer'], s)
                 for r, s in zip(data['rows'], responses, strict=True)]
        with patch.object(extra, 'OUT', NUMERIC):
            return extra.math_grades(pairs)
    from v2.benchmarks import gsm8k
    answers = [dict(r, response=s) for r, s in zip(data['rows'], responses, strict=True)]
    return gsm8k.score(OUT/'scorers'/task, data['bank'], answers)


def prepare():
    from diffa_reasoning_divergence import divergence, task_root
    ref = divergence.cohort('ifeval')
    tasks, fit_prompts = {}, {}
    for task in mix.TASKS:
        source = ref if task == 'ifeval' else divergence.cohort(task)
        if source.settings != ref.settings:
            raise ValueError(f'Incompatible decoder for {task}')
        tasks[task] = mix.capture(divergence, source)
        fit_prompts[task] = {six.normalized(r['prompt']) for r in source.rows('collection_ids')}
    roots = dict(gsm8k=task_root('gsm8k'), math500=NUMERIC/'math500',
                 bbh_multistep=ROOT/'outputs/diffa-reasoning-extra-512/bbh_multistep')
    for task, folder in roots.items():
        tasks[task] = six.capture(task, folder, ref.settings)
    for task in NEW:
        tasks[task] = capture_bbh(task, ref)
    for task, data in tasks.items():
        if task not in mix.TASKS:
            fit_prompts[task] = {six.normalized(data['bank'][q]['question'])
                                 for q in data['plan']['collection_ids']}
        if len(data['rows']) != SIZES[task] or len(data['controls']['neutral']) != SIZES[task]:
            raise ValueError(f'Wrong target count for {task}')
        row = data['rows'][0]
        gold = data['bank'][row['question_id']].get('answer', '')
        if task in mix.TASKS:
            probe = 'This is an English response for a scoring check.'
        else:
            probe = f'The answer is {gold}.' if task in NEW else f'#### {gold}'
        result, = evaluate(task, dict(data, rows=[row]), [probe])
        if result.keys() != data['controls']['neutral'][0].keys() or (task in NEW and not all(result.values())):
            raise ValueError(f'Unexpected scorer output for {task}')
    for arm in schedule():
        for row in tasks[arm.target]['rows']:
            text = (row['prompt'] if arm.target in mix.TASKS else
                    tasks[arm.target]['bank'][row['question_id']]['question'])
            if six.normalized(text) in fit_prompts[arm.source]:
                raise ValueError(f"Fit/test duplicate in {arm.name} at {row['question_id']}")
    plan = dict(version=1, settings=ref.settings, layer=31, strength=1, seed=42,
                inputs=fingerprint(tasks), jobs=[a.name for a in schedule()],
                audio={k: digest(p) for k, p in ref.paths.items()})
    freeze(OUT/'plan.json', plan)
    missing = {(a.source, a.first) for a in schedule() if a.first not in tasks[a.source]['vectors']}
    print(f'Checked 8 tasks. {len(missing)} local fits use resumable pair caches.')
    return tasks, ref, digest(OUT/'plan.json')


def progress(show=False, details=False):
    with patch.object(mix, 'OUT', OUT), patch.object(mix, 'SIZES', SIZES):
        return mix.progress(list(schedule()), digest(OUT/'plan.json'), show, details)


def show_eta():
    """Estimate each target separately. Avoid extrapolating short BBH runs to long IF tasks."""
    remaining = {t: 0 for t in SIZES}
    samples = {t: [] for t in SIZES}
    for arm in schedule():
        times = sorted(p.stat().st_mtime for p in (OUT/arm.name/'answers').glob('*.json'))
        remaining[arm.target] += SIZES[arm.target] - len(times)
        # Exclude gaps between settings, fitting time and long interruptions.
        samples[arm.target].extend(y-x for x, y in zip(times, times[1:]) if 0 < y-x < 300)
    for label, targets in [('BBH targets', NEW), ('Reverse transfers', six.SIZES)]:
        active = [t for t in targets if remaining[t]]
        if not active:
            continue
        known = [t for t in active if len(samples[t]) >= 20]
        if not known:
            continue
        hours = sum(remaining[t] * sum(samples[t]) / len(samples[t]) for t in known) / 3600
        print(f'{label} · estimated {hours:.1f} GPU hours left generating for {", ".join(known)}')
        unseen = [t for t in active if t not in known]
        if unseen:
            print('  Estimate excludes targets awaiting timing data:', ', '.join(unseen))


def run():
    import torch
    from src.fast_dllm import diffa_generate as decoder
    from v2.diffa import Diffa
    with lock(OUT/'worker.lock'):
        tasks, ref, receipt = prepare()
        pending = progress()
        if not pending:
            return
        print('Waiting for GPU.')
        with gpu(), torch.inference_mode(), patch.object(six, 'OUT', OUT), \
                patch.object(mix, 'WAV', ref.paths['neutral']), patch.object(mix, 'OUT', OUT), \
                patch.object(mix, 'evaluate', evaluate):
            model = Diffa(1024, 'answer')
            if model.settings != ref.settings:
                raise ValueError('Checkpoint or decoder changed')
            for arm in pending:
                model.budget = 512
                six.fit(arm.source, arm.first, tasks[arm.source], ref.paths, model, decoder, receipt)
                # Bind even partial answers to the exact locally fitted direction.
                vector = tasks[arm.source]['vectors'][arm.first]
                freeze(OUT/arm.name/'vector.json', dict(protocol=receipt, sha256=vector['sha256']))
                model.budget = 1024 if arm.target in mix.TASKS else 512
                mix.run_arm(arm, tasks, receipt, model, exclude=set())
        print('All Tracking 3 and Temporal Sequences transfers scored.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'check', 'start', 'run', 'summary'])
    parser.add_argument('--details', action='store_true')
    args = parser.parse_args()
    if (ROOT.parent/'.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent/'.hf_home'))
    print('DIFFA-2 written · Tracking 3 and Temporal Sequences transfer · L31 ×+1 · seed 42')
    print('Unadjusted paired comparisons. Log at', OUT/'run.log')
    if args.action == 'plan':
        for direction in (True, False):
            jobs = [a for a in schedule() if (a.target in NEW) == direction]
            print('Into BBH' if direction else 'Back to six tasks', len(jobs), 'settings,',
                  sum(SIZES[a.target] for a in jobs), 'answers')
    elif args.action == 'summary':
        if (OUT/'run.log').exists():
            with (OUT/'run.log').open(errors='replace') as f:
                print(''.join(deque(f, maxlen=4)).strip())
        if (OUT/'plan.json').exists():
            progress(True, args.details)
            show_eta()
    elif args.action == 'run':
        run()
    else:
        prepare()
        if args.action == 'start' and progress():
            from diffa_multiarith_angry_gap import start
            start(OUT, str(Path(__file__).resolve()), 'DIFFA BBH transfer')


if __name__ == '__main__':
    main()
