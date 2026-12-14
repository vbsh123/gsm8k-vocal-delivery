"""Resume original flipped DIFFA 1k, append LiveBench steering, then hand back to 2k."""
import argparse
import os
import subprocess
import sys

import diffa_flipped_1k_queue as queue
import diffa_livebench as natural
from v2 import experiment
from v2.benchmarks import livebench
from v2.recordings import clip_path
from v2.utils import ROOT, digest, freeze, lock, read_rows, write_json

OUT = queue.OUT / 'livebench'
LB = 'livebench'
PHASES = ('x1', *queue.PHASES)
read = queue.read


def jobs(phase, target):
    if phase == 'cross-task':
        sources = queue.TASKS if target == LB else (LB,)
        for emotion in queue.EMOTIONS:
            for source in sources:
                yield queue.Arm(source, target, emotion, 'neutral', 1)
    elif target != LB:
        raise ValueError('Additional within-task work is restricted to LiveBench')
    elif phase == 'x1':
        for emotion in queue.EMOTIONS:
            yield queue.Arm(LB, LB, emotion, 'neutral', 1)
    else:
        yield from queue.arms(phase, LB)


def stages():
    for phase in PHASES:
        yield phase, LB
        if phase == 'cross-task':
            for target in queue.TASKS:
                yield phase, target


def reference():
    run = natural.RUN
    plan = read(run / 'plan.json')
    settings = read(run / 'model.json')
    if ((plan['benchmark'], plan['model'], plan['placement'], plan['budget']) != (LB, 'diffa', 'flipped', 1024)
            or set(plan['styles']) != {'neutral', *queue.EMOTIONS}
            or settings != read(queue.OUT / 'ifbench/model.json')
            or any(r['date'] != livebench.NOVEMBER for r in plan['bank'].values())):
        raise ValueError('Expected the completed November LiveBench flipped DIFFA 1k run')
    for key, request in plan['requests'].items():
        if digest(clip_path(run, key)) != natural.flipped_budget.WAV_HASHES[request['style']]:
            raise ValueError('LiveBench carrier differs from original DIFFA')
    groups = livebench.split(plan['bank'])
    split = dict(collection_ids=groups['fit'], test_ids=groups['test'])
    expected = {experiment.row_id(r): r for r in plan['records']}
    if (len(expected) != natural.TOTAL or
            {(r['question_id'], r['style']) for r in expected.values()}
            != {(q, s) for q in plan['bank'] for s in plan['styles']}):
        raise ValueError('Missing or duplicate LiveBench controls')
    sha = digest(run / 'plan.json')
    scores = {}
    path = run / 'natural/scores.jsonl'
    for row in read_rows(path):
        record = row['record']
        key = experiment.row_id(record)
        if (key in scores or expected.get(key) != record or row['plan_sha256'] != sha
                or row['audio_sha256'] != natural.flipped_budget.WAV_HASHES[record['style']]
                or set(row['metrics']) != {'livebench', 'strict_prompt', 'strict_instructions'}):
            raise ValueError(f'Invalid LiveBench control {key}')
        scores[key] = row['metrics']
    if scores.keys() != expected.keys():
        raise ValueError('Complete LiveBench natural scoring first')
    freeze(OUT / 'split.json', split)
    freeze(OUT / 'protocol.json', dict(plan=sha, natural=digest(path), model=settings, split=split,
                                      group='answer', layer=31, schedule='all'))
    return dict(split=split, scores=scores, checkpoint=settings['checkpoint'])


def vector(emotion, ref):
    import torch
    run = natural.RUN
    path = run / 'vectors' / f'{emotion}-L31-answer/direction.pt'
    split = ref['split']
    if not path.is_file():
        experiment.collect(run, read(run / 'plan.json'), split['collection_ids'], split['test_ids'],
                           emotion, 31, 'answer', None)
    obj = torch.load(path, map_location='cpu', weights_only=True)
    expected = dict(plan_sha256=digest(run / 'plan.json'), benchmark=LB, model='diffa', emotion=emotion,
                    layer=31, group='answer', head=None, checkpoint=ref['checkpoint'], **split)
    value = obj['direction']
    if (any(obj.get(k) != v for k, v in expected.items()) or value.shape != (4096,)
            or not value.isfinite().all() or not value.any()):
        raise ValueError(f'Incompatible LiveBench direction {path}')
    return obj, digest(path)


def target_run(phase, target):
    ref = reference()
    refs = queue.reference()
    refs[LB] = ref
    batch = list(jobs(phase, target))
    vectors = {}
    for a in batch:
        key = a.source, a.emotion
        if key not in vectors:
            if refs[a.source]['checkpoint'] != refs[target]['checkpoint']:
                raise ValueError('Transfer checkpoint mismatch')
            vectors[key] = (vector(a.emotion, ref) if a.source == LB else
                            queue.direction(a.source, a.emotion, refs[a.source]))
    run = natural.RUN if target == LB else queue.OUT / target
    controls = OUT / 'protocol.json' if target == LB else queue.DATA / 'reference.json.gz'
    queue.run_jobs(phase, target, run, batch, refs[target], vectors, digest(controls), import_previous=False)


def followup():
    for phase, target in stages():
        print(f'LiveBench {phase} on {target}', flush=True)
        # Isolate the different official scorers, which share module names.
        subprocess.run([sys.executable, '-u', __file__, 'target', phase, target], cwd=ROOT, check=True)
    write_json(OUT / 'completed.json', dict(protocol=digest(OUT / 'protocol.json'),
               arms=sum(1 for p, t in stages() for _ in jobs(p, t))))


def worker():
    print('Waiting for any active 1k worker. Resuming saved strengths and transfers before LiveBench.', flush=True)
    with lock(OUT / 'worker.lock'), lock(queue.OUT / 'start.lock', wait=True):
        reference()
        queue.execute(after=followup)


def summary():
    refs = queue.reference()
    for phase in queue.PHASES:
        for task in queue.TASKS:
            batch = list(queue.arms(phase, task))
            size = len(refs[task]['split']['test_ids']) * (2 if task == 'pbif' else 1)
            progress(phase, task, batch, size)
    for s in queue.EMOTIONS:
        folder = natural.RUN / 'vectors' / f'{s}-L31-answer'
        print(f"LiveBench {s} fit {len(list((folder/'pairs').glob('*.pt')))}/100")
    for phase, task in stages():
        size = 100 if task == LB else len(refs[task]['split']['test_ids']) * (2 if task == 'pbif' else 1)
        progress('LiveBench ' + phase, task, list(jobs(phase, task)), size, show=True)


def progress(phase, task, batch, size, show=False):
    n = sum(len(list((a.folder / 'answers').glob('*.json'))) for a in batch)
    done = [a for a in batch if (a.folder / 'paired-summary.json').exists()]
    print(f'{phase} {task}: {n}/{size*len(batch)} answers, {len(done)}/{len(batch)} scored')
    if not show:
        return
    for a in done:
        for r in read(a.folder / 'paired-summary.json')['results']:
            lohi = r.get('ci95_gain_pp', r.get('ci95_pp'))
            ci = f'95% CI [{lohi[0]:+.2f}, {lohi[1]:+.2f}] pp' if lohi else 'CI unavailable'
            p = r.get('mcnemar_exact_p', r.get('p'))
            test = 'McNemar' if 'mcnemar_exact_p' in r else 'paired t'
            detail = f'{test} p={p:.4g}' if p is not None else 'p unavailable'
            print(f"  {a.folder.name} {r['order']} {r['metric']}: {r['native']:.1%} -> "
                  f"{r['steered']:.1%} ({r['gain_pp']:+.2f} pp), {ci}, {detail}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'run', 'summary', 'target'))
    parser.add_argument('phase', nargs='?', choices=PHASES)
    parser.add_argument('task', nargs='?', choices=(LB, *queue.TASKS))
    args = parser.parse_args()
    os.chdir(ROOT)
    if (ROOT.parent / '.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent / '.hf_home'))
    if args.action == 'summary':
        summary()
    elif args.action == 'start':
        from diffa_multiarith_angry_gap import start
        reference()
        if ((OUT / 'completed.json').is_file() and (queue.OUT / 'completed.json').is_file()
                and read(OUT / 'completed.json')['protocol'] == digest(OUT / 'protocol.json')):
            print('Original 1k and LiveBench steering already scored.')
        else:
            start(OUT, __file__, 'DIFFA original 1k queue then LiveBench')
    elif args.action == 'run':
        worker()
    elif (args.phase, args.task) in stages():
        target_run(args.phase, args.task)
    else:
        parser.error('target requires a LiveBench phase and target')
