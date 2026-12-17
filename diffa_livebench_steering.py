"""Resume original flipped DIFFA 1k, run LiveBench ×1 for four emotions, then stop."""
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
read = queue.read


def jobs():
    return [queue.Arm(LB, LB, emotion, 'neutral', 1) for emotion in queue.EMOTIONS]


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


def target_run():
    ref = reference()
    batch = jobs()
    vectors = {(LB, a.emotion): vector(a.emotion, ref) for a in batch}
    queue.run_jobs('x1', LB, natural.RUN, batch, ref, vectors,
                   digest(OUT / 'protocol.json'), import_previous=False)


def followup():
    print('LiveBench ×1 on neutral, all four emotions.', flush=True)
    subprocess.run([sys.executable, '-u', __file__, 'target'], cwd=ROOT, check=True)
    write_json(OUT / 'completed.json', dict(protocol=digest(OUT / 'protocol.json'), arms=len(jobs())))


def worker():
    print('Waiting for any active 1k worker. Resuming saved strengths and transfers before LiveBench.', flush=True)
    with lock(OUT / 'worker.lock'), lock(queue.OUT / 'start.lock', wait=True):
        reference()
        skip = (OUT / 'skip-ifbench').is_file()
        if skip:
            print('Skipping IFBench as both source and target.', flush=True)
        queue.execute(after=followup, resume_2k=False, skip_ifbench=skip)


def summary():
    refs = queue.reference()
    skip = (OUT / 'skip-ifbench').is_file()
    if skip:
        print('IFBench excluded as source and target. Its saved results are preserved.')
    for phase in queue.PHASES:
        for task in queue.selected_tasks(skip):
            batch = list(queue.arms(phase, task, skip_ifbench=skip))
            size = len(refs[task]['split']['test_ids']) * (2 if task == 'pbif' else 1)
            progress(phase, task, batch, size)
    for s in queue.EMOTIONS:
        folder = natural.RUN / 'vectors' / f'{s}-L31-answer'
        print(f"LiveBench {s} fit {len(list((folder/'pairs').glob('*.pt')))}/100")
    progress('LiveBench x1', LB, jobs(), 100, show=True)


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


def launch(replace=False, skip_ifbench=None):
    from diffa_multiarith_angry_gap import start
    reference()
    flag = OUT / 'skip-ifbench'
    skip = flag.is_file() if skip_ifbench is None else skip_ifbench
    if ((OUT / 'completed.json').is_file() and (queue.completion(skip).is_file() or queue.completion(False).is_file())
            and read(OUT / 'completed.json')['protocol'] == digest(OUT / 'protocol.json')):
        print('Selected 1k and LiveBench steering already scored.')
        return
    if replace:
        # A previous launcher has the longer schedule and automatic 2k handoff in memory.
        from diffa_ifeval_active_2k import stop_session
        stop_session(OUT, ['-u', str(ROOT / 'diffa_livebench_steering.py'), 'run'])
    if skip != flag.is_file():
        try:
            with lock(OUT / 'start.lock'):
                if skip:
                    flag.touch()
                else:
                    flag.unlink(missing_ok=True)
        except BlockingIOError:
            raise RuntimeError('Combined queue is active. Use start --replace to change its schedule.')
    label = 'DIFFA 1k without IFBench' if skip else 'DIFFA original 1k'
    start(OUT, __file__, label + ' then LiveBench ×1 only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'run', 'summary', 'target'))
    parser.add_argument('--replace', action='store_true',
                        help='Restart the previous combined launcher using saved progress')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--skip-ifbench', dest='skip', action='store_true', default=None,
                       help='Skip IFBench sources and targets, including on future resumes')
    group.add_argument('--include-ifbench', dest='skip', action='store_false',
                       help='Restore the full original schedule')
    args = parser.parse_args()
    if args.skip is not None and args.action != 'start':
        parser.error('Schedule changes require start')
    if args.replace and args.action != 'start':
        parser.error('--replace requires start')
    os.chdir(ROOT)
    if (ROOT.parent / '.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent / '.hf_home'))
    if args.action == 'summary':
        summary()
    elif args.action == 'start':
        launch(args.replace, args.skip)
    elif args.action == 'run':
        worker()
    else:
        target_run()
