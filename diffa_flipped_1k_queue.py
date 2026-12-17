"""Run the 1k flipped strength, cross-task and cross-emotion comparisons on original DIFFA."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
from importlib import import_module
import json
import os
from statistics import mean
import subprocess
import sys

from run_queues import if_overnight as overnight
from run_queues.diffa_global_priority import GATE
from v2 import experiment
from v2.recordings import clip_path
from v2.scoring import paired, paired_mean
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, read_rows, write_json

OUT = overnight.OUTPUTS / 'diffa-flipped-1024-followup'
DATA = ROOT / 'data/diffa-flipped-1k'
TASKS = overnight.TASKS
EMOTIONS = overnight.EMOTIONS
PHASES = ('integers', 'halves', 'cross-task', 'cross-emotion')
read = overnight.read


def reference():
    with gzip.open(DATA / 'reference.json.gz', 'rt') as f:
        return json.load(f)


@dataclass(frozen=True)
class Arm:
    source: str
    target: str
    emotion: str
    style: str
    strength: float

    @property
    def folder(self):
        return OUT / self.target / 'steered' / f'{self.source}-{self.emotion}-on-{self.style}-x{self.strength:g}'


def selected_tasks(skip_ifbench):
    return tuple(t for t in TASKS if not skip_ifbench or t != 'ifbench')


def completion(skip_ifbench):
    return OUT / ('completed-without-ifbench.json' if skip_ifbench else 'completed.json')


def arms(phase, target, *, skip_ifbench=False):
    if skip_ifbench and target == 'ifbench':
        return
    for emotion in EMOTIONS:
        if phase in ('integers', 'halves'):
            for strength in ((-2, -1, 2) if phase == 'integers' else (0.5, -0.5, 1.5, -1.5)):
                yield Arm(target, target, emotion, 'neutral', strength)
        elif phase == 'cross-task':
            for source in selected_tasks(skip_ifbench):
                if source != target:
                    yield Arm(source, target, emotion, 'neutral', 1)
        elif phase == 'cross-emotion':
            for style in EMOTIONS:
                if style != emotion:
                    yield Arm(target, target, emotion, style, 1)
        else:
            raise ValueError(phase)


def prepare(*, skip_ifbench=False):
    refs = reference()
    for task in selected_tasks(skip_ifbench):
        run = OUT / task
        overnight.prepare('diffa', task, destination=run, budget=1024)
        plan = read(run / 'plan.json')
        split = read(run / 'split.json')
        if split != refs[task]['split'] or read(run / 'model.json')['checkpoint'] != refs[task]['checkpoint']:
            raise ValueError(f'{task}: the 1k split or checkpoint differs from the archived control')
        test = set(split['test_ids'])
        expected = {experiment.row_id(r) for r in plan['records'] if r['question_id'] in test}
        if expected != refs[task]['scores'].keys():
            raise ValueError(f'{task}: unmatched 1k natural controls')
    print('Verified selected 1k plans, carriers, splits and matched natural controls.', flush=True)


def previous_runs(task):
    # Existing v2 evaluations can live in separate queue roots on original DIFFA.
    for path in overnight.OUTPUTS.glob(f'*/{task}/plan.json'):
        run = path.parent
        if run.parent == OUT:
            continue
        plan = read(path)
        if (plan.get('benchmark'), plan.get('placement'), plan.get('model'), plan.get('budget')) == (
                task, 'flipped', 'diffa', 1024):
            yield run


def direction(task, emotion, ref):
    """Import the matching original fit, or resume collection using the same 1k recipe."""
    import numpy as np
    import torch
    run = OUT / task
    path = run / 'vectors' / f'{emotion}-L31-answer/direction.pt'
    split = ref['split']
    plan_hash = digest(run / 'plan.json')
    spec = dict(plan_sha256=plan_hash, benchmark=task, model='diffa', emotion=emotion,
                layer=31, group='answer', head=None, checkpoint=ref['checkpoint'], **split)
    archive = ref['vectors'][emotion]
    if not path.exists():
        raw = ROOT / 'outputs' / archive['folder'] / 'style-vectors.pt'
        artifact = None
        with np.load(DATA / 'directions.npz', allow_pickle=False) as bundle:
            key = f'{task}-{emotion}'
            if key in bundle:
                value = torch.from_numpy(bundle[key])
                artifact = archive['artifact']
            elif raw.is_file():
                obj = torch.load(raw, weights_only=True, map_location='cpu')
                artifact = digest(raw)
                if (obj['config_sha256'] != archive['config'] or obj['collection_ids'] != split['collection_ids']
                        or artifact != archive.get('artifact', artifact)):
                    raise ValueError(f'Original vector identity mismatch: {raw}')
                value = obj['vectors'][emotion]
        if not artifact:
            for previous in previous_runs(task):
                vp = previous / 'vectors' / path.parent.name / path.name
                if not vp.is_file() or not (previous / 'model.json').is_file():
                    continue
                prior = torch.load(vp, weights_only=True, map_location='cpu')
                if (read(previous / 'model.json') == read(run / 'model.json')
                        and prior.get('plan_sha256') == digest(previous / 'plan.json')
                        and all(prior.get(k) == v for k, v in spec.items() if k != 'plan_sha256')
                        and read(previous / 'plan.json')['records'] == read(run / 'plan.json')['records']
                        and all(digest(clip_path(previous, clip)) == overnight.natural.WAV_HASHES[req['style']]
                                for clip, req in read(previous / 'plan.json')['requests'].items())):
                    experiment.save_tensor(path, dict(spec, direction=prior['direction']))
                    print(f'Using previous 1k fit {vp}.', flush=True)
                    break
        if artifact:
            experiment.save_tensor(path, dict(spec, direction=value, legacy_sha256=artifact))
            print(f'Using archived {task} {emotion} 1k vector.', flush=True)
        elif not path.exists():
            print(f'Recovering the missing {task} {emotion} vector from its original 1k fit split.', flush=True)
            experiment.collect(run, read(run / 'plan.json'), split['collection_ids'], split['test_ids'],
                               emotion, 31, 'answer', None)
    obj = torch.load(path, map_location='cpu', weights_only=True)
    v = obj['direction']
    if (any(obj.get(k) != val for k, val in spec.items()) or v.shape != (4096,)
            or not v.isfinite().all() or v.norm() == 0):
        raise ValueError(f'Incompatible 1k fit: {path}')
    return obj, digest(path)


def old_transfers(a):
    """Historical flipped transfer and fractional-strength launchers with reusable responses."""
    if a.style == 'neutral' and a.emotion == 'angry':
        if a.source == 'mathif' and a.target in ('ifbench', 'mathif'):
            yield (f'diffa-mathif-angry-strengths-on-{a.target}', 'diffa-flipped-mathif-strength-transfer-v1',
                   f'mathif-angry-x{a.strength:g}')
        if a.source == 'pbif' and a.strength == 1:
            if a.target == 'ifbench':
                yield 'diffa-ifbench-flipped-pbif-angry-x1', 'diffa-flipped-pbif-to-ifbench-x1-v1', 'angry'
            if a.target == 'mathif':
                yield 'diffa-pbif-mathif-flipped-angry-x1', 'diffa-flipped-pbif-to-mathif-v1', 'angry'


def import_old(a, obj, meta, expected, receipt):
    artifact = obj.get('legacy_sha256')
    if not artifact:
        return
    for folder, protocol, label in old_transfers(a):
        base = ROOT / 'outputs' / folder
        if not (base / 'deliveries.jsonl').is_file():
            continue
        cfg = read(base / 'run_config.json')
        if (cfg.get('protocol') != protocol or cfg.get('vector_sha256') != artifact
                or cfg.get('model_revisions') != meta['checkpoint'] or cfg.get('max_new_tokens') != 1024
                or cfg.get('layer') != 31 or cfg.get('group') != 'answer'):
            continue
        scale = cfg.get('mathif_strengths', {}).get(label, cfg.get('strength'))
        if scale != a.strength:
            continue
        config_hash = digest(base / 'run_config.json')
        for old in read_rows(base / 'deliveries.jsonl'):
            if old.get('vector_style') != label:
                continue
            key = experiment.row_id(dict(old, order=old.get('order', '')))
            r = expected.get(key)
            if r is None:
                continue
            if (old['run_config_sha256'] != config_hash or old['vectors_sha256'] != artifact
                    or old['prompt'] != r['prompt'] or old['audio_sha256'] != overnight.natural.WAV_HASHES[a.style]
                    or old['steered_forwards'] < 1):
                raise ValueError(f'Historical answer failed its receipt check: {folder}/{key}')
            path = a.folder / 'answers' / (key + '.json')
            if not path.exists():
                write_json(path, dict(record=r, protocol=receipt, response=old['response'], reused_from=folder))


def import_v2(a, fit, expected, receipt):
    import torch
    for prior in previous_runs(a.target):
        if not (prior / 'model.json').is_file() or read(prior / 'model.json') != read(OUT / a.target / 'model.json'):
            continue
        for cfg in (prior / 'steered').glob('*/intervention.json'):
            spec = read(cfg)
            if any(spec.get(k) != v for k, v in dict(source_benchmark=a.source, emotion=a.emotion,
                    group='answer', layer=31, head=None, schedule='all', strength=a.strength).items()):
                continue
            if spec.get('input_style', 'neutral') != a.style:
                continue
            matched = False
            for source in previous_runs(a.source):
                f = source / 'vectors' / f'{a.emotion}-L31-answer/direction.pt'
                if f.is_file() and digest(f) == spec['vector_sha256']:
                    original = torch.load(f, weights_only=True, map_location='cpu')
                    if (original['checkpoint'] == fit['checkpoint'] and original['collection_ids'] == fit['collection_ids']
                            and torch.equal(original['direction'], fit['direction'])):
                        matched = True
                        break
            if not matched:
                continue
            plan_hash = digest(prior / 'plan.json')
            for k, r in expected.items():
                old = cfg.parent / 'answers' / (k + '.json')
                path = a.folder / 'answers' / old.name
                if old.is_file() and not path.is_file() and r['question_id'] in spec['target_ids']:
                    row = read(old)
                    if (row['plan_sha256'] != plan_hash or row['record'] != r or
                            row['audio_sha256'] != overnight.natural.WAV_HASHES[a.style]):
                        raise ValueError(f'Incompatible previous answer: {old}')
                    write_json(path, dict(record=r, protocol=receipt, response=row['response'], reused_from=str(old)))


def compare(metrics, reference_rows, answers):
    results = []
    for order in sorted({r['record']['order'] for r in answers}):
        pairs = [(reference_rows[experiment.row_id(r['record'])], m) for r, m in zip(answers, metrics, strict=True)
                 if r['record']['order'] == order]
        for key in pairs[0][0]:
            base = [b[key] for b, _ in pairs]
            edited = [e[key] for _, e in pairs]
            if isinstance(base[0], list):
                if any(len(b) != len(e) for b, e in zip(base, edited)):
                    raise ValueError('Different numbers of instructions on a paired prompt')
                base, edited = list(map(mean, base)), list(map(mean, edited))
                key += '_mean_per_prompt'
            stats = (paired(list(zip(base, edited))) if isinstance(base[0], bool)
                     else paired_mean([e-b for b, e in zip(base, edited)]))
            results.append(dict(order=order, metric=key, native=mean(base), steered=mean(edited), **stats))
    return results


def target_run(phase, task, *, skip_ifbench=False):
    refs = reference()
    jobs = list(arms(phase, task, skip_ifbench=skip_ifbench))
    if not jobs:
        return
    # Collect any absent direction before acquiring the generation GPU lease.
    vectors = {(s, e): direction(s, e, refs[s]) for s, e in dict.fromkeys((a.source, a.emotion) for a in jobs)}
    run_jobs(phase, task, OUT / task, jobs, refs[task], vectors, digest(DATA / 'reference.json.gz'))


def run_jobs(phase, task, run, jobs, ref, vectors, control_hash, *, import_previous=True):
    import torch
    from v2.diffa import Diffa
    plan = read(run / 'plan.json')
    settings = read(run / 'model.json')
    if plan['budget'] != 1024 or settings['budget'] != 1024:
        raise ValueError('Expected 1024 generation and fit tokens')
    test = set(ref['split']['test_ids'])
    paths = {key: clip_path(run, key) for key in plan['requests']}
    for key, path in paths.items():
        if digest(path) != overnight.natural.WAV_HASHES[plan['requests'][key]['style']]:
            raise ValueError(f'Carrier changed: {path}')
    source_plan = digest(run / 'plan.json')
    model = None
    with ExitStack() as stack, torch.inference_mode():
        for a in jobs:
            obj, vector_hash = vectors[a.source, a.emotion]
            records = {experiment.row_id(r): r for r in plan['records'] if r['question_id'] in test and r['style'] == a.style}
            freeze(a.folder / 'intervention.json', dict(**vars(a), plan=source_plan, budget=1024, group='answer',
                   layer=31, schedule='all', vector=vector_hash, control=control_hash))
            receipt = digest(a.folder / 'intervention.json')
            if import_previous:
                import_old(a, obj, ref, records, receipt)
                import_v2(a, obj, records, receipt)
            answers = []
            print(f'{phase} {task} {a.folder.name}: {sum((a.folder/"answers"/(k+".json")).is_file() for k in records)}/{len(records)} saved', flush=True)
            for k, r in records.items():
                path = a.folder / 'answers' / (k + '.json')
                if path.is_file():
                    ans = read(path)
                    if ans['protocol'] != receipt or ans['record'] != r or not isinstance(ans['response'], str):
                        raise ValueError(f'Incompatible saved answer: {path}')
                else:
                    if model is None:
                        stack.enter_context(gpu())
                        model = Diffa(1024, 'answer')
                        if model.settings != settings:
                            raise ValueError('1k checkpoint or decoder mismatch')
                    with model.steer(31, obj['direction'], a.strength):
                        response = model.generate(paths[r['clip']], r['prompt'])
                    ans = dict(record=r, protocol=receipt, **response)
                    write_json(path, ans)
                    if (len(answers)+1) % 10 == 0:
                        print(f'{a.folder.name}: {len(answers)+1}/{len(records)}', flush=True)
                answers.append(ans)
            marker = a.folder / 'paired-summary.json'
            if marker.is_file() and read(marker).get('protocol') == receipt and (a.folder/'scores.jsonl').is_file():
                continue
            benchmark = import_module('v2.benchmarks.' + task)
            metrics = benchmark.score(run / 'release', plan['bank'], [dict(r['record'], response=r['response']) for r in answers])
            stats = compare(metrics, ref['scores'], answers)
            atomic_bytes(a.folder / 'scores.jsonl', ''.join(json.dumps(dict(r, metrics=m))+'\n'
                         for r, m in zip(answers, metrics, strict=True)).encode())
            write_json(marker, dict(protocol=receipt, answers=len(answers), results=stats))


def execute(after=None, *, resume_2k=True, skip_ifbench=False):
    from diffa_ifeval_active_2k import stop_session
    flag = OUT / 'priority.requested'
    with lock(OUT / 'worker.lock'):
        marker = completion(skip_ifbench)
        complete = marker.exists() or completion(False).exists()
        tasks = selected_tasks(skip_ifbench)
        if complete and after is None:
            if flag.exists():
                flag.unlink()
            if resume_2k:
                overnight.start('diffa', 'active', 2)
            print('1k work already completed.', flush=True)
            return
        prepare(skip_ifbench=skip_ifbench)
        with lock(GATE, wait=True):
            flag.touch()
            stop_session(overnight.queue_folder('diffa', 'active', 2),
                         ['-u', '-m', 'run_queues.if_overnight', 'diffa', 'run', '--active-block', '--strength', '2'],
                         optional_suffix=('--finish-1k-first',))
            if not complete:
                for phase in PHASES:
                    for task in tasks:
                        print(f'Running {phase} on {task}.', flush=True)
                        cmd = [sys.executable, '-u', __file__, 'target', phase, task]
                        if skip_ifbench:
                            cmd.append('--skip-ifbench')
                        subprocess.run(cmd, cwd=ROOT, check=True)
                count = sum(1 for phase in PHASES for task in tasks
                            for _ in arms(phase, task, skip_ifbench=skip_ifbench))
                write_json(marker, dict(budget=1024, phases=list(PHASES), tasks=list(tasks), arms=count))
            if after is not None:
                after()
            flag.unlink()
            if resume_2k:
                overnight.start('diffa', 'active', 2)
                print('All 1k stages scored. Resumed the 2k active-block ×2 queue.', flush=True)
            else:
                print('Selected 1k stages scored. 2k remains paused.', flush=True)


def summary(*, skip_ifbench=False):
    refs = reference()
    for phase in PHASES:
        for t in selected_tasks(skip_ifbench):
            jobs = list(arms(phase, t, skip_ifbench=skip_ifbench))
            per_arm = len(refs[t]['split']['test_ids']) * (2 if t == 'pbif' else 1)
            done = sum((a.folder/'paired-summary.json').is_file() for a in jobs)
            n = sum(sum(1 for _ in (a.folder/'answers').glob('*.json')) for a in jobs)
            print(f'{phase} {t}: {n}/{per_arm*len(jobs)} answers, {done}/{len(jobs)} arms scored')
            for a in jobs:
                marker = a.folder / 'paired-summary.json'
                if marker.is_file():
                    metric = {'pbif':'constraints', 'mathif':'correct'}.get(t, 'strict_prompt')
                    for r in read(marker)['results']:
                        if r['metric'] == metric:
                            print(f"  {a.folder.name} {r['order']} {metric}: {r['native']:.1%} -> "
                                  f"{r['steered']:.1%} ({r['gain_pp']:+.2f} pp)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'run', 'target', 'summary'))
    parser.add_argument('phase', nargs='?', choices=PHASES)
    parser.add_argument('task', nargs='?', choices=TASKS)
    parser.add_argument('--skip-ifbench', action='store_true', help='Exclude IFBench sources and targets')
    args = parser.parse_args()
    if args.skip_ifbench and args.action not in ('target', 'summary'):
        parser.error('Use diffa_livebench_steering.py start --skip-ifbench for the combined queue')
    os.chdir(ROOT)
    if (ROOT.parent / '.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent / '.hf_home'))
    if args.action == 'start':
        from diffa_multiarith_angry_gap import start
        start(OUT, __file__, '1k flipped strengths and transfers')
    elif args.action == 'run':
        execute()
    elif args.action == 'summary':
        summary(skip_ifbench=args.skip_ifbench or (OUT / 'livebench/skip-ifbench').is_file())
    elif args.phase and args.task:
        target_run(args.phase, args.task, skip_ifbench=args.skip_ifbench)
    else:
        parser.error('target requires a phase and task')
