"""DIFFA-2 written transfer across three instruction and three reasoning benchmarks."""
import argparse
import gzip
import json
import os
import random
import re
import signal
import subprocess
import sys
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import diffa_mix as mix
from diffa_ifeval_pilots import OLD, PORT, REFERENCE, WAV_HASHES
from v2.experiment import row_id
from v2.scoring import numeric_equal
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, read_rows, write_json

REASON = {'gsm8k': (659, 660), 'bbh_multistep': (125, 125), 'math500': (250, 250)}
SIZES = {**mix.SIZES, **{k: v[1] for k, v in REASON.items()}}
OUT = OLD / 'six-task'
BUNDLE = ROOT.parent / 'diffa-reasoning-transfer.zip'


def schedule():
    # The original transfer queue already covers every IF-to-IF arm.
    for style in mix.STYLES:
        for source, target in permutations(SIZES, 2):
            if source in REASON or target in REASON:
                yield mix.Arm(target, source, style)


def owner(arm):
    # Keep every source/emotion fit on a single machine.
    if arm.first == 'terrified' or (arm.first == 'sad' and arm.source == 'math500'):
        return 'kimi'
    return 'vox'


def assigned(host):
    # The full schedule stays in plan.json so previous receipts remain valid.
    jobs = list(schedule())
    if not host:
        return jobs
    jobs = [a for a in jobs if owner(a) == host]
    jobs.sort(key=lambda a: not (a.source in mix.TASKS and a.target == 'gsm8k'))
    return jobs


def check_assignment(host, *, save=False):
    marker = OUT/'assignment.json'
    if marker.exists() and read(marker)['host'] != host:
        raise ValueError(f"Use the {read(marker)['host']}-split launcher on this host")
    if not host:
        return
    for arm in schedule():
        if owner(arm) != host and any((OUT/arm.name/'answers').glob('*.json')):
            raise ValueError(f'Already started here: {arm.name}. Do not start the other host.')
    if save:
        freeze(marker, dict(host=host, jobs=[a.name for a in assigned(host)]))


def replace_resume():
    """Explicit Vox handoff. Only signal the ad hoc worker holding the six-task lock."""
    expected = [b'-u', os.fsencode(ROOT/'resume_six.py'), b'run']
    def matches(proc):
        return ((proc/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')[1:] == expected
                and (proc/'cwd').resolve() == PORT.resolve()
                and any(f.resolve() == (OUT/'launch.lock').resolve() for f in (proc/'fd').iterdir()))

    def started(proc):
        return (proc/'stat').read_text().rsplit(')', 1)[1].split()[19]

    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if not matches(proc):
                continue
            pid = int(proc.name)
            if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
                fd = os.pidfd_open(pid)
                try:
                    if not matches(proc):
                        continue
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                finally:
                    os.close(fd)
            else:
                original = started(proc)
                if not matches(proc) or started(proc) != original:
                    continue
                os.kill(pid, signal.SIGTERM)
            print(f'Stopping resume_six.py PID {pid}. Saved answers retained.')
            return
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def read(path):
    return json.loads(path.read_text())


def arithmetic(gold, answer):
    """Portable frozen lm-eval GSM8K YAML filters. Check against saved harness scores at export."""
    strict = re.search(r'#### (\-?[0-9\.\,]+)', answer)
    matches = re.findall(r'(-?[$0-9.,]{2,})|(-?[0-9]+)', answer)
    flexible = ''.join(matches[-1]) if matches else '[invalid]'
    def clean(s):
        for pattern in (',', r'\$', r'(?s).*#### ', r'\.$'):
            s = re.sub(pattern, '', s)
        return s.lower()
    return {'strict-match': bool(strict and clean(strict[1]) == clean(gold)),
            'flexible-extract': clean(flexible) == clean(gold),
            'flexible-numeric': numeric_equal(flexible, gold.rsplit('####', 1)[-1].strip()),
            'format-compliant': bool(strict)}


def validate(task, plan, settings):
    fit, test = plan['collection_ids'], plan['test_ids']
    ids = sorted(plan['bank'])
    random.Random(42).shuffle(ids)
    if ((len(fit), len(test)) != REASON[task] or len(set(fit + test)) != len(fit + test)
            or fit + test != ids
            or plan['task'] != task or plan['settings'] != dict(settings, budget=512)
            or plan['placement'] != 'flipped' or plan['layer'] != 31 or plan['strength'] != 1
            or plan['group'] != 'answer' or plan['schedule'] != 'all' or plan['history'] != 'neutral'
            or plan['fit'] != 'first-eligible-proposal-difference-v1' or plan.get('seed', 42) != 42
            or any(plan['audio'][k] != WAV_HASHES[k] for k in ('neutral', 'angry'))):
        raise ValueError(f'Unexpected {task} split, decoder, fit or audio')
    if task == 'math500' and plan['grader'] != digest(ROOT/'diffa_math500_grade.py'):
        raise ValueError('MATH-500 grader changed')


def capture(task, folder, settings):
    import torch
    from diffa_reasoning_divergence import Run
    plan = read(folder/'plan.json')
    validate(task, plan, settings)
    rows = Run(task, plan, {}).rows('test_ids')
    controls, vectors = {}, {}
    for style in ('neutral', *mix.STYLES):
        if task != 'gsm8k' and style not in ('neutral', 'angry'):
            continue
        arm = style if task == 'gsm8k' or style == 'neutral' else 'steered-angry'
        root = folder/arm
        protocol = root/'protocol.json'
        sign = None if style == 'neutral' else style+'-neutral'
        if read(protocol) != dict(plan=digest(folder/'plan.json'), arm=arm, sign=sign):
            raise ValueError(f'Wrong protocol {root}')
        stamp = digest(protocol)
        vector = None
        if sign:
            stored = torch.load(root/'direction.pt', map_location='cpu', weights_only=True)
            v = stored['direction']
            if stored['protocol'] != stamp or v.shape != (4096,) or not v.isfinite().all() or not v.any():
                raise ValueError(f'Invalid direction {root}')
            vector = digest(root/'direction.pt')
            vectors[style] = dict(values=v.tolist(), sha256=vector, protocol=stamp)
        scores = []
        for row, item in zip(rows, read_rows(root/'scores.jsonl'), strict=True):
            if item['protocol'] != stamp or item['vector'] != vector or item['record'] != row:
                raise ValueError(f'Unmatched control in {root}')
            gold = plan['bank'][row['question_id']]['answer']
            if task != 'math500' and arithmetic(str(gold), item['response']) != item['metrics']:
                raise ValueError(f"Harness disagreement on {row['question_id']} in {arm}")
            scores.append(item['metrics'])
        controls['+'+style if sign else style] = scores
    return dict(plan=plan, bank=plan['bank'], rows=rows, controls=controls, vectors=vectors)


def pack():
    from diffa_reasoning_divergence import divergence, task_root
    ref = divergence.cohort('ifeval')
    roots = dict(gsm8k=task_root('gsm8k'),
                 bbh_multistep=ROOT/'outputs/diffa-reasoning-extra-512/bbh_multistep',
                 math500=ROOT/'outputs/diffa-reasoning-numeric-512/math500')
    tasks = {t: capture(t, root, ref.settings) for t, root in roots.items()}
    packet = dict(version=1, settings=ref.settings, tasks=tasks)
    tmp = BUNDLE.with_suffix('.zip.tmp')
    with ZipFile(tmp, 'w', ZIP_DEFLATED) as z:
        z.writestr('reason.json', json.dumps(packet))
        for style, expected in WAV_HASHES.items():
            if digest(ref.paths[style]) != expected:
                raise ValueError(f'Wrong recording {style}')
            z.write(ref.paths[style], style+'.wav')
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError('Failed archive verification')
    tmp.replace(BUNDLE)
    print(f'Verified 3 tasks, 6 vectors and 5 recordings. Copy {BUNDLE} to /workspace on Vox.')


def normalized(question):
    return ''.join(question.split("Let's think step by step")[0].casefold().split())


def overlap(tasks):
    """Find repeated questions in a source fit split and a target test split."""
    from v2.benchmarks import mathif
    bank = mathif.examples(OLD/'release/mathif')
    with gzip.open(REFERENCE, 'rt') as f:
        split = json.load(f)['mathif']['split']
    fits = {'mathif': {normalized(bank[q]['question']) for q in split['collection_ids']}}
    for task in REASON:
        data = tasks[task]
        fits[task] = {normalized(data['bank'][q]['question']) for q in data['plan']['collection_ids']}
    repeats = {}
    for src, dst in permutations(fits, 2):
        target = tasks[dst]
        ids = [r['question_id'] for r in target['rows']
               if normalized(target['bank'][r['question_id']]['question']) in fits[src]]
        if ids:
            repeats[src+'-to-'+dst] = ids
    return repeats


def prepare():
    packet = read(OLD/'inputs.json')
    if packet['version'] != 1 or packet['settings']['budget'] != 1024:
        raise ValueError('Expected the original DIFFA transfer package')
    for name, sha in packet['files'].items():
        if digest((PORT if name.startswith('outputs/') else ROOT) / name) != sha:
            raise ValueError(f'Wrong file {name}')
    with ZipFile(BUNDLE) as z:
        reason = json.loads(z.read('reason.json'))
        if reason['version'] != 1 or reason['settings'] != packet['settings'] or set(reason['tasks']) != set(REASON):
            raise ValueError('Mismatched transfer inputs')
        paths = {}
        for style, expected in WAV_HASHES.items():
            audio = z.read(style+'.wav')
            if sha256(audio).hexdigest() != expected:
                raise ValueError(f'Wrong {style} recording')
            paths[style] = OUT/'clips'/(style+'.wav')
            atomic_bytes(paths[style], audio)
    tasks = {**packet['tasks'], **reason['tasks']}
    for task in REASON:
        data = tasks[task]
        plan = data['plan']
        validate(task, plan, packet['settings'])
        expected = [dict(question_id=q, order='', style='neutral',
                         prompt=plan['instruction']+'\n\n'+plan['bank'][q]['question']) for q in plan['test_ids']]
        if data['rows'] != expected or data['bank'] != plan['bank']:
            raise ValueError(f'{task} prompts or answer key differ from the original plan')
    for task, size in SIZES.items():
        data = tasks[task]
        if (len(data['rows']) != size or len({row_id(r) for r in data['rows']}) != size
                or len(data['controls']['neutral']) != size or any(r['style'] != 'neutral' for r in data['rows'])):
            raise ValueError(f'Incorrect cohort {task}')
    repeats = overlap(tasks)
    plan = dict(version=1, seed=42, layer=31, strength=1, source=digest(OLD/'inputs.json'),
                reasoning=sha256(json.dumps(reason, sort_keys=True).encode()).hexdigest(),
                overlap=repeats, jobs=[a.name for a in schedule()])
    freeze(OUT/'plan.json', plan)
    print('Fit/test overlaps:', {k: len(v) for k,v in repeats.items()})
    return tasks, paths, packet['settings'], repeats, digest(OUT/'plan.json')


class MathIFGradingError(Exception):
    """Scoring failed after generation. Keep the complete arm pending."""


class GradingTimeout(MathIFGradingError):
    pass


def grade_mathif(bank, records):
    # The official grader manages SIGALRM itself. Bound the entire call externally.
    try:
        result = subprocess.run(
            [sys.executable, str(ROOT/'diffa_transfer_six.py'), '_grade-mathif'],
            input=json.dumps([bank, records]), text=True, stdout=subprocess.PIPE,
            check=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise GradingTimeout('MathIF grading exceeded 300 seconds') from exc
    except subprocess.CalledProcessError as exc:
        raise MathIFGradingError(f'MathIF subprocess failed: {exc}') from exc
    try:
        scores = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MathIFGradingError('Invalid JSON from MathIF grader') from exc
    if not isinstance(scores, list) or len(scores) != len(records) or not all(
            isinstance(row, dict) and {'hard', 'soft', 'correct'} <= row.keys() for row in scores):
        raise MathIFGradingError('Incomplete MathIF scores')
    return scores


def evaluate(task, data, responses):
    if task not in REASON:
        from importlib import import_module
        module = import_module('v2.benchmarks.'+task)
        records = [dict(r, response=s) for r,s in zip(data['rows'],responses,strict=True)]
        if task == 'mathif':
            return grade_mathif(data['bank'], records)
        return module.score(OLD/'release'/task, data['bank'], records)
    pairs = [(str(data['bank'][r['question_id']]['answer']), s)
             for r,s in zip(data['rows'],responses,strict=True)]
    if task == 'math500':
        import diffa_reasoning_extra as extra
        with patch.object(extra, 'OUT', OUT):
            return extra.math_grades(pairs)
    return [arithmetic(gold, answer) for gold,answer in pairs]


def fit(task, emotion, data, paths, model, decoder, stamp):
    from diffa_reasoning_divergence import Run, divergence
    if emotion in data['vectors']:
        return
    root = OUT/'fits'/task/emotion
    freeze(root/'protocol.json', dict(run=stamp, task=task, emotion=emotion, budget=512))
    receipt = digest(root/'protocol.json')
    run = Run(task, data['plan'], paths)
    v = divergence.collect(model, decoder, run, emotion, receipt, root=root)
    data['vectors'][emotion] = dict(values=v.tolist(), sha256=digest(root/'direction.pt'), protocol=receipt)


def progress(details=False, existing=False, host=None):
    plan = read(OUT/'plan.json')
    if (OUT/'assignment.json').exists():
        host = host or read(OUT/'assignment.json')['host']
        check_assignment(host)
    jobs = assigned(host)
    if host:
        print(f'{host} allocation · plan {digest(OUT/"plan.json")}')
    if existing:
        print('Existing IF transfers')
        with patch.object(mix, 'OUT', OLD):
            mix.progress(mix.schedule('transfer', '1/1'), plan['source'], True, details)
    with patch.object(mix, 'OUT', OUT), patch.object(mix, 'SIZES', SIZES):
        return mix.progress(jobs, digest(OUT/'plan.json'), True, details)


def ready_for_grading(arm):
    if arm.target != 'mathif':
        return False
    answers = OUT/arm.name/'answers'
    return all((answers/f'{i:03}.json').is_file() for i in range(1, SIZES['mathif'] + 1))


def run(host=None):
    tasks, paths, settings, repeats, stamp = prepare()
    check_assignment(host, save=True)
    pending = progress(host=host)
    if not pending:
        return
    # Preflight the isolated symbolic grader before taking the GPU.
    if any(a.target == 'math500' for a in pending):
        probe = tasks['math500']
        q = probe['rows'][0]['question_id']
        result, = evaluate('math500', dict(probe, rows=probe['rows'][:1]), ['#### '+probe['bank'][q]['answer']])
        if not all(result.values()):
            raise ValueError('Math-Verify preflight failed')
    deferred = []
    def process(arm, model):
        excluded = set(repeats.get(arm.source+'-to-'+arm.target, []))
        with patch.object(mix, 'OUT', OUT), patch.object(mix, 'WAV', paths['neutral']), patch.object(mix, 'evaluate', evaluate):
            try:
                mix.run_arm(arm, tasks, stamp, model, exclude=excluded)
            except MathIFGradingError as exc:
                print(f'{arm.name}: {exc}. Answers saved, scoring deferred.', flush=True)
                deferred.append(arm.name)

    # A previous grading crash must never block the next generation on restart.
    retry = [arm for arm in pending if ready_for_grading(arm)]
    remaining = [arm for arm in pending if arm not in retry]
    if remaining:
        generate(remaining, tasks, paths, settings, stamp, process)
    for arm in retry:
        print(f'Retrying {arm.name} on CPU from saved answers.', flush=True)
        process(arm, None)
    if deferred:
        raise SystemExit('Scoring still pending for ' + ', '.join(deferred))
    print('All assigned six-task transfers finished.')


def generate(pending, tasks, paths, settings, stamp, process):
    import torch
    from src.fast_dllm import diffa_generate as decoder
    from v2.diffa import Diffa

    print('Waiting for GPU.')
    with lock(OLD/'worker.lock', wait=True), gpu(), lock(PORT/'outputs/jenny-task-vectors.lock', wait=True), torch.inference_mode():
        with patch('v2.diffa.model_revisions', return_value=settings['checkpoint']):
            model = Diffa(1024, 'answer')
        if model.settings != settings:
            raise ValueError('Decoder changed')
        for arm in pending:
            model.budget = 512
            fit(arm.source, arm.first, tasks[arm.source], paths, model, decoder, stamp)
            model.budget = 512 if arm.target in REASON else 1024
            process(arm, model)


if __name__ == '__main__':
    if sys.argv[1:] == ['_grade-mathif']:
        import faulthandler
        from v2.benchmarks import mathif
        faulthandler.enable()
        faulthandler.dump_traceback_later(270)
        bank, records = json.load(sys.stdin)
        json.dump(mathif.score(OLD/'release/mathif', bank, records), sys.stdout)
        sys.exit(0)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['pack','plan','run','summary'])
    p.add_argument('--details', action='store_true')
    p.add_argument('--existing', action='store_true')
    p.add_argument('--host', choices=['vox', 'kimi'])
    p.add_argument('--replace-resume', action='store_true')
    args = p.parse_args()
    if args.replace_resume and (args.action != 'plan' or args.host != 'vox'):
        p.error('--replace-resume requires plan --host vox')
    if args.action == 'pack':
        pack()
    elif args.action == 'plan':
        jobs = assigned(args.host)
        fits = {(a.source, a.first) for a in jobs if a.source in ('math500', 'bbh_multistep') and a.first != 'angry'}
        print(len(jobs), 'transfers,', sum(SIZES[a.target] for a in jobs), f'answers · {len(fits)} fits · seed 42')
        if args.host or (BUNDLE.exists() and (OLD/'inputs.json').exists()):
            print('Plan', prepare()[-1])
            check_assignment(args.host)
            if args.replace_resume:
                replace_resume()
    elif args.action == 'run':
        run(args.host)
    elif (OUT/'plan.json').exists():
        progress(args.details, args.existing, args.host)
    else:
        print('Waiting for transfer inputs or startup. See', OUT/'run.log')
