"""Alternate written BBH and MMLU tasks on the original DIFFA-2 host."""
import argparse
from collections import deque
from pathlib import Path
import json
import os
import random
import re
import string
import time

from diffa_reasoning_extra import ARMS, ExtraRun, divergence, read
from v2.benchmarks.bbh import REVISION
from v2.scoring import HarnessTaskScorer
from v2.utils import ROOT, digest, freeze, gpu, lock, release_file

OUT = ROOT / 'outputs/diffa-bbh-mmlu-written-512'
ROUND2 = ROOT / 'outputs/diffa-bbh-mmlu-round2-written-512'
FOLLOWUP = ROOT / 'outputs/diffa-bbh-mmlu-emotions-written-512'
TASKS = ('tracking_shuffled_objects_three_objects', 'philosophy')
STYLES = ('happy', 'sad', 'terrified')
MMLU_REV = 'c30699e8356da336a370243923dbaf21066bb9fe'
BBH = {
    'tracking_shuffled_objects_five_objects': (250, '2063a46a4fb484236ed4310523606543a3e1dd4a4dc34eda65d407910ece25a5'),
    'temporal_sequences': (250, '92a1189faaa84aacc4c405aaa13f13f48c2992eb884772eedb622505252baef5'),
    'reasoning_about_colored_objects': (250, '0a8850cf95166020fce7a78244026ceedd7ea839302471512b4f8744e85a6a49'),
    'sports_understanding': (248, '63ca262858f6176864515cd8cf53cdaa40839ebecc155b726d77930855d167bf'),
}
MMLU = {
    'formal_logic': (126, 'a9f917e01461be6ef71bf32248bf10c3a0580d2fef641255b265131bf29d876c'),
    'logical_fallacies': (163, '87eefcf75ec88f69379d848bddab3f8936e4d340ef1e51498c334c5a76031fe7'),
    'moral_scenarios': (895, 'e21cc9d8f5a1898bd4bb080fa5dad2474f67f27ca98d3c7bb8c7f529ea32a9f4'),
    'professional_law': (1534, '81cfdb63639fe7839da36aa1156e3f772a4521d532027d2c56f1db8fb30c6c7c'),
}
ORDER = tuple(t for pair in zip(BBH, MMLU, strict=True) for t in pair)
BBH2 = {
    'web_of_lies': (250, '3e60323f8514a107fdb4edf35f8832a9171c5a09c0eaa47823559de905e8ab8b'),
    'tracking_shuffled_objects_three_objects': (250, '546cc7bf10c6a01a6a4c17ae28a4966485f21f29fd5d111f37858ec78e354f6b'),
    'disambiguation_qa': (250, 'cf06df9ebf911b883671cb1b35d3fbd1a1c306b19b9e9a012407e596c85fe8c6'),
}
MMLU2 = {
    'professional_psychology': (609, '91529edc6760dbe5bfa41e9190021041499a15f332f5af8d9bffc9fb252116b9'),
    'philosophy': (311, '51a6715bca767d89652f782825610b7acd22dd5feb9331dce53cb52a772e4d22'),
    'high_school_psychology': (534, '9df4a744eb6faa12bb359df1f808c0461c055f240b998a9ec9d97b1c4e49a958'),
}
ORDER2 = tuple(t for pair in zip(BBH2, MMLU2, strict=True) for t in pair)
ALL_BBH = BBH | BBH2
CS_TASK = 'high_school_computer_science'
COLLEGE_CS_TASK = 'college_computer_science'
PHYSICS_TASK = 'conceptual_physics'
EE_TASK = 'electrical_engineering'
SCREENS = {
    'cs': (CS_TASK, 'High School Computer Science'),
    'college-cs': (COLLEGE_CS_TASK, 'College Computer Science'),
    'physics': (PHYSICS_TASK, 'Conceptual Physics'),
    'ee': (EE_TASK, 'Electrical Engineering'),
}


def screen_out(screen):
    return ROOT / f'outputs/diffa-mmlu-{screen}-written-512'


ALL_MMLU = MMLU | MMLU2 | {
    EE_TASK: (145, '3df176cabbd13a1315d7312f37ffec139f1cf51fc4ea3407b5293a00ac325570'),
    PHYSICS_TASK: (232, 'c66a861048a25f96baa59517b613c3ed1a26abf4d7717ae5aab2da29bac7fa70'),
    COLLEGE_CS_TASK: (100, '08b79916057e75938a2a0d5ceb10c517cf923580e6058af48b1b7b3f7a52c5b8'),
    CS_TASK: (100, '6e1b210896afc60f2ea3a1b011733b86dedd74690adce6ff0893346089f83252'),
}
CHOICE = ('Solve the problem below. Give concise step-by-step reasoning. End with exactly one '
          'plain-text line in this format: The answer is (<letter>). Replace <letter> with the '
          'correct option letter.')
SPORTS = ('Decide whether the sentence below is plausible. Give concise step-by-step reasoning. '
          'End with exactly one plain-text line: The answer is yes. or The answer is no.')
YES_NO = {
    'sports_understanding': SPORTS,
    'web_of_lies': ('Solve the problem below. Give concise step-by-step reasoning. '
                    'End with exactly one plain-text line: The answer is yes. or The answer is no.'),
}


def source(task):
    if task in ALL_BBH:
        url = f'https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/{REVISION}/bbh/{task}.json'
        return url, task+'.json', *ALL_BBH[task]
    url = f'https://huggingface.co/datasets/cais/mmlu/resolve/{MMLU_REV}/{task}/test-00000-of-00001.parquet'
    return url, task+'.parquet', *ALL_MMLU[task]


def examples(task, data):
    if task in ALL_BBH:
        for i, row in enumerate(json.loads(data)['examples']):
            text, gold = row['input'], row['target']
            if task in YES_NO:
                gold = gold.lower()
                if gold not in ('yes', 'no'):
                    raise ValueError(f'Invalid yes/no label on {task} row {i}')
            else:
                options = text.rsplit('\nOptions:\n', 1)[1]
                labels = re.findall(r'^\([A-Z]\)', options, re.M)
                if gold not in labels or labels != [f'({c})' for c in string.ascii_uppercase[:len(labels)]]:
                    raise ValueError(f'Invalid choices on {task} row {i}')
            yield f'bbh_{task}_{i:04d}', text, gold
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq
        for i, row in enumerate(pq.read_table(pa.BufferReader(data)).to_pylist()):
            choices = row['choices']
            # The pinned EE split repeats one distractor in a fit-only question.
            repeated_distractor = (task == EE_TASK and i == 21 and row['answer'] == 1
                                   and choices == ['0.015 joule.', '0.15 joule.', '0.015 joule.', '1.15 joule.'])
            if (row['subject'] != task or len(choices) != 4 or row['answer'] not in range(4)
                    or (len(set(choices)) != 4 and not repeated_distractor) or not all(c.strip() for c in choices)):
                raise ValueError(f'Invalid MMLU row {task} {i}')
            options = '\n'.join(f'({c}) {s}' for c, s in zip('ABCD', choices, strict=True))
            yield f"mmlu_{task}_{i:04d}", row['question']+'\nOptions:\n'+options, '('+'ABCD'[row['answer']]+')'


def split(task, data):
    bank, seen, excluded, targets = {}, {}, {}, {}
    for q, question, gold in examples(task, data):
        key = ' '.join(question.casefold().split())
        if task in MMLU2:
            # Some psychology items differ only in apostrophes or final periods.
            # Normalize for duplicate detection only, preserving the released prompt.
            key = '\n'.join(' '.join(line.casefold().split()).replace('’', "'").rstrip('.')
                            for line in question.splitlines())
        target = gold
        if task == PHYSICS_TASK:
            # Three stems recur. One repeats the answer at a different letter.
            stem, options = question.rsplit('\nOptions:\n', 1)
            key = ' '.join(stem.casefold().split()).rstrip('.')
            choice = options.split('\n(')[ord(gold[1]) - ord('A')].split(') ', 1)[1]
            target = ' '.join(choice.casefold().split()).rstrip('.')
        if key in seen:
            if targets[key] != target:
                raise ValueError(f'Conflicting answers at {q}')
            excluded[q] = seen[key]
            continue
        seen[key] = q
        targets[key] = target
        bank[q] = dict(question=question, answer=gold)
    if len(bank) != source(task)[2]:
        raise ValueError(f'Wrong size for {task}')
    ids = sorted(bank)
    random.Random(42).shuffle(ids)
    fit, test = ids[:len(ids)//2], ids[len(ids)//2:]
    def stems(group):
        return {' '.join(bank[q]['question'].rsplit('\nOptions:\n', 1)[0].casefold().split()) for q in group}
    if stems(fit) & stems(test):
        raise ValueError(f'Repeated question across splits in {task}')
    for q in fit:
        del bank[q]['answer']
    return dict(bank=bank, collection_ids=fit, test_ids=test, excluded=excluded)


def last_line(response):
    lines = response.strip().splitlines()
    return lines[-1] if lines else ''


def format_ok(task, item, response):
    line = last_line(response)
    if task in YES_NO:
        return line in ('The answer is yes.', 'The answer is no.')
    match = re.fullmatch(r'The answer is (\([A-Z]\))\.', line)
    return bool(match and '\n'+match[1]+' ' in item['question'])


def mmlu_score(item, response):
    """Generated-answer MMLU. A letter in the middle of reasoning is insufficient."""
    line = last_line(response)
    valid = format_ok('mmlu', item, response)
    cleaned = re.sub(r'[*_\x60]', '', line).strip()
    match = re.fullmatch(r'(?:(?:the |final )?answer(?: is|:)?\s*|option\s+)?'
                         r'(?:\(([A-D])\)|([A-D]))[.!]?', cleaned, re.I)
    prediction = (match[1] or match[2]).upper() if match else ''
    if not prediction:
        ending = re.search(r'\(([A-D])\)[.!]?$', cleaned, re.I)
        if ending:
            prediction = ending[1].upper()
    if not prediction:
        options = item['question'].rsplit('\nOptions:\n', 1)[1].split('\n(')
        for label, text in zip('ABCD', options, strict=True):
            choice = text.split(') ', 1)[1].strip().casefold().rstrip('.')
            if cleaned and cleaned.casefold().rstrip('.') == choice:
                prediction = label
                break
    correct = prediction == item['answer'][1]
    return {'strict-match': valid and correct, 'flexible-extract': correct, 'format-compliant': valid}


class BBHScorer(HarnessTaskScorer):
    """Load the task-specific release without changing the frozen v2 scoring module."""
    def __init__(self, task, cache):
        import lm_eval
        from lm_eval.tasks._yaml_loader import load_yaml
        folder = Path(lm_eval.__file__).parent/'tasks/bbh/cot_zeroshot'
        config = folder/(task+'.yaml')
        self.config = load_yaml(config)
        self.task_name = 'bbh_cot_zeroshot_'+task
        if self.config['task'] != self.task_name:
            raise ValueError('Unexpected BBH task')
        freeze(cache/'scorer.json', dict(task=self.task_name, version=lm_eval.__version__,
               files={p.name: digest(p) for p in (config, folder/'utils.py', folder/'_cot_zeroshot_template_yaml')}))


class AlternatingRun(ExtraRun):
    def report(self, stats):
        # Retain the standalone-line diagnostic in saved records for audits and resume.
        if self.task in ALL_BBH:
            stats = {ref: {key: value for key, value in scores.items() if key != 'format-compliant'}
                     for ref, scores in stats.items()}
        super().report(stats)

    @property
    def root(self):
        if 'emotion' in self.plan:
            return FOLLOWUP/self.plan['emotion']/self.task
        return OUT/self.task

    @property
    def jobs(self):
        return [arm for arm in self.arms if arm != 'neutral' or 'emotion' not in self.plan]

    def score(self, answers, live=False):
        items = [self.plan['bank'][a['record']['question_id']] for a in answers]
        responses = [a['response'] for a in answers]
        if self.task in ALL_MMLU:
            return [mmlu_score(item, s) for item, s in zip(items, responses, strict=True)]
        docs = [dict(input=item['question'], target=item['answer']) for item in items]
        scores = BBHScorer(self.task, self.root).score(responses, docs)
        return [{**{k: v[i]['correct'] for k, v in scores.items()},
                 'format-compliant': format_ok(self.task, items[i], s)} for i, s in enumerate(responses)]


def original_plan(task, ref, folder):
    url, name, _, checksum = source(task)
    data = release_file(folder/'sources'/name, url, checksum)
    return dict(**split(task, data), task=task, source=url, sha256=checksum,
                instruction=YES_NO.get(task, CHOICE),
                placement='flipped', seed=42, settings=dict(ref.settings, budget=512),
                audio={s: digest(ref.paths[s]) for s in ('neutral','angry')},
                arms={a: list(spec) for a,spec in ARMS.items()},
                fit='first-eligible-proposal-difference-v1', history='neutral',
                group='answer', schedule='all', layer=31, strength=1, scorer='bbh-harness-mmlu-generated-v1')


def controls(task, ref):
    """Reconstruct the round-two protocol and check the exact neutral test records."""
    plan = original_plan(task, ref, ROUND2)
    source = ROUND2/task
    if read(source/'plan.json') != plan:
        raise ValueError(f'Round-two split, prompts, recordings or settings changed for {task}')
    protocol = source/'neutral/protocol.json'
    if read(protocol) != dict(plan=digest(source/'plan.json'), arm='neutral', sign=None):
        raise ValueError(f'Unexpected neutral protocol for {task}')
    receipt = digest(protocol)
    rows = AlternatingRun(task, plan, ref.paths).rows('test_ids')
    scores = {}
    with (source/'neutral/scores.jsonl').open() as f:
        for r, line in zip(rows, f, strict=True):
            answer = json.loads(line)
            if (answer['record'] != r or answer['protocol'] != receipt or answer['vector'] is not None
                    or not isinstance(answer['response'], str)):
                raise ValueError(f'Incompatible neutral record for {task} {r["question_id"]}')
            scores[r['question_id']] = answer['metrics']
    if scores != read(source/'neutral/metrics.json'):
        raise ValueError(f'Neutral scores changed for {task}')
    return plan, scores


def followup_runs(ref):
    originals = {t: controls(t, ref) for t in TASKS}
    for emotion in STYLES:
        for task in TASKS:
            original, scores = originals[task]
            arms = {'neutral': ['neutral', None], 'natural-'+emotion: [emotion, None],
                    'steered-'+emotion: ['neutral', emotion]}
            plan = dict(original, emotion=emotion, arms=arms,
                        audio={s: digest(ref.paths[s]) for s in ('neutral', emotion)},
                        neutral_source=digest(ROUND2/task/'neutral/scores.jsonl'))
            run = AlternatingRun(task, plan, ref.paths)
            freeze(run.root/'neutral/metrics.json', scores)
            if task in ALL_BBH:
                freeze(run.root/'scorer.json', read(ROUND2/task/'scorer.json'))
            yield run


def prepare():
    ref = divergence.cohort('ifeval')
    if OUT == FOLLOWUP:
        runs = list(followup_runs(ref))
    else:
        runs = [AlternatingRun(t, original_plan(t, ref, OUT), ref.paths) for t in ORDER]
    for run in runs:
        plan = run.plan
        freeze(run.root/'plan.json', plan)
        print(f"{run.task} {plan.get('emotion', 'angry')}: {len(plan['collection_ids'])} fit / "
              f"{len(plan['test_ids'])} test, {len(plan['excluded'])} duplicates removed")
    if OUT == FOLLOWUP:
        print('Reusing round-two neutral scores. Only natural audio and +1 steering will run.')
    return runs


def uses_gpu_queue(folder):
    """The worker opens the GPU lock only after preflight, even when blocked on flock."""
    expected = [b'-u', os.fsencode(Path(__file__).resolve()), b'run']
    required = {folder/'start.lock', folder/'worker.lock', ROOT/'outputs/jenny-task-vectors.lock'}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args = (proc/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
            if args[1:] != expected or (proc/'cwd').resolve() != ROOT:
                continue
            if required.issubset(fd.resolve() for fd in (proc/'fd').iterdir()):
                return True
        except (FileNotFoundError, ProcessLookupError, PermissionError, NotADirectoryError):
            continue
    return False


def prioritize_screen(screen, label):
    """Promote a new or already waiting MMLU job over this checkout's emotion follow-up."""
    from diffa_ifeval_active_2k import stop_session
    script = str(Path(__file__).resolve())
    folder = screen_out(screen)
    with lock(folder/'priority.lock'):
        divergence.pilot.start(folder, script, label)
        if not uses_gpu_queue(FOLLOWUP):
            print('No Tracking 3 / Philosophy GPU worker to interrupt.')
            return
        deadline = time.monotonic() + 120
        while not uses_gpu_queue(folder):
            try:
                with lock(folder/'start.lock'):
                    print(f'{label} exited before requesting the GPU. Check {folder}/run.log')
                    return
            except BlockingIOError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Preflight incomplete. No interruption. Retry priority --{screen}.')
            time.sleep(0.5)
        if uses_gpu_queue(FOLLOWUP) and stop_session(FOLLOWUP, ['-u', script, 'run']):
            # The restarted child inherits the experiment selection. Wait on the screen's launch
            # lock before requesting the GPU, even if the screen worker fails or exits early.
            os.environ.pop('DIFFA_MMLU_SCREEN', None)
            os.environ['DIFFA_BBH_MMLU_EMOTIONS'] = '1'
            os.environ['DIFFA_WAIT_FOR_SCREEN'] = screen
            divergence.pilot.start(FOLLOWUP, script, f'Resume Tracking 3 and Philosophy after {label}')
            print(f'{label} has priority over the emotion follow-up. Saved work retained.')


def worker():
    import torch
    from src.fast_dllm import diffa_generate as decoder
    with lock(OUT/'worker.lock'):
        waiting = os.environ.get('DIFFA_WAIT_FOR_SCREEN')
        if OUT == FOLLOWUP and waiting in SCREENS:
            print('Waiting for the screen worker to exit before resuming saved emotion results.')
            with lock(screen_out(waiting)/'start.lock', wait=True):
                pass
        runs = prepare()
        for run in runs:
            row = run.rows('test_ids')[0]
            gold = run.plan['bank'][row['question_id']]['answer']
            result, = run.score([dict(record=row, response=f'The answer is {gold}.')])
            if not all(result.values()):
                raise ValueError(f'Scorer failed on {run.task}: {result}')
        pending = [(run, arm) for run in runs for arm in run.jobs
                   if not (run.root/arm/'paired-summary.json').exists()
                   or not (run.root/arm/'metrics.json').exists()
                   or len(run.answers(arm, live=True)) != len(run.plan['test_ids'])]
        if not pending:
            print(f'All {len(runs)} task/emotion pairs complete.')
            return
        print('Scorers ready. Waiting for GPU.')
        with gpu(), torch.inference_mode():
            model = divergence.Diffa(512, 'answer')
            for run, arm in pending:
                if model.settings != run.plan['settings']:
                    raise ValueError('DIFFA decoder or checkpoint mismatch')
                print(run.task, arm)
                run.generate(model, decoder, arm)
        print(f'All {len(runs)} task/emotion pairs complete.')


def summary():
    label = ', '.join(STYLES) if OUT == FOLLOWUP else 'Angry'
    print(f'DIFFA-2 written · {label} L31 ×+1 · 512 tokens · seed 42 · unadjusted paired McNemar')
    log = OUT/'run.log'
    if log.exists():
        with log.open(errors='replace') as f:
            # Old worker logs can contain unfiltered comparisons. Report them below instead.
            tail = [line for line in deque(f, maxlen=2) if not line.startswith('  vs ')]
            if tail:
                print(''.join(tail).strip())
    if OUT == FOLLOWUP:
        plans = [(t, OUT/e/t/'plan.json') for e in STYLES for t in TASKS]
    else:
        plans = [(t, OUT/t/'plan.json') for t in ORDER]
    total = done = scored = 0
    for task, path in plans:
        if not path.exists():
            print(task, 'not prepared')
            continue
        run = AlternatingRun(task, read(path), {})
        n = len(run.plan['test_ids'])
        for arm in run.jobs:
            folder = run.root/arm
            count = len(list((folder/'answers').glob('*.json')))
            total += n
            done += count
            if arm.startswith('steered-'):
                print(f"  fit {len(list((folder/'pairs').glob('*.pt')))}/{len(run.plan['collection_ids'])}")
            print(f'{task} {arm} {count}/{n}')
            marker = folder/'paired-summary.json'
            if marker.exists() and count == n:
                scored += 1
                run.report(read(marker))
            elif count and arm != 'neutral':
                run.evaluate(arm, run.answers(arm, live=True), live=True)
    if total:
        print(f'{done}/{total} answers ({done/total:.1%}), {scored} settings scored')
    print('Log:', log)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','start','priority','run','summary'])
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--emotions', action='store_true', help='Happy, Sad and Terrified on Tracking 3 and Philosophy')
    for flag, (_, name) in SCREENS.items():
        group.add_argument('--'+flag, dest='screen', action='store_const', const=flag,
                           help=f'Only MMLU {name}, Angry')
    group.add_argument('--round2', action='store_true', help='Run only the six follow-up benchmarks')
    args = parser.parse_args()
    action = args.action
    if action == 'priority' and not args.screen:
        parser.error('priority requires one of ' + ', '.join('--'+flag for flag in SCREENS))
    label = 'DIFFA alternating BBH and MMLU'
    # The detached launcher invokes the script with just "run".
    screen = args.screen
    if action == 'run' and not screen and not args.emotions and not args.round2:
        screen = os.environ.get('DIFFA_MMLU_SCREEN')
    if screen:
        task, name = SCREENS[screen]
        os.environ['DIFFA_MMLU_SCREEN'] = screen
        OUT = screen_out(screen)
        ORDER = (task,)
        label = f'DIFFA MMLU {name}'
    elif args.emotions or (action == 'run' and os.environ.get('DIFFA_BBH_MMLU_EMOTIONS') == '1'):
        os.environ['DIFFA_BBH_MMLU_EMOTIONS'] = '1'
        OUT = FOLLOWUP
        label = 'DIFFA Tracking 3 and Philosophy emotions'
    elif args.round2 or (action == 'run' and os.environ.get('DIFFA_BBH_MMLU_ROUND2') == '1'):
        os.environ['DIFFA_BBH_MMLU_ROUND2'] = '1'
        OUT = ROUND2
        ORDER = ORDER2
        label += ' round 2'
    os.chdir(ROOT)
    if (ROOT.parent/'.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent/'.hf_home'))
    if action == 'summary':
        summary()
    elif action == 'run':
        worker()
    else:
        prepare()
        if action == 'priority':
            prioritize_screen(screen, label)
        elif action == 'start':
            divergence.pilot.start(OUT, __file__, label)
