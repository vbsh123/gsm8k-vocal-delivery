"""Alternate written BBH and MMLU tasks on the original DIFFA-2 host."""
import argparse
from collections import deque
from pathlib import Path
import json
import os
import random
import re
import string

from diffa_reasoning_extra import ARMS, ExtraRun, divergence, read
from v2.benchmarks.bbh import REVISION
from v2.scoring import HarnessTaskScorer
from v2.utils import ROOT, digest, freeze, gpu, lock, release_file

OUT = ROOT / 'outputs/diffa-bbh-mmlu-written-512'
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
ALL_MMLU = MMLU | MMLU2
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
            if (row['subject'] != task or len(choices) != 4 or row['answer'] not in range(4)
                    or len(set(choices)) != 4 or not all(c.strip() for c in choices)):
                raise ValueError(f'Invalid MMLU row {task} {i}')
            options = '\n'.join(f'({c}) {s}' for c, s in zip('ABCD', choices, strict=True))
            yield f"mmlu_{task}_{i:04d}", row['question']+'\nOptions:\n'+options, '('+'ABCD'[row['answer']]+')'


def split(task, data):
    bank, seen, excluded = {}, {}, {}
    for q, question, gold in examples(task, data):
        key = ' '.join(question.casefold().split())
        if task in MMLU2:
            # Some psychology items differ only in apostrophes or final periods.
            # Normalize for duplicate detection only, preserving the released prompt.
            key = '\n'.join(' '.join(line.casefold().split()).replace('’', "'").rstrip('.')
                            for line in question.splitlines())
        if key in seen:
            if bank[seen[key]]['answer'] != gold:
                raise ValueError(f'Conflicting answers at {q}')
            excluded[q] = seen[key]
            continue
        seen[key] = q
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
        return OUT/self.task

    def score(self, answers, live=False):
        items = [self.plan['bank'][a['record']['question_id']] for a in answers]
        responses = [a['response'] for a in answers]
        if self.task in ALL_MMLU:
            return [mmlu_score(item, s) for item, s in zip(items, responses, strict=True)]
        docs = [dict(input=item['question'], target=item['answer']) for item in items]
        scores = BBHScorer(self.task, self.root).score(responses, docs)
        return [{**{k: v[i]['correct'] for k, v in scores.items()},
                 'format-compliant': format_ok(self.task, items[i], s)} for i, s in enumerate(responses)]


def prepare():
    ref = divergence.cohort('ifeval')
    runs = []
    for task in ORDER:
        url, name, _, checksum = source(task)
        data = release_file(OUT/'sources'/name, url, checksum)
        plan = dict(**split(task, data), task=task, source=url, sha256=checksum,
                    instruction=YES_NO.get(task, CHOICE),
                    placement='flipped', seed=42, settings=dict(ref.settings, budget=512),
                    audio={s: digest(ref.paths[s]) for s in ('neutral','angry')},
                    arms={a: list(spec) for a,spec in ARMS.items()},
                    fit='first-eligible-proposal-difference-v1', history='neutral',
                    group='answer', schedule='all', layer=31, strength=1, scorer='bbh-harness-mmlu-generated-v1')
        run = AlternatingRun(task, plan, ref.paths)
        freeze(run.root/'plan.json',plan)
        print(f"{task}: {len(plan['collection_ids'])} fit / {len(plan['test_ids'])} test, "
              f"{len(plan['excluded'])} duplicates removed")
        runs.append(run)
    return runs


def worker():
    import torch
    from src.fast_dllm import diffa_generate as decoder
    with lock(OUT/'worker.lock'):
        runs = prepare()
        for run in runs:
            row = run.rows('test_ids')[0]
            gold = run.plan['bank'][row['question_id']]['answer']
            result, = run.score([dict(record=row, response=f'The answer is {gold}.')])
            if not all(result.values()):
                raise ValueError(f'Scorer failed on {run.task}: {result}')
        pending = [(run, arm) for run in runs for arm in ARMS
                   if not (run.root/arm/'paired-summary.json').exists()
                   or not (run.root/arm/'metrics.json').exists()
                   or len(run.answers(arm, live=True)) != len(run.plan['test_ids'])]
        if not pending:
            print(f'All {len(runs)} benchmarks complete.')
            return
        print('Scorers ready. Waiting for GPU.')
        with gpu(), torch.inference_mode():
            model = divergence.Diffa(512, 'answer')
            for run, arm in pending:
                if model.settings != run.plan['settings']:
                    raise ValueError('DIFFA decoder or checkpoint mismatch')
                print(run.task, arm)
                run.generate(model, decoder, arm)
        print(f'All {len(runs)} benchmarks complete.')


def summary():
    print('DIFFA-2 written · Angry L31 ×+1 · 512 tokens · seed 42 · unadjusted paired McNemar')
    log = OUT/'run.log'
    if log.exists():
        with log.open(errors='replace') as f:
            # Old worker logs can contain unfiltered comparisons. Report them below instead.
            tail = [line for line in deque(f, maxlen=2) if not line.startswith('  vs ')]
            if tail:
                print(''.join(tail).strip())
    for task in ORDER:
        path = OUT/task/'plan.json'
        if not path.exists():
            print(task, 'not prepared')
            continue
        run = AlternatingRun(task, read(path), {})
        n = len(run.plan['test_ids'])
        for arm in ARMS:
            folder = run.root/arm
            count = len(list((folder/'answers').glob('*.json')))
            if arm == 'steered-angry':
                print(f"  fit {len(list((folder/'pairs').glob('*.pt')))}/{len(run.plan['collection_ids'])}")
            print(f'{task} {arm} {count}/{n}')
            marker = folder/'paired-summary.json'
            if marker.exists() and count == n:
                run.report(read(marker))
            elif count and arm != 'neutral':
                run.evaluate(arm, run.answers(arm, live=True), live=True)
    print('Log:', log)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','start','run','summary'])
    parser.add_argument('--round2', action='store_true', help='Run only the six follow-up benchmarks')
    args = parser.parse_args()
    action = args.action
    label = 'DIFFA alternating BBH and MMLU'
    # The detached launcher invokes the script with just "run".
    if args.round2 or (action == 'run' and os.environ.get('DIFFA_BBH_MMLU_ROUND2') == '1'):
        os.environ['DIFFA_BBH_MMLU_ROUND2'] = '1'
        OUT = ROOT / 'outputs/diffa-bbh-mmlu-round2-written-512'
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
        if action == 'start':
            divergence.pilot.start(OUT, __file__, label)
