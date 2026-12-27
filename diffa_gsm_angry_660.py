"""Fill the missing natural Angry audio cell on the 660 original written GSM8K prompts."""
import argparse
import json
import os

import torch

import diffa_reasoning_divergence as original
from diffa_gsm_written_vanilla import report, show
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, read_rows, unique, write_json

OUT = ROOT / 'outputs/diffa-gsm8k-written-angry660'
ARM = 'audio-angry'


class AngryRun(original.Run):
    @property
    def root(self):
        return OUT

    def treatment(self, arm):
        if arm != ARM:
            raise ValueError('This run only generates Angry audio responses')
        return 'angry', None


def controls(run, source, arm):
    folder = source / arm
    protocol = folder / 'protocol.json'
    expected = dict(plan=digest(source / 'plan.json'), arm=arm,
                    sign=None if arm == 'neutral' else 'angry-neutral')
    if original.read(protocol) != expected:
        raise ValueError(f'Wrong control protocol for {arm}')
    receipt = digest(protocol)
    vector = None if arm == 'neutral' else digest(folder / 'direction.pt')
    rows = unique(read_rows(folder / 'scores.jsonl'), lambda r: r['record']['question_id'])
    if set(rows) != set(run.plan['test_ids']):
        raise ValueError(f'Incomplete control data for {arm}')
    result = []
    for record in run.rows('test_ids'):
        row = rows[record['question_id']]
        if row['protocol'] != receipt or row['vector'] != vector or row['record'] != record:
            raise ValueError(f'Control mismatch for {arm} on {record["question_id"]}')
        result.append(row)
    return result


def prepare():
    ref = original.divergence.cohort('ifeval')
    source = original.task_root('gsm8k')
    plan = original.make_plan('gsm8k', original.full_gsm8k(), dict(ref.settings, budget=512), ref.paths)
    if original.read(source / 'plan.json') != plan:
        raise ValueError('Original split, prompt, model or recordings changed')
    run = AngryRun('gsm8k', dict(plan, input_style='angry', strength=0, fit=None, layer=None), ref.paths)
    baselines = {a: controls(run, source, a) for a in ('neutral', 'angry')}
    freeze(OUT / 'plan.json', run.plan)
    freeze(OUT / ARM / 'protocol.json', dict(plan=digest(OUT / 'plan.json'), arm=ARM,
           controls={a: digest(source / a / 'scores.jsonl') for a in baselines}))
    return run, baselines


def check_scorer(run, baselines):
    for arm, rows in baselines.items():
        if run.score(rows) != [r['metrics'] for r in rows]:
            raise ValueError(f'Current scorer does not reproduce the original {arm} scores')


def evaluate(run, baselines, model):
    answers = run.answers(ARM, model)
    rows = [dict(a, metrics=m) for a, m in zip(answers, run.score(answers), strict=True)]
    results = {arm: report(rows, control) for arm, control in baselines.items()}
    atomic_bytes(OUT / ARM / 'scores.jsonl', ''.join(json.dumps(r) + '\n' for r in rows).encode())
    write_json(OUT / ARM / 'summary.json', results)
    summary()


def summary():
    folder = OUT / ARM
    count = len(list((folder / 'answers').glob('*.json')))
    print(f'DIFFA-2 written GSM8K, original reasoning prompt, Angry audio {count}/660')
    print(f'Log at {OUT / "run.log"}')
    if count == 660 and (folder / 'summary.json').exists():
        results = original.read(folder / 'summary.json')
        for arm, name in [('neutral', 'neutral'), ('angry', 'Angry steering')]:
            show(f'Angry audio vs {name}', results[arm])


def worker():
    with lock(OUT / 'worker.lock'):
        run, baselines = prepare()
        check_scorer(run, baselines)
        if len(run.answers(ARM, live=True)) == len(run.plan['test_ids']):
            evaluate(run, baselines, None)
            return
        print('Matched both original score sets. Waiting for the GPU.')
        with gpu(), torch.inference_mode():
            model = original.divergence.Diffa(512, 'answer')
            if model.settings != run.plan['settings']:
                raise ValueError('DIFFA checkpoint or decoding settings changed')
            evaluate(run, baselines, model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'run', 'check', 'summary'])
    action = parser.parse_args().action
    os.chdir(ROOT)
    if (ROOT.parent / '.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent / '.hf_home'))
    if action == 'summary':
        summary()
    elif action == 'run':
        worker()
    else:
        run, baselines = prepare()
        print(run.rows('test_ids')[0]['prompt'])
        if action == 'check':
            check_scorer(run, baselines)
            print('Verified the 660 original neutral and 660 steered answers.')
        else:
            original.divergence.pilot.start(OUT, __file__, 'DIFFA written GSM8K Angry audio 660')
