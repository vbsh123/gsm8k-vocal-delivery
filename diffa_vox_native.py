"""Voxtral priority rerun. Keep all original answers, vectors and scorers intact."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZipFile

from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, release_file

OUT = ROOT / 'outputs/diffa-vox-native-512'
GRADE = OUT / 'grader/bin/python'
BBH = 'bbh_multistep'
MATH = 'math500'
HARNESS = 'd6de81643928d653435c431bae19945d41d32520'
# Anchor to the exact original plans in diffa-reasoning-transfer.zip on Vox.
PLANS = {
    BBH: 'dee8e92f3878f5bd1796a1c9e8e914b7bef4c4a9f1330953f96f102516294cea',
    MATH: '081dc0a8bb7f1b137278351cb9e438a990b35476ec45911fe1097e6b96d2609e',
}
ARMS = ('neutral', 'natural-angry', 'steered-angry')
PREFIX = ('Solve the math problem below. Give concise step-by-step reasoning with only the '
          'necessary calculations. If the question asks for a total, compute that total. ')
PROMPTS = {
    BBH: PREFIX + 'End with exactly one line in this format: The answer is <number>. '
                  'Replace <number> with the final number and keep the period.',
    MATH: PREFIX + r'End with exactly one line in this format: \boxed{<answer>}. '
                   'Replace <answer> with your final answer in LaTeX.',
}


def read(path):
    return json.loads(path.read_bytes())


def grade(task, ids, responses):
    """Feed the original response strings to the installed task. No local answer parsing."""
    plan = read(OUT/task/'plan.json')
    if len(ids) != len(responses) or len(set(ids)) != len(ids) or not set(ids) <= set(plan['test_ids']):
        raise ValueError('Invalid held-out rows')
    if task == BBH:
        from v2.scoring import HarnessTaskScorer
        scorer = HarnessTaskScorer('bbh_cot_zeroshot_multistep_arithmetic_two', OUT/task/'release')
        docs = [dict(input=plan['bank'][q]['question'], target=plan['bank'][q]['answer']) for q in ids]
        results = scorer.score(responses, docs)
        return [{key: values[i]['correct'] for key, values in results.items()} for i in range(len(ids))]
    from datasets import Dataset
    from lm_eval.tasks.minerva_math import utils
    path = OUT/'math500.jsonl'
    if digest(path) != plan['sha256']:
        raise ValueError('MATH-500 references changed')
    data = [json.loads(line) for line in path.read_bytes().splitlines()]
    docs = utils.process_docs(Dataset.from_list([data[int(q.split('_')[-1])] for q in ids]))
    scores = []
    for q, doc, text in zip(ids, docs, responses, strict=True):
        if doc['problem'] != plan['bank'][q]['question']:
            raise ValueError(f'Wrong MATH-500 reference {q}')
        # The released task also computes an exact match tied to a different prompt.
        scores.append({'math_verify': utils.process_results(doc, [text])['math_verify']})
    return scores


def grade_batch(task, ids, responses):
    result = subprocess.run([GRADE, '-Es', __file__, '_grade', task],
                            input=json.dumps([ids, responses]), text=True, stdout=subprocess.PIPE,
                            check=True, timeout=1800)
    rows = json.loads(result.stdout)
    expected = {'math_verify'} if task == MATH else {'strict-match', 'flexible-extract'}
    if len(rows) != len(ids) or any(set(r) != expected or not set(r.values()) <= {0, 1} for r in rows):
        raise ValueError('Unexpected harness output')
    return rows


def prepare():
    from diffa_reasoning_extra import ExtraRun
    from diffa_transfer_six import BUNDLE, WAV_HASHES

    class NativeRun(ExtraRun):
        @property
        def root(self):
            return OUT/self.task

        def score(self, answers, live=False):
            return grade_batch(self.task, [a['record']['question_id'] for a in answers],
                               [a['response'] for a in answers])

    paths = {}
    runs = []
    with ZipFile(BUNDLE) as z:
        for style in ('neutral', 'angry'):
            clip = z.read(style+'.wav')
            if sha256(clip).hexdigest() != WAV_HASHES[style]:
                raise ValueError('Wrong recording '+style)
            paths[style] = OUT/'clips'/(style+'.wav')
            atomic_bytes(paths[style], clip)
        tasks = json.loads(z.read('reason.json'))['tasks']
        for task, expected in PLANS.items():
            plan = tasks[task]['plan']
            if sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != expected:
                raise ValueError(f'Unexpected original {task} plan')
            if task == MATH:
                release_file(OUT/'math500.jsonl', plan['source'], plan['sha256'])
                del plan['grader']
            plan.update(instruction=PROMPTS[task], source_plan=expected, harness=HARNESS,
                        evaluation='minerva_math500/math_verify' if task == MATH
                        else 'bbh_cot_zeroshot_multistep_arithmetic_two')
            freeze(OUT/task/'plan.json', plan)
            runs.append(NativeRun(task, plan, paths))
    return runs


def install_grader():
    marker = OUT/'grader/versions.json'
    packages = [f'https://codeload.github.com/EleutherAI/lm-evaluation-harness/tar.gz/{HARNESS}',
                'datasets==3.2.0', 'evaluate==0.4.3', 'nltk==3.9.2', 'pyarrow==19.0.1',
                'numpy==1.26.4', 'math-verify==0.8.0', 'antlr4-python3-runtime==4.11.1',
                'sympy==1.14.0']
    if not marker.exists() or not GRADE.exists():
        print('Installing a separate CPU grading environment.')
        subprocess.run([sys.executable, '-I', '-m', 'venv', GRADE.parents[1]], check=True)
        subprocess.run([GRADE, '-I', '-m', 'pip', 'install', '--no-compile', '--no-cache-dir',
                        '--timeout', '120', *packages], check=True)
        subprocess.run([GRADE, '-I', '-m', 'pip', 'check'], check=True)
        atomic_bytes(OUT/'grader-packages.txt', subprocess.check_output([GRADE, '-I', '-m', 'pip', 'freeze']))
        freeze(marker, packages)
    if read(marker) != packages:
        raise ValueError('Grader dependencies changed')


def preflight(runs):
    for run in runs:
        q = run.plan['test_ids'][0]
        answer = run.plan['bank'][q]['answer']
        text = 'The answer is '+answer+'.' if run.task == BBH else r'\boxed{'+answer+'}'
        result, = grade_batch(run.task, [q], [text])
        if not all(result.values()):
            raise ValueError(f'{run.task} reference failed preflight: {result}')
        print(run.task, len(run.plan['collection_ids']), 'fit /', len(run.plan['test_ids']),
              'test, grader ready.', run.plan['instruction'])


def finished(task, arm):
    folder = OUT/task/arm
    n = len(read(OUT/task/'plan.json')['test_ids'])
    return (all((folder/name).is_file() for name in ['paired-summary.json', 'metrics.json', 'scores.jsonl'])
            and len(list((folder/'answers').glob('*.json'))) == n
            and len(read(folder/'metrics.json')) == n)


def summary():
    from v2.utils import read_rows
    print('DIFFA-2 written, Angry L31 +1, 512 tokens, seed 42. Unadjusted paired tests.')
    total = 0
    for task, n in [(BBH, 125), (MATH, 250)]:
        for arm in ARMS:
            folder = OUT/task/arm
            if arm == 'steered-angry':
                print(f"  fit {len(list((folder/'pairs').glob('*.pt')))}/{n}")
            count = len(list((folder/'answers').glob('*.json')))
            total += count
            print(task, arm, f'{count}/{n}')
            if count != n or not finished(task, arm):
                continue
            metrics = [r['metrics'] for r in read_rows(folder/'scores.jsonl')]
            for key in metrics[0]:
                print(f'  {key} {sum(r[key] for r in metrics)/n:.1%}')
            for ref, stats in read(folder/'paired-summary.json').items():
                for key, s in stats.items():
                    print(f"  vs {ref} {key} {s['gain_pp']:+.2f} pp, p={s['mcnemar_exact_p']:.5g}")
    print(f'{total}/1125 answers. Log at {OUT}/run.log')


def is_vox_worker(proc, portable, launch):
    expected = [b'-u', os.fsencode(ROOT/'diffa_transfer_six.py'), b'run', b'--host', b'vox']
    return ((proc/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')[1:] == expected
            and (proc/'cwd').resolve() == portable.resolve()
            and any(f.resolve() == launch.resolve() for f in (proc/'fd').iterdir()))


def pause_transfer(portable, launch):
    """Signal only the matching split worker via a PID handle, never the grader or other jobs."""
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if not is_vox_worker(proc, portable, launch):
                continue
            fd = os.pidfd_open(int(proc.name))
            try:
                if not is_vox_worker(proc, portable, launch):
                    continue
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                print('Paused Vox split PID', proc.name, 'at the last saved answer.')
                return True
            finally:
                os.close(fd)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return False


def worker():
    import torch
    from src.fast_dllm import diffa_generate as decoder
    from diffa_transfer_six import OLD, OUT as six, PORT
    from v2.diffa import Diffa

    if read(six/'assignment.json')['host'] != 'vox':
        raise ValueError('Only run this queue on the Voxtral split host.')
    runs = prepare()
    if all(finished(t, a) for t in PLANS for a in ARMS):
        return summary()
    install_grader()
    preflight(runs)
    print('Preflight passed. Taking priority over the Vox split only.')
    resume = pause_transfer(PORT, six/'launch.lock')
    try:
        # Hold the transfer launch slot through the entire rerun, including CPU grading.
        with lock(six/'launch.lock', wait=True), lock(OLD/'launch.lock', wait=True), \
                lock(OLD/'worker.lock', wait=True), gpu(), \
                lock(PORT/'outputs/jenny-task-vectors.lock', wait=True), torch.inference_mode():
            with patch('v2.diffa.model_revisions', return_value=runs[0].plan['settings']['checkpoint']):
                model = Diffa(512, 'answer')
            for run in runs:
                if model.settings != run.plan['settings']:
                    raise ValueError('DIFFA checkpoint or settings changed')
                for arm in ARMS:
                    if not finished(run.task, arm):
                        print('Starting', run.task, arm)
                        run.generate(model, decoder, arm)
        summary()
        print('Both priority tasks complete.')
    finally:
        if resume:
            print('Requeuing Vox transfers from saved answers.')
            subprocess.run(['bash', ROOT/'setup_diffa_mix.sh', 'vox-split'], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'summary', '_grade'])
    parser.add_argument('task', nargs='?', choices=list(PLANS))
    args = parser.parse_args()
    if args.action == '_grade':
        json.dump(grade(args.task, *json.load(sys.stdin)), sys.stdout)
    elif args.action == 'summary':
        summary()
    else:
        with lock(OUT/'worker.lock'):
            worker()
