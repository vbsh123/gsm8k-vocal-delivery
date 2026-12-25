"""Written DIFFA-2 arithmetic with paired natural and steered angry conditions."""
import argparse
from collections import deque
import json
import os
import random
import re
import subprocess
import sys
from xml.etree import ElementTree

import torch

from diffa_reasoning_divergence import Run, divergence, gsm8k, read
from v2.scoring import paired
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, release_file, write_json

OUT = ROOT / 'outputs/diffa-reasoning-extra-512'
SOURCES = {
    'bbh_multistep': (
        'https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/'
        '9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh/multistep_arithmetic_two.json',
        'c9d5a6433c9b78256422a15c78463949c8bec8d85607aa28b52d7234ad4a8595', 250),
    'asdiv': (
        'https://raw.githubusercontent.com/chaochun/nlu-asdiv-dataset/'
        '8e2c7dbc00b3bae1a962be5170e37e291b00b688/dataset/ASDiv.xml',
        'ef8904068482919ac48c8eeaaf6df344b8a308ba66d048c2d4d87eab82dc4929', 2083),
}
NUMERIC_SOURCES = {
    'gsm1k': (
        'https://huggingface.co/datasets/ScaleAI/gsm1k/resolve/'
        'bc09569d09a614b9b530edc7f076fb214ac10493/data/test/data-00000-of-00001.arrow',
        'bf7b848f2badbdcb138d6fbc1f246a1902337ce4c00cc079e4f35baf8ed10764', 1205),
    'math500': (
        'https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/'
        '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl',
        '35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132', 500),
}
# (carrier, optional direction). Each task has its own independent fit.
ARMS = {'neutral': ('neutral', None), 'natural-angry': ('angry', None),
        'steered-angry': ('neutral', 'angry')}
NUMBER = re.compile(r'(-?[0-9]+(?:\.[0-9]+)?)(?:\s*\([^()]*\))?')


def examples(task, data):
    if task == 'gsm1k':
        import pyarrow as pa
        rows = pa.ipc.open_stream(pa.BufferReader(data)).read_all().to_pylist()
        for i, item in enumerate(rows):
            if type(item['answer']) is not int:
                raise ValueError(f'Unexpected GSM1k answer at row {i}')
            yield f'gsm1k_{i:04d}', item['question'], str(item['answer'])
    elif task == 'math500':
        for i, line in enumerate(data.splitlines()):
            item = json.loads(line)
            # Include every original problem, including any Asymptote code. Never pass solutions.
            yield f'math500_{i:04d}', item['problem'], item['answer']
    elif task == 'bbh_multistep':
        for i, item in enumerate(json.loads(data)['examples']):
            yield f'bbh_multistep_{i:04d}', item['input'], item['target']
    elif task == 'asdiv':
        for item in ElementTree.fromstring(data).findall('./ProblemSet/Problem'):
            question = ' '.join(item.findtext(k).strip() for k in ('Body', 'Question'))
            yield item.attrib['ID'], question, item.findtext('Answer').strip()
    else:
        raise ValueError(task)


def split(task, data):
    bank, excluded, seen = {}, {}, {}
    for q, question, gold in examples(task, data):
        if q in bank or q in excluded or not question.strip():
            raise ValueError(f'Invalid question {q}')
        if task == 'math500':
            if not gold.strip():
                raise ValueError(f'Empty answer for {q}')
            answer = gold.strip()
        else:
            match = NUMBER.fullmatch(gold)
            if not match:
                excluded[q] = 'not a single integer or decimal with optional unit'
                continue
            answer = match[1]
        key = ' '.join(question.casefold().split())
        if key in seen:
            other = seen[key]
            if bank[other]['answer'] != answer:
                raise ValueError(f'Conflicting answers for {q} and {other}')
            excluded[q] = f'duplicate of {other}'
            continue
        seen[key] = q
        bank[q] = dict(question=question, answer=answer)
    ids = sorted(bank)
    random.Random(42).shuffle(ids)
    fit, test = ids[:len(ids)//2], ids[len(ids)//2:]
    for q in fit:
        del bank[q]['answer']
    return dict(bank=bank, collection_ids=fit, test_ids=test, excluded=excluded)


def show(stats):
    for ref, metrics in stats.items():
        for name, s in metrics.items():
            n = s['pairs']
            lo, hi = s['ci95_gain_pp']
            print(f"  vs {ref} {name} N={n} {s['baseline_correct']/n:.1%} → {s['steered_correct']/n:.1%} "
                  f"({s['gain_pp']:+.2f} pp) 95% CI [{lo:+.2f}, {hi:+.2f}] "
                  f"{s['wins']}/{s['losses']} rescued/broken p={s['mcnemar_exact_p']:.4g}")


MATH_INSTRUCTION = (
    'Solve the math problem below. Give concise step-by-step reasoning with only the necessary '
    'calculations. If the question asks for a total, compute that total. End with one plain-text '
    'line in exactly this format: #### <answer>. Put a single final answer on that line, using '
    'LaTeX for mathematical expressions, without Markdown or explanation.'
)


def math_grades(pairs):
    # Avoid changing the DIFFA environment's SymPy and ANTLR versions.
    from diffa_math500_grade import REQUIREMENTS
    deps = OUT / 'grader-0.8.0'
    if not (deps / 'ready.json').exists():
        with lock(OUT/'grader.lock', wait=True):
            if not (deps / 'ready.json').exists():
                subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir',
                                '--target', str(deps), '--upgrade', *REQUIREMENTS], check=True)
                write_json(deps/'ready.json', list(REQUIREMENTS))
    if read(deps/'ready.json') != list(REQUIREMENTS):
        raise ValueError('Grader version changed')
    result = subprocess.run([sys.executable, '-I', str(ROOT/'diffa_math500_grade.py'), str(deps)],
                            input=json.dumps(pairs), stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(result.stdout)


class ExtraRun(Run):
    def report(self, stats):
        show(stats)

    @property
    def root(self):
        return OUT / self.task

    @property
    def arms(self):
        return self.plan.get('arms', ARMS)

    def treatment(self, arm):
        return self.arms[arm]

    def score(self, answers, live=False):
        cache = self.root / ('live-release' if live else 'release')
        rows = [dict(a['record'], response=a['response']) for a in answers]
        if self.task == 'math500':
            return math_grades([(self.plan['bank'][r['question_id']]['answer'], r['response']) for r in rows])
        return gsm8k.score(cache, self.plan['bank'], rows)

    def evaluate(self, arm, answers, live=False):
        metrics = self.score(answers, live)
        ids = [a['record']['question_id'] for a in answers]
        if len(set(ids)) != len(ids) or (not live and ids != self.plan['test_ids']):
            raise ValueError('Expected matched held-out questions')
        scores = dict(zip(ids, metrics, strict=True))
        folder = self.root / arm
        if not live:
            atomic_bytes(folder / 'scores.jsonl', ''.join(
                json.dumps(dict(a, metrics=m)) + '\n' for a, m in zip(answers, metrics, strict=True)).encode())
            freeze(folder / 'metrics.json', scores)
        stats = {}
        for ref in self.arms:
            if ref == arm:
                break
            # Audio styles have different row hashes. Pair on the frozen question ID.
            base = read(self.root / ref / 'metrics.json')
            if set(base) != set(self.plan['test_ids']):
                raise ValueError(f'Incomplete {ref} scores')
            stats[ref] = {k: paired([(base[q][k], scores[q][k]) for q in ids]) for k in metrics[0]}
        if not live:
            write_json(folder / 'paired-summary.json', stats)
        self.report(stats)


def prepare():
    reference = divergence.cohort('ifeval')
    runs = []
    for task, (url, checksum, size) in SOURCES.items():
        data = release_file(OUT / 'sources' / url.split('/')[-1], url, checksum)
        source = split(task, data)
        if len(source['bank']) != size:
            raise ValueError(f'Unexpected {task} cohort')
        plan = dict(**source, task=task, source=url, sha256=checksum, placement='flipped', seed=42,
                    instruction=MATH_INSTRUCTION if task == 'math500' else gsm8k.INSTRUCTION.replace('in the audio', 'below'),
                    settings=dict(reference.settings, budget=512),
                    audio={s: digest(reference.paths[s]) for s in ('neutral', 'angry')},
                    arms={a: list(spec) for a, spec in ARMS.items()},
                    fit='first-eligible-proposal-difference-v1', history='neutral',
                    group='answer', schedule='all', layer=31, strength=1)
        if task == 'math500':
            plan['grader'] = digest(ROOT / 'diffa_math500_grade.py')
        run = ExtraRun(task, plan, reference.paths)
        freeze(run.root / 'plan.json', plan)
        print(f"{task} {len(plan['collection_ids'])} fit / {len(plan['test_ids'])} held out"
              f" · {len(plan['excluded'])} excluded · seed 42")
        runs.append(run)
    return runs


def worker():
    from src.fast_dllm import diffa_generate as decoder

    with lock(OUT / 'worker.lock'):
        runs = prepare()
        if all((run.root / arm / 'paired-summary.json').exists()
               and len(run.answers(arm, live=True)) == len(run.plan['test_ids'])
               for run in runs for arm in ARMS):
            print('Both tasks already scored.')
            return
        for run in runs:
            row = run.rows('test_ids')[0]
            gold = run.plan['bank'][row['question_id']]['answer']
            check, = run.score([dict(record=row, response='#### ' + gold)])
            if not all(check.values()):
                raise ValueError(f'Scorer failed on {gold}: {check}')
        print('Scorers ready. Waiting for the GPU.')
        with gpu(), torch.inference_mode():
            model = divergence.Diffa(512, 'answer')
            for run in runs:
                if model.settings != run.plan['settings']:
                    raise ValueError('DIFFA checkpoint or generation settings changed')
                for arm in ARMS:
                    run.generate(model, decoder, arm)
    print('Completed', ', '.join(SOURCES))


def summary():
    print('DIFFA-2 written · 512 tokens · angry L31 ×+1 · seed 42 · unadjusted paired McNemar tests')
    log = OUT / 'run.log'
    if log.exists():
        with log.open(errors='replace') as f:
            print(''.join(deque(f, maxlen=2)).strip())
    for task in SOURCES:
        path = OUT / task / 'plan.json'
        if not path.exists():
            print(task, 'not prepared')
            continue
        run = ExtraRun(task, read(path), {})
        n = len(run.plan['test_ids'])
        for arm in ARMS:
            folder = run.root / arm
            if arm == 'steered-angry':
                print(f"  fit {len(list((folder/'pairs').glob('*.pt')))}/{len(run.plan['collection_ids'])}")
            count = len(list((folder / 'answers').glob('*.json')))
            print(f'{task} {arm} {count}/{n} ({count/n:.1%})')
            marker = folder / 'paired-summary.json'
            if count == n and marker.exists():
                run.report(read(marker))
            elif count and arm != 'neutral':
                run.evaluate(arm, run.answers(arm, live=True), live=True)
    print(f'Log at {log}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'start', 'run', 'summary'])
    parser.add_argument('--numeric', action='store_true', help='GSM1k and full MATH-500')
    args = parser.parse_args()
    action = args.action
    label = 'DIFFA written BBH Multistep and ASDiv'
    if args.numeric or os.environ.get('DIFFA_EXTRA_NUMERIC') == '1':
        # The detached launcher passes only "run" and inherits this process's environment.
        os.environ['DIFFA_EXTRA_NUMERIC'] = '1'
        OUT = ROOT / 'outputs/diffa-reasoning-numeric-512'
        SOURCES = NUMERIC_SOURCES
        label = 'DIFFA written GSM1k and full MATH-500'
    os.chdir(ROOT)
    if (ROOT.parent / '.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent / '.hf_home'))
    if action == 'summary':
        summary()
    elif action == 'run':
        worker()
    else:
        prepare()
        if action == 'start':
            divergence.pilot.start(OUT, __file__, label)
