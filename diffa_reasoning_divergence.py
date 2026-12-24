"""Written DIFFA-2 reasoning. Four within-task directions at L31, strength +1 only."""
import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import json
import os
import random

import torch

import diffa_divergence_1k as divergence
from diffa_divergence_1k import read, row_id
from v2.benchmarks import bbh, gsm8k, multiarith
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, write_json

OUT = ROOT / 'outputs/diffa-reasoning-written-512-divergence'
ORIGINAL = ROOT / 'outputs/diffa-happy-winners'
EXPORT = ROOT.parent / 'diffa-original-cohorts.json'
SIZES = dict(gsm8k=(659, 660), multiarith=(290, 290), bbh3=(125, 125), bbh5=(125, 125))
EMOTIONS = ('angry', 'happy', 'sad', 'terrified')
JOBS = [(t, e) for e in EMOTIONS for t in SIZES]
BENCH = dict(gsm8k=gsm8k, multiarith=multiarith, bbh3=bbh, bbh5=bbh)
OBJECTS = dict(bbh3='three', bbh5='five')
# Ordered fit questions, then held-out questions and their scoring references.
EXPECTED = {
    'gsm8k': '0268fb0bedf7dfc6bcd105a5feb3105dc3e54284cb735137a511df7fffa3b741',
    'multiarith': '93ece0892903e6ff951dd2ecb44a3c980e0f6e1bf3ef15c71712abb694b0480a',
    'bbh3': '32c0a3047de7543d27406251db9012c600b88d4a6e4cd990f28810eeb9d8e955',
    'bbh5': '0e6fa4d24f3b9ad220c5e867f4215077cc2b86db60e3e68797bffd614bbaa3f1',
}


def task_root(task):
    # Keep the original 425/718 run intact, including its controls and fitted vectors.
    return OUT / ('gsm8k-full-659-660' if task == 'gsm8k' else task)


def full_gsm8k():
    rows = (read(ROOT / 'data/jenny_math_question_supplement.json')['gsm8k']
            + read(ROOT / 'kimi_gsm8k_questions.json')['questions'])
    bank = {r['question_id']: r for r in rows}
    if len(rows) != 1319 or set(bank) != {f'gsm8k_test_{i:05d}' for i in range(1319)}:
        raise ValueError('Expected the full GSM8K test split')
    ids = sorted(bank)
    random.Random(42).shuffle(ids)
    half = len(ids) // 2
    return dict(collection_ids=ids[:half], test_ids=ids[half:], bank=bank)


def original(task):
    if task == 'gsm8k':
        return full_gsm8k()
    path = ORIGINAL / task / 'run_config.json'
    if path.exists():
        cfg = read(path)
        return dict(collection_ids=cfg['collection_ids'], test_ids=cfg['test_ids'],
                    bank={**cfg['bank'], **cfg['target']['bank']})
    if EXPORT.exists():
        return read(EXPORT)['datasets'][task]
    raise FileNotFoundError(f'Missing {path}. Restore the original cohort export at {EXPORT}.')


def make_plan(task, source, settings, paths):
    fit, test, bank = source['collection_ids'], source['test_ids'], source['bank']
    if (len(fit), len(test)) != SIZES[task] or len(set(fit + test)) != len(fit + test):
        raise ValueError(f'Wrong or overlapping {task} split')
    data = [(q, bank[q]['question']) for q in fit] + [
        (q, bank[q]['question'], bank[q]['answer'], bank[q].get('original_input'),
         bank[q].get('original_target')) for q in test]
    if sha256(json.dumps(data).encode()).hexdigest() != EXPECTED[task]:
        raise ValueError(f'{task} questions, split or answer key changed')
    instruction = bbh.instruction(OBJECTS[task]) if task in OBJECTS else BENCH[task].INSTRUCTION
    # Only the short Jenny carrier is in audio. Use the evaluation format for both splits.
    instruction = instruction.replace('in the audio', 'below')
    items = {q: dict(question=bank[q]['question']) for q in fit + test}
    for q in test:
        items[q]['answer'] = bank[q]['answer']
        if task in OBJECTS:
            items[q].update(source_task=f'logical_deduction_{OBJECTS[task]}_objects',
                            original_input=bank[q]['original_input'], original_target=bank[q]['original_target'])
    return dict(task=task, placement='flipped', instruction=instruction, bank=items,
                collection_ids=fit, test_ids=test, settings=settings,
                audio={s: digest(paths[s]) for s in ('neutral', *EMOTIONS)},
                fit='first-eligible-proposal-difference-v1', history='neutral',
                group='answer', schedule='all', layer=31, strength=1, input_style='neutral')


@dataclass
class Run:
    task: str
    plan: dict
    paths: dict

    @property
    def root(self):
        return task_root(self.task)

    def rows(self, split):
        return [dict(question_id=q, order='', style='neutral',
                     prompt=self.plan['instruction'] + '\n\n' + self.plan['bank'][q]['question'])
                for q in self.plan[split]]

    def treatment(self, arm):
        # Input audio style and optional direction fitted against neutral.
        return 'neutral', None if arm == 'neutral' else arm

    def score(self, answers, live=False):
        rows = [dict(a['record'], response=a['response']) for a in answers]
        cache = self.root / ('live-release' if live else 'release')
        return BENCH[self.task].score(cache, self.plan['bank'], rows)

    def answers(self, arm, model=None, live=False):
        folder = self.root / arm
        receipt = digest(folder / 'protocol.json')
        style, emotion = self.treatment(arm)
        vector = digest(folder / 'direction.pt') if emotion else None
        rows = self.rows('test_ids')
        saved = []
        for i, r in enumerate(rows, 1):
            r = dict(r, style=style)
            path = folder / 'answers' / (row_id(r) + '.json')
            if not path.exists():
                if live:
                    continue
                result = model.generate(self.paths[style], r['prompt'])
                write_json(path, dict(record=r, protocol=receipt, vector=vector, **result))
                if i % 10 == 0 or i == len(rows):
                    print(f'{self.task} {arm} {i}/{len(rows)} ({i/len(rows):.1%})')
            a = read(path)
            if (a['record'] != r or a['protocol'] != receipt or a['vector'] != vector
                    or not isinstance(a['response'], str)):
                raise ValueError(f'Incompatible saved answer {path}')
            saved.append(a)
        return saved

    def evaluate(self, arm, answers, live=False):
        metrics = self.score(answers, live)
        scored = [dict(a, metrics=m) for a, m in zip(answers, metrics, strict=True)]
        if not live:
            atomic_bytes(self.root / arm / 'scores.jsonl',
                         ''.join(json.dumps(a) + '\n' for a in scored).encode())
        if arm == 'neutral':
            freeze(self.root / 'controls.json', {row_id(a['record']): a['metrics'] for a in scored})
            return
        controls = read(self.root / 'controls.json')
        stats = dict(answers=len(answers), results=divergence.queue.compare(metrics, controls, answers))
        if not live:
            write_json(self.root / arm / 'paired-summary.json', stats)
        divergence.show(stats)

    def generate(self, model, decoder, arm):
        folder = self.root / arm
        protocol = folder / 'protocol.json'
        _, emotion = self.treatment(arm)
        freeze(protocol, dict(plan=digest(self.root / 'plan.json'), arm=arm,
                              sign=emotion + '-neutral' if emotion else None))
        steering = nullcontext()
        if emotion:
            direction = divergence.collect(model, decoder, self, emotion, digest(protocol), root=folder)
            steering = model.steer(31, direction, 1.0)
        with steering:
            answers = self.answers(arm, model)
        self.evaluate(arm, answers)


def prepare():
    # Reuse only the verified five short recordings and the DIFFA checkpoint/decoder recipe.
    reference = divergence.cohort('ifeval')
    settings = dict(reference.settings, budget=512)
    runs = {}
    for task in SIZES:
        path = task_root(task) / 'plan.json'
        source = read(path) if path.exists() else original(task)
        plan = make_plan(task, source, settings, reference.paths)
        freeze(path, plan)
        runs[task] = Run(task, plan, reference.paths)
    return runs


def worker():
    from src.fast_dllm import diffa_generate as decoder
    with lock(OUT / 'worker.lock'):
        runs = prepare()
        for run in runs.values():
            run.score([dict(record=run.rows('test_ids')[0], response='Test')])
        if all((run.root / emotion / 'paired-summary.json').is_file()
               and all((run.root / emotion / 'answers' / (row_id(r) + '.json')).is_file()
                       for r in run.rows('test_ids'))
               for run in runs.values() for emotion in EMOTIONS):
            print('All 16 within-task settings already scored.')
            return
        print('Scorers ready. Waiting for the GPU.')
        with gpu(), torch.inference_mode():
            model = divergence.Diffa(512, 'answer')
            for task, emotion in JOBS:
                run = runs[task]
                if model.settings != run.plan['settings']:
                    raise ValueError('DIFFA checkpoint or generation settings changed')
                if emotion == EMOTIONS[0]:
                    run.generate(model, decoder, 'neutral')
                run.generate(model, decoder, emotion)
    print('All 16 within-task settings scored.')


def summary():
    print('DIFFA-2 written reasoning · 512 tokens · L31 ×+1 · unadjusted paired tests')
    log = OUT / 'run.log'
    if log.exists():
        try:
            with lock(OUT / 'worker.lock'):
                status = 'Stopped or finished'
        except BlockingIOError:
            status = 'Worker active'
        with log.open(errors='replace') as f:
            print(status, '·', ''.join(deque(f, maxlen=2)).strip())
    done = total = 0
    for task, (fit, test) in SIZES.items():
        root = task_root(task)
        print(f"{task} neutral {len(list((root/'neutral/answers').glob('*.json')))}/{test}")
        for emotion in EMOTIONS:
            folder = root / emotion
            count = len(list((folder / 'answers').glob('*.json')))
            done += count
            total += test
            pairs = len(list((folder / 'pairs').glob('*.pt')))
            print(f'  {emotion} fit {pairs}/{fit} · edits {count}/{test} ({count/test:.1%})')
            marker = folder / 'paired-summary.json'
            if marker.exists() and count == test:
                divergence.show(read(marker))
            elif count:
                run = Run(task, read(root / 'plan.json'), {})
                print('  Partial paired results')
                run.evaluate(emotion, run.answers(emotion, live=True), live=True)
    print(f'Edits {done}/{total} ({done/total:.1%}). Log at {OUT / "run.log"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'run', 'summary'])
    action = parser.parse_args().action
    os.chdir(ROOT)
    if (ROOT.parent / '.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent / '.hf_home'))
    if action == 'summary':
        summary()
    elif action == 'start':
        prepare()
        print('GSM8K full split · 659 fit / 660 held out · seed 42')
        divergence.pilot.start(OUT, __file__, 'DIFFA written reasoning L31 ×+1')
    else:
        worker()
