"""100 held-out written GSM8K questions with the short prompt, on the original DIFFA host."""
import argparse
from contextlib import nullcontext
import json
import os
import re
from statistics import mean, median

import torch

import diffa_reasoning_divergence as original
from v2.scoring import paired
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, write_json

OUT = ROOT / 'outputs/diffa-gsm8k-written-vanilla100'
PROMPT = ('Solve the math problem below. End your response with a final answer line in the format:\n'
          '#### <number>')
ARMS = {'neutral': ('neutral', None)}
for style in original.EMOTIONS:
    ARMS['audio-' + style] = (style, None)
    ARMS['steered-' + style] = ('neutral', style)

# Same descriptive check as the GSM8K length analysis. Repeated equations count once.
NUMBER = r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
EQUATION = re.compile(rf'({NUMBER})\s*([+\-*/])\s*[$]?\s*({NUMBER})\s*=\s*[$]?\s*({NUMBER})')


def multiple_calculations(text):
    for old, new in [('×', '*'), ('÷', '/'), ('−', '-'), (r'\times', '*'), ('x', '*'),
                     (r'\div', '/'), (r'\cdot', '*'), (r'\$', '$')]:
        text = text.replace(old, new)
    return len(set(EQUATION.findall(text))) >= 2


class Pilot(original.Run):
    @property
    def root(self):
        return OUT

    def treatment(self, arm):
        return ARMS[arm]


def prepare():
    ref = original.divergence.cohort('ifeval')
    source = original.task_root('gsm8k')
    plan = original.make_plan('gsm8k', original.full_gsm8k(), dict(ref.settings, budget=512), ref.paths)
    if original.read(source / 'plan.json') != plan:
        raise ValueError('Original GSM8K questions, recordings or model settings have changed')
    source_hash = digest(source / 'plan.json')
    ids = plan['test_ids'][:100]
    pilot = dict(task='gsm8k', placement='flipped', instruction=PROMPT, seed=42,
                 bank={q: plan['bank'][q] for q in ids}, test_ids=ids,
                 audio=plan['audio'], settings=plan['settings'], source_plan=source_hash)
    freeze(OUT / 'plan.json', pilot)
    vectors = {}
    for arm, (audio, emotion) in ARMS.items():
        folder = OUT / arm
        vector_hash = None
        if emotion:
            old = source / emotion
            expected = dict(plan=source_hash, arm=emotion, sign=emotion + '-neutral')
            if original.read(old / 'protocol.json') != expected:
                raise ValueError(f'Unexpected original {emotion} protocol')
            path = old / 'direction.pt'
            saved = torch.load(path, map_location='cpu', weights_only=True)
            direction = saved['direction']
            if (saved['protocol'] != digest(old / 'protocol.json') or direction.shape != (4096,)
                    or not direction.isfinite().all() or not direction.any()):
                raise ValueError(f'Invalid {emotion} vector')
            vectors[emotion] = direction
            vector_hash = digest(path)
            copy = folder / 'direction.pt'
            if not copy.exists():
                atomic_bytes(copy, path.read_bytes())
            if digest(copy) != vector_hash:
                raise ValueError(f'Changed {emotion} vector')
        freeze(folder / 'protocol.json', dict(plan=digest(OUT / 'plan.json'), arm=arm,
               audio=audio, vector=vector_hash, layer=31 if emotion else None, strength=int(bool(emotion))))
    return Pilot('gsm8k', pilot, ref.paths), vectors


def report(rows, neutral):
    def index(items):
        return {x['record']['question_id']: x for x in items}
    base, current = index(neutral), index(rows)
    if not base or base.keys() != current.keys() or len(base) != len(neutral) or len(current) != len(rows):
        raise ValueError('Expected one response per matched question')
    lengths = [x['response_tokens'] for x in rows]
    tests = {metric: paired([(base[q]['metrics'][metric], current[q]['metrics'][metric]) for q in base])
             for metric in ('strict-match', 'flexible-extract', 'flexible-numeric', 'format-compliant')}
    return dict(n=len(rows), mean_tokens=mean(lengths), median_tokens=median(lengths),
                multiple=mean(multiple_calculations(x['response']) for x in rows), tests=tests)


def show(arm, result):
    print(f"{arm:20} mean {result['mean_tokens']:.2f} median {result['median_tokens']:g} "
          f"two or more calculations {result['multiple']:.1%}")
    for metric, s in result['tests'].items():
        change = '' if arm == 'neutral' else f" ({s['gain_pp']:+.2f} pp, p={s['mcnemar_exact_p']:.4g})"
        print(f"  {metric} {s['steered_correct']/result['n']:.1%}{change}")


def evaluate(run, vectors, model):
    for arm, (_, direction) in ARMS.items():
        hook = model.steer(31, vectors[direction], 1.0) if direction else nullcontext()
        with hook:
            answers = run.answers(arm, model)
        rows = [dict(a, metrics=m) for a, m in zip(answers, run.score(answers), strict=True)]
        if arm == 'neutral':
            neutral = rows
        result = report(rows, neutral)
        atomic_bytes(OUT / arm / 'scores.jsonl', ''.join(json.dumps(r) + '\n' for r in rows).encode())
        write_json(OUT / arm / 'summary.json', result)
        show(arm, result)


def summary():
    print('DIFFA-2 written GSM8K, 100 matched prompts. Unadjusted paired tests vs vanilla neutral.')
    done = 0
    for arm in ARMS:
        folder = OUT / arm
        count = len(list((folder / 'answers').glob('*.json')))
        done += count
        if count == 100 and (folder / 'summary.json').exists():
            show(arm, original.read(folder / 'summary.json'))
        else:
            print(f'{arm} {count}/100 awaiting scoring')
    print(f'{done}/{100 * len(ARMS)} answers. Log at {OUT / "run.log"}')


def worker():
    with lock(OUT / 'worker.lock'):
        run, vectors = prepare()
        run.score([dict(record=run.rows('test_ids')[0], response='#### 0')])
        if all(len(run.answers(arm, live=True)) == 100 and (OUT / arm / 'summary.json').exists()
               for arm in ARMS):
            summary()
            return
        print('Scorer ready. Waiting for the GPU.')
        with gpu(), torch.inference_mode():
            model = original.divergence.Diffa(512, 'answer')
            if model.settings != run.plan['settings']:
                raise ValueError('DIFFA checkpoint or decoder settings changed')
            evaluate(run, vectors, model)
        print('All nine conditions scored.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'start', 'run', 'summary'])
    action = parser.parse_args().action
    os.chdir(ROOT)
    if (ROOT.parent / '.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent / '.hf_home'))
    if action == 'summary':
        summary()
    elif action == 'run':
        worker()
    else:
        run, _ = prepare()
        print(run.rows('test_ids')[0]['prompt'])
        print('Verified the original split, five clips and four fixed L31 vectors.')
        if action == 'start':
            original.divergence.pilot.start(OUT, __file__, 'DIFFA written vanilla GSM8K')
