"""Original DIFFA host: short-prompt BBH Multistep, then MATH-500, 100 held-out items each."""
import argparse
from contextlib import nullcontext
import json
import os
from statistics import mean, median

import torch

import diffa_gsm_angry_660 as angry
import diffa_gsm_written_vanilla as gsm
import diffa_reasoning_extra as extra
import diffa_transfer_bbh as transfer
from v2.scoring import paired
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, read_rows, write_json

OUT = ROOT / 'outputs/diffa-reasoning-written-vanilla100'
TASKS = ('bbh_multistep', 'math500')
N = 100


class Vanilla(extra.Run):
    @property
    def root(self):
        return OUT / self.task

    def treatment(self, arm):
        return gsm.ARMS[arm]

    def score(self, answers, live=False):
        if self.task == 'math500':
            # Reuse the isolated Math-Verify installation from the original MATH-500 run.
            return transfer.evaluate(self.task, dict(rows=[a['record'] for a in answers],
                                     bank=self.plan['bank']), [a['response'] for a in answers])
        rows = [dict(a['record'], response=a['response']) for a in answers]
        return extra.gsm8k.score(self.root / 'release', self.plan['bank'], rows)


def vector_file(task, style, source):
    # Angry was fitted in the original study. The other three were fitted on
    # that same source split for the outbound transfers into Tracking 3.
    if style == 'angry':
        folder = source / 'steered-angry'
        expected = dict(plan=digest(source / 'plan.json'), arm='steered-angry', sign='angry-neutral')
    else:
        folder = transfer.OUT / 'fits' / task / style
        expected = dict(run=digest(transfer.OUT / 'plan.json'), task=task, emotion=style, budget=512)
    protocol = folder / 'protocol.json'
    if extra.read(protocol) != expected:
        raise ValueError(f'Wrong fit protocol at {folder}')
    path = folder / 'direction.pt'
    arm = transfer.mix.Arm(transfer.TRACK, task, style)
    receipt = extra.read(transfer.OUT / arm.name / 'vector.json')
    if receipt != dict(protocol=digest(transfer.OUT / 'plan.json'), sha256=digest(path)):
        raise ValueError(f'Vector differs from the original transfer at {path}')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    v = saved['direction']
    if (saved['protocol'] != digest(protocol) or v.shape != (4096,)
            or not v.isfinite().all() or not v.any()):
        raise ValueError(f'Invalid vector at {path}')
    return path, v


def prepare(task, ref):
    source = (transfer.NUMERIC if task == 'math500' else extra.OUT) / task
    original = extra.read(source / 'plan.json')
    transfer.six.validate(task, original, ref.settings)
    audio = {s: digest(ref.paths[s]) for s in ('neutral', *gsm.original.EMOTIONS)}
    saved = extra.read(transfer.OUT / 'plan.json')
    if (saved['audio'] != audio or saved['settings'] != ref.settings or
            (saved['layer'], saved['strength'], saved['seed']) != (31, 1, 42)):
        raise ValueError('Transfer recordings or settings changed')
    ids = original['test_ids'][:N]
    prompt = gsm.PROMPT.replace('<number>', '<answer>') if task == 'math500' else gsm.PROMPT
    plan = dict(task=task, placement='flipped', instruction=prompt, seed=42, test_ids=ids,
                bank={q: original['bank'][q] for q in ids}, settings=original['settings'],
                audio=audio, source_plan=digest(source / 'plan.json'), layer=31, strength=1)
    run = Vanilla(task, plan, ref.paths)
    freeze(run.root / 'plan.json', plan)
    stamp = digest(run.root / 'plan.json')
    vectors = {}
    for arm, (style, edit) in gsm.ARMS.items():
        folder = run.root / arm
        checksum = None
        if edit:
            path, vectors[edit] = vector_file(task, edit, source)
            checksum = digest(path)
            copy = folder / 'direction.pt'
            if not copy.exists():
                atomic_bytes(copy, path.read_bytes())
            if digest(copy) != checksum:
                raise ValueError(f'Changed vector at {copy}')
        freeze(folder / 'protocol.json', dict(plan=stamp, arm=arm, audio=style, vector=checksum,
               layer=31 if edit else None, strength=int(bool(edit))))
    return run, vectors


def report(run, rows, neutral):
    ids = run.plan['test_ids']
    for group in (neutral, rows):
        if [a['record']['question_id'] for a in group] != ids:
            raise ValueError('Unmatched vanilla questions')
    lengths = [a['response_tokens'] for a in rows]
    metrics = ('strict-match', 'flexible-math') if run.task == 'math500' else (
        'strict-match', 'flexible-extract', 'flexible-numeric')
    tests = {k: paired([(a['metrics'][k], b['metrics'][k]) for a, b in zip(neutral, rows, strict=True)])
             for k in metrics}
    return dict(n=len(rows), mean_tokens=mean(lengths), median_tokens=median(lengths),
                multiple=mean(gsm.multiple_calculations(a['response']) for a in rows), tests=tests)


def show(arm, result):
    print(f"{arm:20} mean tokens {result['mean_tokens']:.2f}, median {result['median_tokens']:g}, "
          f"2+ distinct arithmetic equations (regex) {result['multiple']:.1%}")
    for k, s in result['tests'].items():
        delta = '' if arm == 'neutral' else f" ({s['gain_pp']:+.2f} pp, p={s['mcnemar_exact_p']:.4g})"
        print(f"  {k} {s['steered_correct']/result['n']:.1%}{delta}")


def complete(folder):
    return ((folder / 'summary.json').is_file() and (folder / 'scores.jsonl').is_file()
            and len(list((folder / 'answers').glob('*.json'))) == N)


def evaluate(run, vectors, model):
    neutral = None
    for arm, (_, edit) in gsm.ARMS.items():
        folder = run.root / arm
        if complete(folder):
            if arm == 'neutral':
                neutral = read_rows(folder / 'scores.jsonl')
            continue
        with (model.steer(31, vectors[edit], 1.0) if edit else nullcontext()):
            answers = run.answers(arm, model)
        rows = [dict(a, metrics=m) for a, m in zip(answers, run.score(answers), strict=True)]
        if arm == 'neutral':
            neutral = rows
        result = report(run, rows, neutral)
        atomic_bytes(folder / 'scores.jsonl', ''.join(json.dumps(r) + '\n' for r in rows).encode())
        write_json(folder / 'summary.json', result)
        show(arm, result)


def summary():
    print('DIFFA-2 written vanilla, L31 +1, unadjusted paired McNemar vs vanilla neutral.')
    total = 0
    for task in TASKS:
        print(task)
        for arm in gsm.ARMS:
            folder = OUT / task / arm
            count = len(list((folder / 'answers').glob('*.json')))
            total += count
            if complete(folder):
                show(arm, extra.read(folder / 'summary.json'))
            else:
                print(f'{arm} {count}/{N} awaiting scoring')
    print(f'{total}/{N*len(TASKS)*len(gsm.ARMS)} answers. Log at {OUT / "run.log"}')


def preflight():
    ref = extra.divergence.cohort('ifeval')
    runs = [prepare(t, ref) for t in TASKS]
    for run, _ in runs:
        row = run.rows('test_ids')[0]
        gold = run.plan['bank'][row['question_id']]['answer']
        result, = run.score([dict(record=row, response='#### ' + gold)])
        if not result.get('strict-match') or not all(result.values()):
            raise ValueError(f'{run.task} scorer failed on its own reference: {result}')
        print(run.task, N, 'held out, 4 verified original directions.', run.plan['instruction'])
    return runs


def wait_for_gsm():
    # The two GSM launchers keep start.lock throughout their child process.
    # The vanilla restart may still be queued on the Angry lock when we wake.
    print('Waiting behind GSM8K Angry 660 and the remaining GSM8K vanilla conditions.')
    with lock(angry.OUT / 'start.lock', wait=True):
        pass
    with lock(gsm.OUT / 'start.lock', wait=True):
        if (gsm.OUT / 'plan.json').exists() and not all(complete(gsm.OUT / arm) for arm in gsm.ARMS):
            print('Resuming unfinished GSM8K vanilla before Multistep.')
            gsm.worker()


def worker():
    with lock(OUT / 'worker.lock'):
        runs = preflight()
        if all(complete(run.root / arm) for run, _ in runs for arm in gsm.ARMS):
            return summary()
        wait_for_gsm()
        with gpu(), torch.inference_mode():
            model = extra.divergence.Diffa(512, 'answer')
            for run, vectors in runs:
                if model.settings != run.plan['settings']:
                    raise ValueError('DIFFA checkpoint or decoder changed')
                evaluate(run, vectors, model)
        print('Both vanilla tasks scored.')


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
    elif action == 'check':
        preflight()
    else:
        extra.divergence.pilot.start(OUT, __file__, 'DIFFA vanilla Multistep and MATH-500')
