"""Priority diagnostic for DIFFA flipped IFBench 1k. Resume the main sweep explicitly after review."""
import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from statistics import mean

import torch

import diffa_flipped_1k_queue as queue
from v2.benchmarks import ifbench
from v2.experiment import row_id
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, read_rows, write_json

RUN = queue.OUT / 'ifbench'
OUT = queue.OUT / 'ifbench-controls'
SEEDS = tuple(range(1701, 1711))
METRICS = ('strict_prompt', 'loose_prompt')
FLAG = queue.OUT / 'priority.requested'


def random_vector(v, seed):
    """One independent isotropic direction per seed, shared across all prompts."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    x = torch.randn(v.shape, generator=g, dtype=torch.float32)
    return x * (v.float().norm() / x.norm())


def checked(rows, records, receipt):
    by_id = {}
    for row in rows:
        k = row_id(row['record'])
        if (k in by_id or records.get(k) != row['record'] or row['protocol'] != receipt
                or not isinstance(row['response'], str)
                or any(type(row['metrics'][m]) is not bool for m in METRICS)):
            raise ValueError(f'Incompatible scored response {k}')
        by_id[k] = row
    if by_id.keys() != records.keys():
        raise ValueError('Expected all held-out IFBench prompts')
    return by_id


def inputs():
    plan = queue.read(RUN/'plan.json')
    ref = queue.reference()['ifbench']
    settings = queue.read(RUN/'model.json')
    test = set(ref['split']['test_ids'])
    records = {row_id(r): r for r in plan['records'] if r['question_id'] in test and r['style'] == 'neutral'}
    if (plan['budget'] != 1024 or plan['placement'] != 'flipped' or plan['benchmark'] != 'ifbench'
            or settings['budget'] != 1024 or settings['checkpoint'] != ref['checkpoint']
            or len(records) != 150 or {r['question_id'] for r in records.values()} != test
            or queue.read(RUN/'split.json') != ref['split']):
        raise ValueError('Expected the original DIFFA 1k flipped IFBench split and checkpoint')
    clip, = {r['clip'] for r in records.values()}
    wav = queue.clip_path(RUN, clip)
    if digest(wav) != queue.overnight.natural.WAV_HASHES['neutral']:
        raise ValueError('Neutral carrier changed')
    plan_hash = digest(RUN/'plan.json')
    archive = digest(queue.DATA/'reference.json.gz')
    # Never initiate fitting when checking the running queue.
    fit = RUN/'vectors/happy-L31-answer/direction.pt'
    if not fit.is_file():
        raise FileNotFoundError(fit)
    obj, fit_hash = queue.direction('ifbench', 'happy', ref)
    original = {}
    for arm in queue.arms('integers', 'ifbench'):
        if abs(arm.strength) != 2:
            continue
        cfg = arm.folder/'intervention.json'
        vector = RUN/'vectors'/f'{arm.emotion}-L31-answer/direction.pt'
        expected = dict(**vars(arm), plan=plan_hash, budget=1024, group='answer', layer=31,
                        schedule='all', vector=digest(vector), control=archive)
        if queue.read(cfg) != expected or (arm.emotion == 'happy' and expected['vector'] != fit_hash):
            raise ValueError(f'Incompatible intervention {cfg}')
        original[arm.emotion, arm.strength] = checked(read_rows(arm.folder/'scores.jsonl'), records, digest(cfg))
    spec = dict(plan=plan_hash, model=settings, baseline=archive, layer=31, group='answer', schedule='all',
                happy_vector=fit_hash, strength=-2, distribution='torch-cpu-gaussian-float32-v1', seeds=list(SEEDS))
    return spec, plan['bank'], records, wav, obj['direction'], original, ref['scores']


def report_signs(bank, original):
    for emotion in queue.EMOTIONS:
        neg, pos = original[emotion, -2], original[emotion, 2]
        for metric in METRICS:
            pairs = [(pos[k]['metrics'][metric], neg[k]['metrics'][metric]) for k in neg]
            s = queue.paired(pairs)
            lo, hi = s['ci95_gain_pp']
            print(f"{emotion} {metric} −2 vs +2: {s['wins']} gained / {s['losses']} lost, "
                  f"{s['gain_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}], exact p={s['mcnemar_exact_p']:.4g}")
        counts, totals = Counter(), Counter()
        for k, row in neg.items():
            tags = {x.split(':')[0] for x in bank[row['record']['question_id']]['instruction_id_list']}
            family = '+'.join(sorted(tags))
            totals[family] += 1
            delta = int(row['metrics']['strict_prompt']) - int(pos[k]['metrics']['strict_prompt'])
            counts[family] += delta
        print('  Net strict passes / prompts by family: ' +
              ', '.join(f'{k} {v:+d}/{totals[k]}' for k,v in sorted(counts.items())))
        print('  Mean words (−2 / +2): ' + ' / '.join(
            f"{mean(len(row['response'].split()) for row in rows.values()):.1f}" for rows in (neg, pos)))


def jobs(v):
    yield 'replay', None
    for seed in SEEDS:
        yield f'random-{seed}', random_vector(v, seed)


def run_job(folder, records, bank, receipt, generate):
    scored = folder/'scores.jsonl'
    if scored.exists():
        return checked(read_rows(scored), records, receipt)
    answers = []
    for k, r in records.items():
        path = folder/'answers'/f'{k}.json'
        if path.exists():
            ans = queue.read(path)
            if ans['protocol'] != receipt or ans['record'] != r or not isinstance(ans['response'], str):
                raise ValueError(f'Invalid saved response {path}')
        else:
            ans = dict(protocol=receipt, record=r, **generate(r))
            write_json(path, ans)
        answers.append(ans)
        if len(answers) % 10 == 0:
            print(f'{folder.name}: {len(answers)}/{len(records)}', flush=True)
    metrics = ifbench.score(RUN/'release', bank, [dict(a['record'], response=a['response']) for a in answers])
    rows = [dict(a, metrics=m) for a,m in zip(answers, metrics, strict=True)]
    verified = checked(rows, records, receipt)
    atomic_bytes(scored, ''.join(json.dumps(r)+'\n' for r in rows).encode())
    return verified


def job_spec(spec, vec):
    return dict(spec, applied_strength=0 if vec is None else -2,
                random_sha256=None if vec is None else sha256(vec.numpy().tobytes()).hexdigest())


def evaluate(data):
    from v2.diffa import Diffa
    spec, bank, records, wav, v, original, archive = data
    with gpu(), torch.inference_mode():
        model = Diffa(1024, 'answer')
        if model.settings != spec['model']:
            raise ValueError('IFBench decoder settings changed')
        for label, vec in jobs(v):
            folder = OUT/label
            freeze(folder/'protocol.json', job_spec(spec, vec))
            with (nullcontext() if vec is None else model.steer(31, vec, -2)):
                rows = run_job(folder, records, bank, digest(folder/'protocol.json'),
                               lambda r: model.generate(wav, r['prompt']))
            print(label, sum(r['metrics']['strict_prompt'] for r in rows.values()), 'strict passes', flush=True)
            if vec is None:
                drift = sum(rows[k]['metrics']['strict_prompt'] != archive[k]['strict_prompt'] for k in rows)
                print(f'Neutral replay vs archived neutral: {drift} strict outcomes changed.', flush=True)
    summary(data)


def case_report(bank, original, results):
    """Keep the actual changed answers for manual checks of verifier-only improvements."""
    replay = results['replay']
    cases = []
    for k, base in replay.items():
        neg, pos = original['happy', -2][k], original['happy', 2][k]
        if len({r['metrics']['strict_prompt'] for r in (base, neg, pos)}) == 1:
            continue
        q = base['record']['question_id']
        cases.append(dict(question=q, instructions=bank[q]['instruction_id_list'],
                          prompt=base['record']['prompt'],
                          random_strict_passes=sum(rows[k]['metrics']['strict_prompt']
                                                   for label,rows in results.items() if label != 'replay'),
                          random_count=len(results)-1,
                          **{name:dict(strict=row['metrics']['strict_prompt'],
                                       words=len(row['response'].split()), response=row['response'])
                             for name,row in [('neutral',base),('minus2',neg),('plus2',pos)]}))
    write_json(OUT/'changed-prompts.json', cases)


def summary(data):
    spec, bank, records, wav, v, original, archive = data
    report_signs(bank, original)
    results = {}
    for label, vec in jobs(v):
        folder = OUT/label
        cfg = folder/'protocol.json'
        if not cfg.exists():
            continue
        if queue.read(cfg) != job_spec(spec, vec):
            raise ValueError(f'Changed settings in {folder}')
        if not (folder/'scores.jsonl').exists():
            print(f"{label}: {len(list((folder/'answers').glob('*.json')))}/{len(records)} saved")
            continue
        results[label] = checked(read_rows(folder/'scores.jsonl'), records, digest(cfg))
    print(f"Scored {len(results)}/{len(SEEDS)+1} control runs, including neutral replay.")
    if 'replay' not in results:
        return
    case_report(bank, original, results)
    happy, replay = original['happy', -2], results['replay']
    for metric in METRICS:
        base = [replay[k]['metrics'][metric] for k in records]
        target = [happy[k]['metrics'][metric] for k in records]
        drift = sum(replay[k]['metrics'][metric] != archive[k][metric] for k in records)
        stats = queue.paired(list(zip(base, target)))
        print(f"{metric}: {drift} replay outcomes differ from archive. Replay {sum(base)}, "
              f"happy −2 {sum(target)} of {len(base)}, {stats['wins']} gained / {stats['losses']} lost.")
        random_counts = [sum(rows[k]['metrics'][metric] for k in records)
                         for name, rows in results.items() if name != 'replay']
        if random_counts:
            print(f'  Random passes {random_counts}, mean {mean(random_counts):.1f}. '
                  f'Happy −2 minus random mean {100*(sum(target)-mean(random_counts))/len(base):+.2f} pp. '
                  f'{sum(n>=sum(target) for n in random_counts)}/{len(random_counts)} matched or beat happy −2.')


def worker():
    from diffa_ifeval_active_2k import stop_session
    with lock(OUT/'worker.lock'):
        data = inputs()
        if not FLAG.exists() or (queue.OUT/'completed.json').exists():
            raise RuntimeError('Expected unfinished 1k follow-up with priority. No jobs stopped.')
        # The original detached parent owns start.lock and runs one target child in its session.
        stop_session(queue.OUT, ['-u', str(ROOT/'diffa_flipped_1k_queue.py'), 'run'])
        with lock(queue.OUT/'start.lock'), lock(queue.OUT/'worker.lock'), lock(queue.GATE, wait=True):
            if not FLAG.exists():
                raise RuntimeError('1k priority flag missing')
            evaluate(data)
            print('Controls complete. 1k remains paused for review. The 2k priority block is still active.')


def main():
    from diffa_multiarith_angry_gap import start
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'run', 'summary', 'resume'])
    args = parser.parse_args()
    os.chdir(ROOT)
    if (ROOT.parent/'.hf_home/hub').is_dir():
        os.environ.setdefault('HF_HOME', str(ROOT.parent/'.hf_home'))
    if args.action == 'run':
        worker()
    elif args.action == 'summary':
        summary(inputs())
    elif args.action == 'resume':
        with lock(OUT/'start.lock'), lock(OUT/'worker.lock'):
            start(queue.OUT, str(ROOT/'diffa_flipped_1k_queue.py'), '1k flipped strengths and transfers')
    else:
        data = inputs()
        report_signs(data[1], data[5])
        if all((OUT/label/'scores.jsonl').exists() for label, _ in jobs(data[4])):
            print('Controls already scored. No jobs stopped.')
            return
        start(OUT, __file__, 'IFBench replay and norm-matched controls')


if __name__ == '__main__':
    main()
