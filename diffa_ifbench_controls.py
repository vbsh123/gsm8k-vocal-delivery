"""Priority diagnostic for DIFFA flipped IFBench 1k. Resume the main sweep explicitly after review."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from statistics import mean, median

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
    if any(type(ref['scores'].get(k, {}).get(m)) is not bool for k in records for m in METRICS):
        raise ValueError('Missing archived neutral IFBench scores')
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
        counts, totals, word_rules = Counter(), Counter(), Counter()
        gains = []
        for k, row in neg.items():
            rules = bank[row['record']['question_id']]['instruction_id_list']
            tags = {x.split(':')[0] for x in rules}
            family = '+'.join(sorted(tags))
            totals[family] += 1
            delta = int(row['metrics']['strict_prompt']) - int(pos[k]['metrics']['strict_prompt'])
            counts[family] += delta
            if family == 'words':
                word_rules['+'.join(sorted(set(rules)))] += delta
            if delta == 1:
                gains.append((len(row['response'].split()), len(pos[k]['response'].split())))
        print('  Net strict passes / prompts by family: ' +
              ', '.join(f'{k} {v:+d}/{totals[k]}' for k,v in sorted(counts.items())))
        print('  Mean words (−2 / +2): ' + ' / '.join(
            f"{mean(len(row['response'].split()) for row in rows.values()):.1f}" for rows in (neg, pos)))
        if gains:
            print(f'  Strict gains: {sum(a < b for a,b in gains)}/{len(gains)} shorter at −2, '
                  f'{sum(a <= 5 for a,b in gains)} with ≤5 words. Median words (−2 / +2): '
                  f'{median(a for a,b in gains):g} / {median(b for a,b in gains):g}')
        print('  Words rules, net strict passes: ' + (', '.join(
            f'{k} {v:+d}' for k,v in sorted(word_rules.items()) if v) or 'no net change'))


def jobs(v):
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
    return dict(spec, applied_strength=-2, random_sha256=sha256(vec.numpy().tobytes()).hexdigest())


def evaluate(data):
    from v2.diffa import Diffa
    spec, bank, records, wav, v, _, _ = data
    with gpu(), torch.inference_mode():
        model = Diffa(1024, 'answer')
        if model.settings != spec['model']:
            raise ValueError('IFBench decoder settings changed')
        for label, vec in jobs(v):
            folder = OUT/label
            freeze(folder/'protocol.json', job_spec(spec, vec))
            with model.steer(31, vec, -2):
                rows = run_job(folder, records, bank, digest(folder/'protocol.json'),
                               lambda r: model.generate(wav, r['prompt']))
            print(label, sum(r['metrics']['strict_prompt'] for r in rows.values()), 'strict passes', flush=True)
    summary(data)


def case_report(bank, original, results, archive):
    """Keep the actual changed answers for manual checks of verifier-only improvements."""
    cases = []
    for k, neg in original['happy', -2].items():
        pos = original['happy', 2][k]
        base = archive[k]['strict_prompt']
        if base == neg['metrics']['strict_prompt'] == pos['metrics']['strict_prompt']:
            continue
        q = neg['record']['question_id']
        cases.append(dict(question=q, instructions=bank[q]['instruction_id_list'],
                          prompt=neg['record']['prompt'], neutral=dict(strict=base),
                          random_strict_passes=sum(rows[k]['metrics']['strict_prompt']
                                                   for rows in results.values()),
                          random_count=len(results),
                          **{name:dict(strict=row['metrics']['strict_prompt'],
                                       words=len(row['response'].split()), response=row['response'])
                             for name,row in [('minus2',neg),('plus2',pos)]}))
    write_json(OUT/'changed-prompts.json', cases)


def partial_counts(folder, records, bank, archive, happy):
    """Read a snapshot without finalising or mixing it into the completed seeds."""
    receipt = digest(folder/'protocol.json')
    saved = {}
    for path in sorted((folder/'answers').glob('*.json')):
        k = path.stem
        ans = queue.read(path)
        if (k not in records or ans['record'] != records[k] or ans['protocol'] != receipt
                or not isinstance(ans['response'], str)):
            raise ValueError(f'Invalid saved response {path}')
        saved[k] = dict(ans['record'], response=ans['response'])
    if saved:
        metrics = ifbench.score(RUN/'release', bank, list(saved.values()))
        neutral = sum(archive[k]['strict_prompt'] for k in saved)
        target = sum(happy[k]['metrics']['strict_prompt'] for k in saved)
        wins = sum(m['strict_prompt'] for m in metrics)
        print(f"{folder.name} live strict on {len(saved)} matched: neutral {neutral}, "
              f"happy −2 {target}, random {wins}. Excluded from completed mean.")
    else:
        print(f"{folder.name}: 0/{len(records)} saved")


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
            partial_counts(folder, records, bank, archive, original['happy', -2])
            continue
        results[label] = checked(read_rows(folder/'scores.jsonl'), records, digest(cfg))
    print(f"Scored {len(results)}/{len(SEEDS)} random controls. Using archived neutral scores.")
    case_report(bank, original, results, archive)
    happy = original['happy', -2]
    for metric in METRICS:
        base = [archive[k][metric] for k in records]
        target = [happy[k]['metrics'][metric] for k in records]
        stats = queue.paired(list(zip(base, target)))
        print(f"{metric}: archived neutral {sum(base)}, "
              f"happy −2 {sum(target)} of {len(base)}, {stats['wins']} gained / {stats['losses']} lost.")
        random_counts = [sum(rows[k]['metrics'][metric] for k in records)
                         for rows in results.values()]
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
    parser.add_argument('--replace-replay', action='store_true',
                        help='Stop the previous controls launcher if still replaying neutral')
    args = parser.parse_args()
    if args.replace_replay and args.action != 'start':
        parser.error('--replace-replay requires start')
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
        if (args.replace_replay and not (OUT/'replay'/'scores.jsonl').exists()
                and not any((OUT/label/'protocol.json').exists() for label, _ in jobs(data[4]))):
            from diffa_ifeval_active_2k import stop_session
            stop_session(OUT, ['-u', str(ROOT/'diffa_ifbench_controls.py'), 'run'])
        start(OUT, __file__, 'IFBench norm-matched controls')


if __name__ == '__main__':
    main()
