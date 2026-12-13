"""Spoken LiveBench IF on Phi-4. Five natural deliveries and four L11 answer edits."""
import argparse
import fcntl
import os
import random
import shutil
from statistics import mean
import subprocess

import phi4_spoken_if as phi
from v2 import examples, recordings
from v2.benchmarks import livebench
from v2.experiment import save_tensor
from v2.scoring import paired, paired_mean
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / 'outputs/phi4-spoken-livebench-1024'
STYLES = ('neutral', 'angry', 'happy', 'sad', 'terrified')
EDITS = {f'L11-{s}-x-1': s for s in STYLES[1:]}
ARMS = (*STYLES, *EDITS)


def split(bank):
    groups = [sorted(q for q, r in bank.items() if r['task'] == t) for t in livebench.TASKS]
    if len(bank) != 200 or any(len(g) != 50 for g in groups):
        raise ValueError('Expected 50 questions in each of the four tasks')
    articles = {}
    for q, r in bank.items():
        parts = r['prompt'].split('-------')
        if len(parts) != 3 or not parts[1].strip():
            raise ValueError(f'Cannot identify source article for {q}')
        articles[q] = ' '.join(parts[1].split())
    rng = random.Random(42)
    for _ in range(100):
        for group in groups:
            rng.shuffle(group)
        ids = [q for batch in zip(*groups, strict=True) for q in batch]
        fit, test = ids[:100], ids[100:]
        if {articles[q] for q in fit}.isdisjoint(articles[q] for q in test):
            return dict(fit=fit, test=test)
    raise ValueError('Could not separate source articles across the two halves')


def prepare():
    args = argparse.Namespace(run=OUT, bank=None, ids=None, limit=None, model='phi4',
                              placement='spoken', styles=list(STYLES), budget=1024,
                              voice='en-US-JennyNeural', intensity=1.5, instruction=phi.INSTRUCTION)
    examples.prepare(livebench, 'livebench', args)
    plan = phi.read(OUT/'plan.json')
    freeze(OUT/'split.json', split(plan['bank']))
    baseline = [dict(question_id=q, response='Yes.') for q in plan['bank']]
    checks = livebench.score(OUT/'release', plan['bank'], baseline)
    if len(plan['requests']) != 1000 or sum(m['strict_prompt'] for m in checks) != 3:
        raise ValueError('Unexpected November cohort or fixed-reply score')
    return plan


def audio_check(plan):
    missing = {}
    for key, r in plan['requests'].items():
        if (OUT/'audio'/f'{key}.json').is_file():
            recordings.clip_path(OUT, key)
        else:
            missing[key] = r
    if missing and (OUT/'protocol.json').exists():
        raise ValueError('Missing frozen LiveBench WAV receipts. Restore the original audio before resuming.')
    chars = sum(len(r['text']) for r in missing.values())
    print(f'{len(missing)} missing WAVs, {chars:,} source characters. 100 fit, 100 test. '
          '1,000 natural and 400 edited responses total.', flush=True)
    return missing


def require_azure(missing, synthesize):
    if missing and not synthesize:
        raise RuntimeError('Paid Azure synthesis requires --synthesize-missing.')
    if missing and not all(os.getenv(k) for k in ('AZURE_SPEECH_KEY', 'AZURE_SPEECH_REGION')):
        raise RuntimeError('Export AZURE_SPEECH_KEY and AZURE_SPEECH_REGION on Phi before starting.')


def materialize(plan, missing, synthesize):
    require_azure(missing, synthesize)
    # Reserve space for the model and ~3 minutes per pending clip at 24 kHz mono PCM.
    keys = list(missing)
    for i in range(0, len(keys), 10):
        needed = phi.space_needed() + (len(keys)-i) * 180 * 48000
        if shutil.disk_usage(OUT).free < needed:
            raise RuntimeError(f'Need about {needed / 2**30:.1f} GiB free including pending WAVs. Resume with start.')
        recordings.audio(OUT, dict(requests={k: missing[k] for k in keys[i:i+10]}))
        print(f'{min(i+10, len(keys))}/{len(keys)} missing WAVs synthesized.', flush=True)
    hashes = {k: phi.read((OUT/'audio'/k).with_suffix('.json'))['audio_sha256'] for k in plan['requests']}
    freeze(OUT/'protocol.json', dict(plan=digest(OUT/'plan.json'), split=digest(OUT/'split.json'),
           hashes=hashes, model=phi.MODEL, chat=phi.NATIVE, budget=1024, layer=11, group='answer',
           strength=-1, direction='emotion-minus-neutral', edits=EDITS))


def inputs():
    spec = phi.read(OUT/'protocol.json')
    if (spec['plan'] != digest(OUT/'plan.json') or spec['split'] != digest(OUT/'split.json')
            or spec['model'] != phi.MODEL or spec['edits'] != EDITS or spec['chat'] != phi.NATIVE):
        raise ValueError('Frozen LiveBench inputs changed')
    return phi.read(OUT/'plan.json'), phi.read(OUT/'split.json'), spec['hashes'], digest(OUT/'protocol.json')


def experiment(generate):
    import torch
    plan, ids, hashes, receipt = inputs()
    records = {(r['question_id'], r['style']): r for r in plan['records']}

    def row(q, style):
        r = records[q, style]
        return dict(audio_file=str(OUT/'audio'/f"{r['clip']}.wav"),
                    audio_sha256=hashes[r['clip']], prompt=r['prompt'])

    deltas = {s: [] for s in STYLES[1:]}
    for i, q in enumerate(ids['fit'], 1):
        means = {}
        for s in STYLES:
            path = OUT/'fit'/s/f'{q}.pt'
            if not path.exists():
                trace = generate(row(q, s), collect=True, capture_layers=[11])
                if trace['means'].shape != (1, 2, 3072):
                    raise ValueError('Unexpected Phi capture shape')
                save_tensor(path, dict(protocol=receipt, key=q, style=s, value=trace['means'][0, 0].clone(),
                                       response=trace['response'], response_tokens=trace['response_tokens']))
            saved = torch.load(path, map_location='cpu', weights_only=True)
            v = saved['value']
            if ((saved['protocol'], saved['key'], saved['style']) != (receipt, q, s)
                    or v.shape != (3072,) or not v.isfinite().all()):
                raise ValueError(f'Invalid fit trace {path}')
            means[s] = v
            old = phi.answer(OUT, q, s, receipt)
            if old is None:
                phi.save(OUT, q, s, receipt, saved)
            elif old != saved['response']:
                raise ValueError(f'Changed fit response {q}/{s}')
        for s in deltas:
            deltas[s].append(means[s] - means['neutral'])
        print(f'Fit {i}/{len(ids["fit"])}', flush=True)
    vectors = {s: torch.stack(d).mean(0) for s, d in deltas.items()}
    path = OUT/'vectors.pt'
    if path.exists():
        old = torch.load(path, map_location='cpu', weights_only=True)
        if old['protocol'] != receipt or any(not torch.equal(old['vectors'][s], v) for s, v in vectors.items()):
            raise ValueError('Frozen Phi directions changed')
    else:
        save_tensor(path, dict(protocol=receipt, vectors=vectors))
    for i, q in enumerate(ids['test'], 1):
        for arm in ARMS:
            if phi.answer(OUT, q, arm, receipt) is not None:
                continue
            if arm in EDITS:
                trace = generate(row(q, 'neutral'), target=11, group='answer',
                                 strength=-1., direction=vectors[EDITS[arm]])
            else:
                trace = generate(row(q, arm))
            phi.save(OUT, q, arm, receipt, trace)
        print(f'Test {i}/{len(ids["test"])}', flush=True)


def generate():
    import phi4_all_layer_diagnostic as hooks
    if hooks.GROUPS != ('answer', 'audio'):
        raise ValueError('Unexpected Phi activation group order')
    with gpu():
        native = hooks.engine.NativePhi(11)
        experiment(lambda r, **kw: hooks.generate(native, r, r['prompt'], max_new_tokens=1024, **kw))


def report(final=False):
    if not (OUT/'protocol.json').exists() and not final:
        print(f"Audio receipts {len(list((OUT/'audio').glob('*.json')))}/1000. See {OUT/'run.log'}")
        return
    plan, ids, _, receipt = inputs()
    rows = {}
    for arm in ARMS:
        questions = ids['test'] if arm in EDITS else ids['fit'] + ids['test']
        for q in questions:
            response = phi.answer(OUT, q, arm, receipt)
            if response is not None:
                rows[q, arm] = dict(question_id=q, response=response)
    print(f'{len(rows)}/1400 responses saved.')
    if final and len(rows) != 1400:
        raise RuntimeError('Incomplete LiveBench run')
    if not rows:
        return
    scores = dict(zip(rows, livebench.score(OUT/'release', plan['bank'], rows.values()), strict=True))
    results = {}
    for group, arms, pool in [('natural', STYLES, ids['fit']+ids['test']), ('test', ARMS, ids['test'])]:
        qs = [q for q in pool if all((q, a) in scores for a in arms)]
        if not qs:
            continue
        print(f'{group} · {len(qs)} matched prompts. Scores vs neutral, 95% CI in pp.')
        for arm in arms[1:]:
            for metric in ('livebench', 'strict_prompt'):
                pairs = [(scores[q, 'neutral'][metric], scores[q, arm][metric]) for q in qs]
                a, b = map(mean, zip(*pairs))
                stats = paired(pairs) if metric == 'strict_prompt' else paired_mean([y-x for x,y in pairs])
                ci = stats.get('ci95_gain_pp', stats.get('ci95_pp'))
                p = stats.get('mcnemar_exact_p', stats.get('p'))
                detail = f' [{ci[0]:+.2f}, {ci[1]:+.2f}] p={p:.4g}' if ci else ''
                print(f"  {arm} {metric} {a:.1%} -> {b:.1%} ({stats['gain_pp']:+.2f} pp){detail}")
                results[group, arm, metric] = dict(group=group, arm=arm, metric=metric, n=len(qs),
                                                   neutral=a, score=b, **stats)
    if final:
        write_json(OUT/'scores.json', [dict(question_id=q, arm=a, **m) for (q,a),m in scores.items()])
        write_json(OUT/'paired.json', dict(protocol=receipt, results=list(results.values())))


def worker(synthesize):
    for previous in (phi.SPOKEN_OUT, ROOT/'outputs/phi4-flipped-native-1024'):
        print(f'Waiting for {previous.name} if active.', flush=True)
        with lock(previous/'worker.lock', wait=True):
            pass
    with lock(phi.HANDOFF/'queue.lock', wait=True):
        plan = prepare()
        missing = audio_check(plan)
        phi.ensure_environment({})
        materialize(plan, missing, synthesize)
        subprocess.run([phi.PHI, '-u', __file__, 'generate'], cwd=ROOT, check=True)
        report(final=True)


def start(synthesize):
    if str(ROOT.parent) != '/workspace' or not phi.SCORER.is_file():
        raise RuntimeError('Start on the Phi machine using .venv-diffa/bin/python')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'worker.lock').open('a') as lease, (OUT/'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Already queued. Log: {log.name}')
            return
        if (OUT/'paired.json').exists() and phi.read(OUT/'paired.json')['protocol'] == inputs()[-1]:
            print('Phi LiveBench already scored.')
            return
        missing = audio_check(prepare())
        require_azure(missing, synthesize)
        cmd = [phi.SCORER, '-u', __file__, 'worker']
        if synthesize:
            cmd.append('--synthesize-missing')
        child = subprocess.Popen(cmd, cwd=ROOT, pass_fds=(lease.fileno(),), start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued spoken Phi LiveBench, PID {child.pid}. Log: {log.name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'start', 'worker', 'generate', 'summary', 'score'])
    parser.add_argument('--synthesize-missing', action='store_true', help='Use paid Azure TTS for missing WAVs.')
    args = parser.parse_args()
    if args.action == 'check':
        audio_check(prepare())
    elif args.action == 'start':
        start(args.synthesize_missing)
    elif args.action == 'worker':
        worker(args.synthesize_missing)
    elif args.action == 'generate':
        generate()
    else:
        report(args.action == 'score')


if __name__ == '__main__':
    main()
