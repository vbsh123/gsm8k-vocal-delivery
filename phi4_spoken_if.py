"""Phi-4, 1024 tokens. Spoken and flipped placements have independent protocols and scores."""
import argparse
from contextlib import redirect_stdout
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import select
import shutil
import signal
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from bbh_candidate_adapters import MODELS
import qwen_omni_text as qwen
from run_queues import flipped_budget, if_overnight, kimi_phi_space as space
from run_queues.kimi_spoken_audio import RUNS
from run_queues.kimi_x2_after_qwen import KIMI_PYTHON, OUT as HANDOFF, SCORER
from v2 import examples, recordings
from v2.benchmarks import ifeval, ifbench, mathif, pbif
from v2.experiment import row_id, save_tensor
from v2.recordings import clip_path
from v2.scoring import paired, paired_mean
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

DIFFA_WORDING = '--diffa-wording' in sys.argv[1:]
FLIPPED = '--flipped' in sys.argv[1:]
SPOKEN_OUT = ROOT / 'outputs/phi4-spoken-native-1024'
OUT = SPOKEN_OUT
if FLIPPED:
    OUT = ROOT / 'outputs/phi4-flipped-native-1024'
elif DIFFA_WORDING:
    OUT = ROOT / 'outputs/phi4-spoken-diffa-prompt-1024'
PHI = ROOT / '.venv-bbh-phi4/bin/python'
FOLLOWUP = ROOT / 'outputs/kimi-spoken-ifeval-1k-angry-l02-l12'
MODEL = MODELS['phi4']
MANIFEST = ROOT / 'data/kimi-spoken-if-source.json.gz'
TASKS = {'ifeval': ifeval, 'ifbench': ifbench, 'mathif': mathif, 'pbif': pbif}
SIZES = dict(ifeval=508, ifbench=300, mathif=420, pbif=198)
METRICS = dict(ifeval=('strict_prompt', 'loose_prompt'), ifbench=('strict_prompt', 'loose_prompt'),
               mathif=('correct', 'hard', 'soft'), pbif=('constraints', 'all_seven'))
INSTRUCTION = 'Follow the instructions in the audio.'
NATIVE = '<|user|><|audio_1|>' + INSTRUCTION + '<|end|><|assistant|>'
ALIGNED = '<|user|>This is the audio: <|audio_1|>. ' + INSTRUCTION + '<|end|><|assistant|>'
CHAT = ALIGNED if DIFFA_WORDING else NATIVE
NATURAL = ('neutral', 'angry')
EDITS = {'L11': [[11, 'answer']], 'L0+L11': [[0, 'audio'], [11, 'answer']]}
ARMS = (*NATURAL, *EDITS)


def read(path):
    return json.loads(path.read_text())


class AlignedProcessor:
    """Adapt the legacy generator locally without changing other Phi experiments."""
    def __init__(self, processor):
        self.processor = processor
        self.batch_decode = processor.batch_decode

    def __call__(self, *, text, **kwargs):
        if text != NATIVE:
            raise ValueError('Unexpected Phi user template')
        return self.processor(text=ALIGNED, **kwargs)


def flipped_plan(task, out, bank):
    """Verify the full written DIFFA cohort, then keep only neutral and angry."""
    ref = if_overnight.reference()
    if task == 'ifeval':
        bank.update(ref['ifeval_extra'])
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        write_json(tmp/'bank.json', bank)
        args = argparse.Namespace(run=tmp, bank=tmp/'bank.json', ids=None, limit=None, model='phi4',
                                  placement='flipped', styles=list(if_overnight.STYLES), budget=1024,
                                  voice='en-US-JennyNeural', intensity=1.5, instruction=None, carrier=examples.CARRIER)
        # This intermediate plan includes three extra styles only to validate the reference hash.
        with redirect_stdout(None):
            examples.prepare(TASKS[task], task, args)
        plan = read(tmp/'plan.json')
        ordered = sorted(plan['records'], key=row_id)
        if sha256(json.dumps(ordered, sort_keys=True).encode()).hexdigest() != ref['tasks'][task]['records_sha256']:
            raise ValueError(f'{task}: flipped prompts differ from DIFFA')
        plan['styles'] = list(NATURAL)
        plan['records'] = [r for r in plan['records'] if r['style'] in NATURAL]
        plan['requests'] = {k:v for k,v in plan['requests'].items() if v['style'] in NATURAL}
        freeze(out/'plan.json', plan)
        if not all((out/'audio'/f'{key}.json').is_file() for key in plan['requests']):
            manifest = tmp/'manifest.jsonl'
            rows = []
            for key, req in plan['requests'].items():
                style = req['style']
                roots = [if_overnight.RUNS['kimi'], flipped_budget.RUNS, OUT]
                paths = [root/t/'audio'/f'{key}.wav' for root in roots for t in TASKS]
                paths.append(ROOT/'outputs/diffa-terrified-spoken-to-flipped/carriers'/f'{style}.wav')
                wav = tmp/f'{style}.wav'
                wav.write_bytes(flipped_budget.carrier(style, paths))
                rows.append(dict(provider='azure', request=req['ssml'], audio_path=wav.name))
            manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            recordings.audio(out, plan, manifest)
    return plan


def prepare(task):
    out = OUT / task
    src = out if FLIPPED else RUNS / task
    with gzip.open(MANIFEST, 'rt') as stream:
        reference = json.load(stream)[task]
    plan = flipped_plan(task, out, reference['bank']) if FLIPPED else read(src/'plan.json')
    sha = digest(src/'plan.json')
    size = 541 if FLIPPED and task == 'ifeval' else SIZES[task]
    placement = 'flipped' if FLIPPED else 'spoken'
    if (plan['benchmark'] != task or plan['placement'] != placement or plan['voice'] != 'en-US-JennyNeural'
            or len(plan['bank']) != size or plan['bank'] != reference['bank']):
        raise ValueError(f'Unexpected {placement} input bank in {src}')
    if not (out / 'split.json').exists():
        examples.canonical_split(out, plan)
    fit, test = examples.split_ids(out / 'split.json', plan['bank'], task)
    if len(fit) != size//2 or len(fit) + len(test) != size:
        raise ValueError('Expected the complete half/half split')
    orders = list(pbif.ORDERS) if task == 'pbif' else ['']
    records = {}
    for r in plan['records']:
        if r['style'] not in NATURAL:
            continue
        key = r['question_id'], r['order'], r['style']
        if key in records or (not FLIPPED and r['prompt'] != INSTRUCTION) or plan['requests'][r['clip']]['style'] != r['style']:
            raise ValueError(f'Invalid input {key}')
        records[key] = r
    if set(records) != {(q, o, s) for q in fit + test for o in orders for s in NATURAL}:
        raise ValueError(f'Incomplete {placement} {task} plan')
    # Only share input recordings. All natural controls come from Phi.
    expected = {(q,o,s): h for q,o,s,h,_ in reference['clips'] if s in NATURAL}
    hashes = {r['clip']: flipped_budget.WAV_HASHES[r['style']] if FLIPPED else expected[key]
              for key,r in records.items()}
    if len(hashes) != (len(NATURAL) if FLIPPED else len(records)) or not all(hashes.values()):
        raise ValueError(f'Missing {task} recording hashes')
    spec = dict(task=task, source=sha, hashes=hashes, model=MODEL, seed=42, prompt=CHAT,
                budget=1024, fit=fit, test=test, orders=orders, edits=EDITS,
                direction='angry-minus-neutral', strength=-1, groups=['answer', 'audio'])
    if FLIPPED:
        spec.update(placement=placement, carrier=examples.CARRIER, prompt=NATIVE.replace(INSTRUCTION, '{task}'))
    freeze(out / 'protocol.json', spec)
    return spec, records, digest(out / 'protocol.json')


def audio(task, spec, record):
    clip = record['clip']
    path = clip_path((OUT if FLIPPED else RUNS) / task, clip)
    expected = spec['hashes'][clip]
    if read(path.with_suffix('.json'))['audio_sha256'] != expected:
        raise ValueError(f'Changed input: {path}')
    return dict(audio_file=str(path), audio_sha256=expected, prompt=record['prompt'])


def check(task):
    spec, records, _ = prepare(task)
    clips = {r['clip']:r for r in records.values()}
    for r in clips.values():
        audio(task, spec, r)
    print(f'{task}: {len(clips)} verified WAVs, {len(spec["fit"])} fit / {len(spec["test"])} test, '
          f'{len(records) + 2*len(spec["test"])*len(spec["orders"])} generations.', flush=True)


def answer(out, key, arm, protocol):
    path = out / 'answers' / arm / (key + '.json')
    if not path.exists():
        return None
    a = read(path)
    if (a.get('protocol'), a.get('key'), a.get('arm')) != (protocol, key, arm) or not isinstance(a.get('response'), str):
        raise ValueError(f'Incompatible answer {path}')
    return a['response']


def save(out, key, arm, protocol, trace):
    write_json(out / 'answers' / arm / (key + '.json'),
               dict(protocol=protocol, key=key, arm=arm, response=trace['response'],
                    response_tokens=trace['response_tokens']))


def fit_vectors(task, spec, records, receipt, generate):
    import torch
    out = OUT / task
    deltas = []
    for i, q in enumerate(spec['fit'], 1):
        for order in spec['orders']:
            key = row_id(records[q, order, 'neutral'])
            path = out / 'pairs' / (key + '.pt')
            if not path.exists():
                traces = {}
                for style in NATURAL:
                    r = records[q, order, style]
                    trace = generate(audio(task, spec, r), collect=True, capture_layers=[0, 11])
                    traces[style] = {k: trace[k] for k in ('means', 'response', 'response_tokens')}
                save_tensor(path, dict(protocol=receipt, key=key, traces=traces))
            pair = torch.load(path, map_location='cpu', weights_only=True)
            if (pair['protocol'], pair['key']) != (receipt, key):
                raise ValueError(f'Incompatible fit pair {path}')
            if set(pair['traces']) != set(NATURAL):
                raise ValueError(f'Incomplete fit pair {path}')
            for style, trace in pair['traces'].items():
                v = trace['means']
                if v.shape != (2, 2, 3072) or not v.isfinite().all():
                    raise ValueError(f'Invalid activation shape or values in {path}')
                previous = answer(out, key, style, receipt)
                if previous is None:
                    save(out, key, style, receipt, trace)
                elif previous != trace['response']:
                    raise ValueError(f'Fit answer changed: {key}')
            deltas.append(pair['traces']['angry']['means'] - pair['traces']['neutral']['means'])
        print(f'{task}: fit {i}/{len(spec["fit"])}', flush=True)
    values = torch.stack(deltas).mean(0)
    path = out / 'vectors.pt'
    if path.exists():
        old = torch.load(path, map_location='cpu', weights_only=True)
        if old['protocol'] != receipt or not torch.equal(old['means'], values):
            raise ValueError(f'Changed directions in {path}')
    else:
        save_tensor(path, dict(protocol=receipt, means=values))
    return {(0, 'audio'): values[0, 1], (11, 'answer'): values[1, 0]}


def generate_task(task, generate):
    spec, records, receipt = prepare(task)
    out = OUT / task
    vectors = fit_vectors(task, spec, records, receipt, generate)
    for i, q in enumerate(spec['test'], 1):
        for order in spec['orders']:
            key = row_id(records[q, order, 'neutral'])
            for arm in ARMS:
                if answer(out, key, arm, receipt) is not None:
                    continue
                style = 'angry' if arm == 'angry' else 'neutral'
                edits = [dict(layer=l, group=g, strength=spec['strength'], direction=vectors[l, g])
                         for l, g in EDITS.get(arm, [])]
                trace = generate(audio(task, spec, records[q, order, style]), interventions=edits or None)
                save(out, key, arm, receipt, trace)
        print(f'{task}: test {i}/{len(spec["test"])}', flush=True)


def generate(task):
    import phi4_all_layer_diagnostic as hooks
    if hooks.GROUPS != ('answer', 'audio'):
        raise ValueError('Unexpected activation group order')
    with gpu():
        native = hooks.engine.NativePhi(11)
        if DIFFA_WORDING:
            native.processor = AlignedProcessor(native.processor)
        generate_task(task, lambda r, **kw: hooks.generate(native, r, r['prompt'], max_new_tokens=1024, **kw))

def complete(task):
    out = OUT / task
    return ((out / 'paired.json').is_file() and (out / 'protocol.json').is_file()
            and read(out / 'paired.json')['protocol'] == digest(out / 'protocol.json'))


def score(task, live=False):
    spec, records, receipt = prepare(task)
    out, src = OUT / task, RUNS / task
    bank = read((out if FLIPPED else src) / 'plan.json')['bank']
    results = {}
    for order in spec['orders']:
        batches = {a: [] for a in ARMS}
        ids = {a: [] for a in ARMS}
        test = set(spec['test'])
        for q in spec['fit'] + spec['test']:
            r = records[q, order, 'neutral']
            arms = ARMS if q in test else NATURAL
            texts = {a: answer(out, row_id(r), a, receipt) for a in arms}
            if not live and None in texts.values():
                raise ValueError(f'Missing answer for {task} {order} {q}')
            for arm, text in texts.items():
                if text is not None:
                    ids[arm].append(q)
                    batches[arm].append(dict(r, response=text))
        values = {}
        for arm, rows in batches.items():
            scores = TASKS[task].score(src / 'release', bank, rows) if rows else []
            values[arm] = dict(zip(ids[arm], scores, strict=True))
        for label, cohort, arms in [('natural', spec['fit'] + spec['test'], NATURAL),
                                     ('test', spec['test'], ARMS)]:
            common = [q for q in cohort if all(q in values[a] for a in arms)]
            if not common:
                continue
            for metric in METRICS[task]:
                for ref, arm in [('neutral', a) for a in arms[1:]] + ([('L11', 'L0+L11')] if label == 'test' else []):
                    pairs = [(values[ref][q][metric], values[arm][q][metric]) for q in common]
                    delta = [b-a for a,b in pairs]
                    stats = {}
                    if not live:
                        stats = paired_mean(delta) if metric in ('soft','constraints') else paired(pairs)
                    stats.update(n=len(common), baseline=mean(a for a,b in pairs),
                                 rate=mean(b for a,b in pairs), gain_pp=100*mean(delta))
                    name = ' '.join(filter(None, (order, label, metric, arm, 'vs', ref)))
                    results[name] = stats
    if not live:
        write_json(out / 'paired.json', dict(protocol=receipt, results=results))
    return results


def summary(task):
    out = OUT / task
    if not (out / 'protocol.json').exists():
        print(f'{task}: pending')
        return
    spec = read(out / 'protocol.json')
    n = len(spec['orders']) * len(spec['test'])
    progress = []
    for arm in ARMS:
        done = len(list((out / 'answers' / arm).glob('*.json')))
        total = n + len(spec['orders'])*len(spec['fit']) if arm in NATURAL else n
        progress.append(f'{arm} {done}/{total}')
    final = complete(task)
    print(f'{task} {"scored" if final else "live"}: ' + ', '.join(progress), flush=True)
    results = read(out / 'paired.json')['results'] if final else score(task, live=True)
    for name, r in results.items():
        detail = ''
        if final:
            ci = r.get('ci95_gain_pp', r.get('ci95_pp'))
            p = r.get('mcnemar_exact_p', r.get('p'))
            if 'wins' in r:
                detail += f", {r['wins']} rescued / {r['losses']} broken"
            if ci is not None:
                detail += f', 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] pp, p={p:.4g}'
        print(f"  {name} N={r['n']}: {r['baseline']:.1%} -> {r['rate']:.1%} ({r['gain_pp']:+.2f} pp){detail}")


def space_needed():
    folder = space.HUB / ('models--' + MODEL['model'].replace('/', '--')) / 'snapshots' / MODEL['revision']
    cached = sum(p.stat().st_size for p in folder.rglob('*.safetensors') if p.is_file())
    return max(0, int(MODEL['weights_gib'] * space.GIB) - cached) + (4 if PHI.is_file() else 15) * space.GIB


def command(python, action, *tasks):
    args = [python, '-u', __file__, action, *tasks]
    if FLIPPED:
        args.append('--flipped')
    if DIFFA_WORDING:
        args.append('--diffa-wording')
    return args


def stop_exact(python, script, *args):
    """Match the queue's exact Python child in this checkout."""
    expected = b'\0'.join(map(os.fsencode, [python, '-u', ROOT / script, *args])) + b'\0'
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if (proc/'cmdline').read_bytes() != expected or (proc/'cwd').readlink() != ROOT:
                continue
            pid = int(proc.name)
            print(f'Stopping PID {pid}: {script} {" ".join(args)}', flush=True)
            if not (hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal')):
                # Some conda builds lack pidfds. Recheck via the same open /proc directory
                # so a recycled PID cannot match a new process during the wait.
                with (proc/'cmdline').open('rb', buffering=0) as cmd:
                    if cmd.read() != expected:
                        continue
                    os.kill(pid, signal.SIGTERM)
                    deadline = time.monotonic() + 30
                    while os.pread(cmd.fileno(), 1, 0):
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f'PID {pid} has not exited. No forced kill attempted.')
                        time.sleep(0.2)
                continue
            fd = os.pidfd_open(pid)
            try:
                if (proc/'cmdline').read_bytes() != expected:
                    continue
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                poll = select.poll()
                poll.register(fd, select.POLLIN)
                if not poll.poll(30000):
                    raise TimeoutError(f'PID {proc.name} has not exited. No forced kill attempted.')
            finally:
                os.close(fd)
        except (FileNotFoundError, ProcessLookupError):
            continue


def release_candidates(kimi, omni):
    candidates = {}
    if kimi:
        candidates.update(space.KIMI)
    if omni:
        candidates[qwen.MODEL.replace('/', '--')] = qwen.REVISION
    return candidates


def reclaimable(repo, revision):
    folder = space.HUB / ('models--' + repo)
    blobs = set()
    for p in (folder/'snapshots'/revision).rglob('*'):
        if p.suffix in ('.safetensors', '.bin', '.pt', '.pth') and p.is_symlink() and p.is_file():
            blob = p.resolve()
            if blob.parent == folder/'blobs' and blob.stat().st_nlink == 1:
                blobs.add(blob)
    return sum(p.stat().st_blocks * 512 for p in blobs)


def disk_check(release):
    needed = space_needed()
    free = shutil.disk_usage(ROOT).free
    available = free
    for repo, revision in release.items():
        size = reclaimable(repo, revision)
        print(f'{repo}: {size/space.GIB:.2f} GiB potentially reclaimable.', flush=True)
        available += size
    gap = max(0, needed - available)
    print(f'Phi disk: {free/space.GIB:.2f} GiB free, about {needed/space.GIB:.2f} needed, '
          f'{gap/space.GIB:.2f} GiB projected shortfall.', flush=True)
    if gap:
        raise RuntimeError(f'Insufficient disk for Phi. Short by {gap/space.GIB:.2f} GiB. Kimi left untouched.')


def preflight(tasks, release):
    for task in tasks:
        check(task)
    if not PHI.is_file() and (not shutil.which('conda') or not (ROOT/'setup_bbh_candidate.sh').is_file()):
        raise RuntimeError('Need conda and setup_bbh_candidate.sh to install Phi.')
    disk_check(release)


def worker(tasks, replace, release):
    pending = [t for t in tasks if not complete(t)]
    if not pending:
        print('All requested tasks already scored.')
        return
    if FLIPPED:
        print('Waiting for the native spoken Phi worker to finish.', flush=True)
        with lock(SPOKEN_OUT/'worker.lock', wait=True):
            print('Spoken worker lock released.', flush=True)
    if replace or release:
        if ROOT.parent != Path('/workspace') or not SCORER.is_file():
            raise RuntimeError('Run the Kimi handoff on Phi.')
        preflight(pending, release)
    if replace:
        # The conditional worker can take queue.lock the moment the main worker exits.
        stop_exact(SCORER, 'kimi_ifeval_l02_l12.py', 'worker')
        stop_exact(KIMI_PYTHON, 'kimi_ifeval_l02_l12.py', 'generate')
    with lock(FOLLOWUP / 'worker.lock', wait=True):
        if replace:
            # The parent uses check=True, so termination ends the queue before the next task.
            for task in TASKS:
                for python, action in [(KIMI_PYTHON, 'generate'), (SCORER, 'score')]:
                    stop_exact(python, 'kimi_spoken_l12.py', action, task, '--budget', '1024')
        print('Waiting for the shared queue lock.', flush=True)
        with lock(HANDOFF / 'queue.lock', wait=True):
            if not (replace or release):
                for task in pending:
                    check(task)
            run_pending(pending, release)


def ensure_environment(release):
    os.environ.update(HF_HOME=str(space.HUB.parent), HF_HUB_CACHE=str(space.HUB),
                      HUGGINGFACE_HUB_CACHE=str(space.HUB), HF_HUB_DISABLE_XET='1',
                      HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0')
    os.environ.pop('TRANSFORMERS_CACHE', None)
    needed = space_needed()
    if release and shutil.disk_usage(ROOT).free < needed:
        with gpu():
            for repo, revision in release.items():
                if shutil.disk_usage(ROOT).free >= needed:
                    break
                space.reclaim_weights(repo.replace('--', '/', 1), needed, revision=revision)
    free = shutil.disk_usage(ROOT).free
    if free < needed:
        raise RuntimeError(f'Phi needs about {needed/space.GIB:.1f} GiB, {free/space.GIB:.1f} free. '
                           'Free space and run start again.')
    verify = [PHI, '-c', 'import torch, transformers, peft, phi4_all_layer_diagnostic; '
              'assert transformers.__version__=="4.48.2" and torch.__version__.split("+")[0]=="2.6.0"']
    if not PHI.is_file() or subprocess.run(verify, cwd=ROOT).returncode:
        subprocess.run(['bash', 'setup_bbh_candidate.sh', 'phi4'], cwd=ROOT, check=True)
        subprocess.run(verify, cwd=ROOT, check=True)


def run_pending(pending, release):
    ensure_environment(release)
    for task in pending:
        for python, action in [(PHI, 'generate'), (SCORER, 'score')]:
            subprocess.run(command(python, action, task), cwd=ROOT, check=True)
        if not complete(task):
            raise RuntimeError(f'No verified scores for {task}')


def start(tasks, replace=False, release=False, release_qwen=False):
    if ROOT.parent != Path('/workspace') or not SCORER.is_file():
        raise RuntimeError('Run on Phi with the existing .venv-diffa scoring environment.')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'worker.lock').open('a') as lease, (OUT / 'run.log').open('a') as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'Already queued. Log: {log.name}')
            return
        if all(complete(t) for t in tasks):
            print('All requested tasks already scored.')
            return
        if FLIPPED:
            for task in tasks:
                if not complete(task):
                    check(task)
        if replace or release or release_qwen:
            disk_check(release_candidates(release, release_qwen))
        cmd = command(sys.executable, 'worker', *tasks)
        if replace:
            cmd.append('--replace-kimi-1k')
        if release:
            cmd.append('--release-kimi-weights')
        if release_qwen:
            cmd.append('--release-qwen-weights')
        child = subprocess.Popen(cmd, cwd=ROOT,
                                 pass_fds=(lease.fileno(),), start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f'Queued {", ".join(tasks)} on Phi, PID {child.pid}. Log: {log.name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'start', 'worker', 'generate', 'score', 'summary'])
    parser.add_argument('tasks', nargs='*')
    parser.add_argument('--flipped', action='store_true',
                        help='Queue written tasks with spoken carriers after the native spoken Phi run')
    parser.add_argument('--diffa-wording', action='store_true',
                        help='Add the DIFFA wrapper text in a separate run directory')
    parser.add_argument('--replace-kimi-1k', action='store_true',
                        help='After preflight stop spoken Kimi L12 1k and its optional L02/L12 follow-up')
    parser.add_argument('--release-kimi-weights', action='store_true',
                        help='If short of disk, evict verified Kimi checkpoint files after acquiring the GPU')
    parser.add_argument('--release-qwen-weights', action='store_true',
                        help='If still short of disk, allow eviction of verified Qwen Omni weights')
    args = parser.parse_args()
    release = release_candidates(args.release_kimi_weights, args.release_qwen_weights)
    if FLIPPED and (DIFFA_WORDING or args.replace_kimi_1k or release):
        parser.error('Flipped runs use native Phi wording and wait without stopping workers or deleting weights.')
    if args.replace_kimi_1k and args.action not in ('start', 'worker'):
        parser.error('Replacement requires start or worker')
    if release and args.action not in ('start', 'worker', 'check'):
        parser.error('Cache options require start, worker or check')
    tasks = args.tasks or (list(TASKS) if FLIPPED or DIFFA_WORDING or (args.action == 'summary' and (OUT/'ifeval').exists())
                           else ['ifbench', 'mathif', 'pbif'])
    if not set(tasks) <= TASKS.keys() or len(tasks) != len(set(tasks)):
        parser.error('Use distinct tasks from ' + ', '.join(TASKS))
    if args.action == 'start':
        start(tasks, args.replace_kimi_1k, args.release_kimi_weights, args.release_qwen_weights)
    elif args.action == 'worker':
        worker(tasks, args.replace_kimi_1k, release)
    elif args.action == 'check':
        for t in tasks:
            check(t)
        disk_check(release)
    elif args.action == 'summary':
        for t in tasks:
            summary(t)
    elif len(tasks) != 1:
        parser.error('Supply one task for generation or scoring')
    elif args.action == 'generate':
        generate(tasks[0])
    else:
        score(tasks[0])
        summary(tasks[0])


if __name__ == '__main__':
    main()
