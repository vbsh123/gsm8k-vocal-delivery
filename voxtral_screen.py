"""Natural Voxtral delivery screen. No steering or layer selection."""
import argparse
from base64 import b64encode
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import random
from statistics import mean
import tarfile
import time
from zipfile import ZipFile, is_zipfile

import omni_ifeval as omni
from qwen3_ifeval import stage_written
from v2 import examples
from v2.benchmarks import ifeval, mathif, pbif
from v2.scoring import paired, paired_mean
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, seed, write_json

MODEL = 'mistralai/Voxtral-Mini-3B-2507'
REV = '3060fe34b35ba5d44202ce9ff3c097642914f8f3'
OUT = ROOT/'outputs/voxtral-mini-3b-dev64'
STYLES = ('neutral', 'angry')
BUDGET = 1024
TASKS = {'ifeval': ifeval, 'pbif': pbif, 'mathif': mathif}
ARCHIVES = {'pbif': 'kimi-pbif-spoken-audio.zip', 'mathif': 'mathif-spoken-inputs.tar.gz'}
SPOKEN_AUDIO = Path(os.getenv('HF_HOME', '/dev/shm/voxtral-mini'))/'dev64-audio'


def plan():
    with gzip.open(omni.SOURCE, 'rt') as f:
        source = json.load(f)
    banks, splits, jobs = {}, {}, []
    for task, module in TASKS.items():
        bank = banks[task] = source[task]['bank']
        folder = OUT/task
        # The canonical collection pool is further partitioned into fit and development.
        with redirect_stdout(io.StringIO()):
            examples.canonical_split(folder, dict(benchmark=task, bank=bank))
        pool, test = examples.split_ids(folder/'split.json', bank, task)
        dev = random.Random(42).sample(pool, 64)
        splits[task] = dict(dev=dev, test=test, fit=[q for q in pool if q not in dev])
        for q in dev:
            for order, text in module.prompts(bank[q]).items():
                for place in (('spoken', 'written') if task == 'ifeval' else ('written',)):
                    for style in STYLES:
                        clip = f'{q if place == "spoken" else "written"}/{style}.wav'
                        prompt = module.INSTRUCTION if place == 'spoken' else text
                        jobs.append(dict(task=task, q=q, order=order, placement=place,
                                         style=style, prompt=prompt, clip=clip))
    _, hashes, _ = omni.plan()
    for job in jobs:
        job['sha256'] = hashes[job['clip']]
    protocol = dict(model=MODEL, revision=REV, transformers='4.57.6', mistral_common='1.8.5',
                    budget=BUDGET, styles=list(STYLES), splits=splits, seed=42, do_sample=False,
                    mode='audio instruct, audio first', precision='bf16', carrier=omni.CARRIER,
                    manifest=digest(omni.SOURCE), scorers=[ifeval.REVISION, pbif.CODE_REV, mathif.CODE_REV])
    if len(jobs) != 640 or len({answer_path(j) for j in jobs}) != len(jobs):
        raise ValueError('Unexpected Voxtral screen plan')
    freeze(OUT/'protocol.json', protocol)
    return banks, jobs, digest(OUT/'protocol.json')


def spoken_plan(original, parent):
    """Pair the extra spoken arms with the exact written development items."""
    with gzip.open(omni.SOURCE, 'rt') as f:
        manifest = json.load(f)
    jobs = []
    for task in ARCHIVES:
        clips = {(q, order, style): (h, size) for q, order, style, h, size in manifest[task]['clips']}
        for j in original:
            if j['task'] != task or j['placement'] != 'written':
                continue
            h, size = clips[j['q'], j['order'], j['style']]
            jobs.append(dict(j, placement='spoken', clip=h+'.wav', sha256=h, size=size,
                             prompt=TASKS[task].INSTRUCTION))
    if len(jobs) != 384 or len({answer_path(j) for j in jobs}) != 384:
        raise ValueError('Expected 256 spoken PBIF and 128 spoken MathIF answers')
    path = OUT/'spoken-followup/protocol.json'
    freeze(path, dict(parent=parent, jobs=jobs))
    return jobs, digest(path)


def archive_files(task):
    name = ARCHIVES[task]
    pattern = name.split('.')[0]+'*'
    for folder in (Path(os.getenv('OMNI_ARCHIVES', '/workspace')), ROOT, ROOT/'outputs', Path('/dev/shm')):
        for p in sorted(folder.glob(pattern)):
            if p.is_file() and (p.name == name.split('.')[0] or p.name.endswith(('.zip', '.tar.gz', '.tgz'))):
                yield p


def wavs(path, sizes):
    # Never extract member names. Match the original bytes, including both PBIF orders.
    if is_zipfile(path):
        with ZipFile(path) as z:
            for entry in z.infolist():
                if entry.file_size in sizes and entry.filename.lower().endswith('.wav'):
                    yield z.read(entry)
    else:
        with tarfile.open(path, 'r|*', bufsize=1024*1024) as tar:
            for member in tar:
                if member.isfile() and member.size in sizes and member.name.lower().endswith('.wav'):
                    with tar.extractfile(member) as stream:
                        yield stream.read()


def stage_spoken(jobs):
    for task, name in ARCHIVES.items():
        clips = {j['sha256']: j['size'] for j in jobs if j['task'] == task}
        missing = {h for h in clips if not (SPOKEN_AUDIO/(h+'.wav')).is_file()
                   or digest(SPOKEN_AUDIO/(h+'.wav')) != h}
        if missing:
            sizes = {clips[h] for h in missing}
            for path in archive_files(task):
                print(f'Checking {path} for {len(missing)} {task} recordings.')
                for data in wavs(path, sizes):
                    h = sha256(data).hexdigest()
                    if h in missing:
                        atomic_bytes(SPOKEN_AUDIO/(h+'.wav'), data)
                        missing.remove(h)
                    if not missing:
                        break
                if not missing:
                    break
        if missing:
            raise FileNotFoundError(f'Missing {len(missing)} verified {task} WAVs. Check /workspace/{name}.')
        print(f'Verified {len(clips)} spoken {task} clips in {SPOKEN_AUDIO}.')


def verify_audio(banks, jobs):
    _, hashes, _ = omni.plan()
    ids = [j['q'] for j in jobs if j['placement'] == 'spoken' and j['style'] == 'neutral']
    folder = Path(os.getenv('OMNI_ARCHIVES', '/workspace'))
    stage_written(folder, hashes, STYLES)
    omni.stage_audio(banks['ifeval'], hashes, ids, folder, ('spoken', 'written'), styles=STYLES)
    omni.check_audio(banks['ifeval'], hashes, ids, ('spoken', 'written'), styles=STYLES)


def answer_path(j):
    return OUT/j['task']/j['placement']/(j['order'] or 'default')/j['q']/(j['style']+'.json')


def saved(job, receipt):
    path = answer_path(job)
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if row['job'] != job or row['protocol'] != receipt or not isinstance(row['response'], str):
        raise ValueError(f'Incompatible saved response at {path}')
    return row


def inputs(processor, job):
    extra = job['task'] in ARCHIVES and job['placement'] == 'spoken'
    wav = (SPOKEN_AUDIO if extra else omni.AUDIO)/job['clip']
    content = [
        dict(type='input_audio', input_audio=dict(format='wav', data=b64encode(wav.read_bytes()).decode())),
        dict(type='text', text=job['prompt']),
    ]
    batch = processor.apply_chat_template([dict(role='user', content=content)])
    if 'input_features' not in batch or not (batch.input_ids == 24).any():
        raise ValueError(f'No audio encoded for {wav}')
    return batch


def generate(model, processor, job):
    batch = inputs(processor, job).to(model.device, dtype=model.dtype)
    return generate_batch(model, processor, batch)


def generate_batch(model, processor, batch):
    prefix = batch.input_ids.shape[1]
    output = model.generate(**batch, do_sample=False, max_new_tokens=BUDGET, use_cache=True,
                            pad_token_id=11, eos_token_id=2)
    tokens = output[0, prefix:].tolist()
    text = processor.batch_decode([tokens], skip_special_tokens=True)[0]
    n = len(tokens) - int(tokens[-1:] == [2])
    return dict(response=text, token_ids=tokens, output_tokens=n, cutoff=n == BUDGET,
                input_tokens=prefix, audio_slots=int((batch.input_ids == 24).sum()))


def cache(task):
    return omni.CACHE if task == 'ifeval' else OUT/task/'release'


def summarize(banks, jobs, receipt, show=False, *, spoken=False):
    print('Voxtral Mini 3B · development only · neutral → angry · unadjusted paired tests')
    for task, benchmark in TASKS.items():
        group = [j for j in jobs if j['task'] == task]
        if not group:
            continue
        rows = [saved(j, receipt) for j in group]
        done = [r for r in rows if r is not None]
        print(f'{task} {len(done)}/{len(group)} answers ({len(done)/len(group):.1%})')
        matched = []
        for i in range(0, len(rows), 2):
            a, b = rows[i:i+2]
            if a and b:
                matched.extend([a, b])
        if not matched:
            continue
        scores = benchmark.score(cache(task), banks[task],
                                 [dict(question_id=r['job']['q'], response=r['response']) for r in matched])
        pairs = {}
        for i in range(0, len(matched), 2):
            j = matched[i]['job']
            label = (j['placement']+' '+j['order']).strip()
            pairs.setdefault(label, []).append(scores[i:i+2])
            if show and len(pairs[label]) <= 2:
                print(j['q'], label, benchmark.prompts(banks[task][j['q']])[j['order']][:220])
                for r in matched[i:i+2]:
                    print(r['job']['style'], repr(r['response'][:250]))
        results = {}
        for label, group_scores in pairs.items():
            for metric in group_scores[0][0]:
                if metric == 'instructions':
                    continue
                values = [[mean(s[metric]) if metric.endswith('_instructions') else s[metric]
                           for s in pair] for pair in group_scores]
                binary = isinstance(values[0][0], bool)
                stats = paired(values) if binary else paired_mean([y-x for x, y in values])
                p = stats.get('mcnemar_exact_p', stats.get('p'))
                pv = 'n/a' if p is None else f'{p:.4g}'
                before, after = map(mean, zip(*values))
                name = label+' '+metric
                results[name] = dict(n=len(values), before=before, after=after, **stats)
                print(f"  {name} N={len(values)} {before:.1%} → {after:.1%} "
                      f"({stats['gain_pp']:+.2f} pp) p={pv}")
        print('  Empty', sum(not r['response'].strip() for r in done), 'at limit',
              sum(r['cutoff'] for r in done), 'mean tokens', round(mean(r['output_tokens'] for r in done), 1))
        if len(done) == len(group):
            result_path = OUT/task/('spoken-paired.json' if spoken else 'paired.json')
            write_json(result_path, dict(protocol=receipt, results=results,
                       scores=[dict(job=r['job'], scores=s) for r, s in zip(matched, scores, strict=True)]))


def load_model():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import VoxtralForConditionalGeneration, VoxtralProcessor
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print('Downloading Voxtral into shared memory. Only the Transformers weight shards are needed.')
    path = snapshot_download(MODEL, revision=REV, max_workers=2,
                             allow_patterns=['model-*.safetensors', 'model.safetensors.index.json',
                                             'config.json', 'generation_config.json',
                                             'preprocessor_config.json', 'tekken.json'])
    processor = VoxtralProcessor.from_pretrained(path, local_files_only=True)
    if (processor.tokenizer.eos_token_id, processor.tokenizer.pad_token_id) != (2, 11):
        raise ValueError('Unexpected Voxtral special tokens')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Voxtral screen needs a BF16 CUDA GPU.')
    seed()
    model = VoxtralForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa'
    ).eval()
    if model.config.audio_token_id != 24:
        raise ValueError('Unexpected Voxtral audio token')
    return model, processor


def run(jobs, receipt):
    todo = [j for j in jobs if saved(j, receipt) is None]
    if not todo:
        return
    import torch
    print('Waiting for the shared GPU lock and an idle GPU.')
    with gpu(), torch.inference_mode():
        model, processor = load_model()
        for i, job in enumerate(todo, len(jobs)-len(todo)+1):
            start = time.monotonic()
            result = generate(model, processor, job)
            write_json(answer_path(job), dict(job=job, protocol=receipt, seconds=time.monotonic()-start, **result))
            print(f"{i}/{len(jobs)} ({i/len(jobs):.1%}) {job['task']} {job['placement']} "
                  f"{job['q']} {job['order']} {job['style']} {result['output_tokens']} tokens "
                  f"{result['response'][:80]!r}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'run', 'summary', 'examples',
                                           'spoken', 'spoken-check', 'spoken-summary', 'spoken-examples'])
    action = parser.parse_args().action
    banks, jobs, receipt = plan()
    if action.startswith('spoken') or (action == 'summary' and (OUT/'spoken-followup/protocol.json').exists()):
        if action == 'summary':
            summarize(banks, jobs, receipt)
        extra, token = spoken_plan(jobs, receipt)
        if action in ('spoken', 'spoken-check'):
            stage_spoken(extra)
            if action == 'spoken-check':
                return
            print('Spoken inputs ready. Waiting for the current Voxtral run to finish.')
            with lock(OUT/'launch.lock', wait=True), lock(OUT/'worker.lock', wait=True):
                run(extra, token)
        print('Spoken follow-up · PBIF and MathIF')
        summarize(banks, extra, token, show=action == 'spoken-examples', spoken=True)
        return
    if action in ('check', 'run'):
        verify_audio(banks, jobs)
        for name, benchmark in TASKS.items():
            q = next(j['q'] for j in jobs if j['task'] == name)
            benchmark.score(cache(name), banks[name], [dict(question_id=q, response='Checker preflight.')])
        print('Verified scorers. 640 answers planned. Held-out test questions excluded.')
        if action == 'check':
            return
        with lock(OUT/'worker.lock'):
            run(jobs, receipt)
    summarize(banks, jobs, receipt, action == 'examples')


if __name__ == '__main__':
    main()
