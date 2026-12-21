"""Paired spoken and written Omni-Diffusion IFEval. Run from the extracted kit."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import random
from statistics import mean
import time
import tarfile
from zipfile import ZipFile, is_zipfile

from run_queues.flipped_budget import WAV_HASHES
from v2.benchmarks import ifeval
from v2.scoring import instruction_score, paired, paired_mean
from v2.utils import ROOT, atomic_bytes, digest, freeze, gpu, lock, seed, write_json

MODEL = 'lijiang/Omni-Diffusion'
REV = '2233ee1ae2aa2b63e00466197afdeea0ca9e0901'
SENSE = '18bc5802209302f04a0387f9a64e3daddc04ae74'
STYLES = ('neutral', 'angry', 'happy', 'sad')
PLACES = ('written', 'spoken')
SOURCE = ROOT / 'data/kimi-spoken-if-source.json.gz'
OUT = ROOT / 'outputs/omni-ifeval'
AUDIO = OUT / 'audio'
CACHE = OUT / 'release'
BUDGET, STEPS = 1024, 128
CARRIER = 'Complete the task provided in the text.'
DECODING = dict(alg='entropy', steps=STEPS, max_new_tokens=BUDGET, top_p=1., top_k=None,
                temperature=0., alg_temp=0., cfg=0., add_boa_token=False)
# Qwen BPE, end-of-text and end-of-turn only. Audio and image codes follow the text vocabulary.
EOS, EOT = 151643, 151645


def plan():
    with gzip.open(SOURCE, 'rt') as f:
        ref = json.load(f)['ifeval']
    bank = ref['bank']
    ids = random.Random(42).sample(sorted(bank), 508)
    spoken = {f'{q}/{s}.wav': h for q, order, s, h, _ in ref['clips'] if not order and s in STYLES}
    hashes = {**spoken, **{f'written/{s}.wav': WAV_HASHES[s] for s in STYLES}}
    if len(bank) != 508 or len(spoken) != len(bank)*len(STYLES) or len(set(hashes.values())) != (len(bank)+1)*len(STYLES):
        raise ValueError('Unexpected recording manifest or IFEval bank')
    return bank, hashes, ids


def jobs(bank, ids, places=PLACES, *, styles=STYLES):
    for q in ids:
        for style in styles:
            for place in places:
                spoken = place == 'spoken'
                clip = f'{q if spoken else "written"}/{style}.wav'
                prompt = ifeval.INSTRUCTION if spoken else bank[q]['prompt']
                yield q, style, place, clip, prompt


def archives(folder):
    for pattern in ('kimi-pbif-inputs*.zip', 'kimi-diffa-flipped-steering-jobs*.tar.gz',
                    'jenny-six-datasets-audio*.zip', 'jenny', 'jenny.zip'):
        for path in sorted(folder.glob(pattern)):
            if path.is_dir():
                yield path
                yield from sorted(path.rglob('*.zip'))
            elif path.name.endswith('.tar.gz'):
                with tarfile.open(path, 'r:gz') as tar:
                    for entry in tar:
                        if entry.isfile() and entry.name.endswith('/kimi-pbif-inputs.zip') and entry.size < 5_000_000:
                            yield BytesIO(tar.extractfile(entry).read())
            elif is_zipfile(path):
                yield path
            else:
                print(f'Skipping {path}. Expected a directory or a complete ZIP file.', flush=True)


def recordings(source):
    # A restored Jenny folder may have only flat qNNNNN-azure-STYLE.wav names.
    # Skip unrelated datasets in the original multi-benchmark bundles.
    def candidate(name, size):
        name = name.lower()
        if not name.endswith('.wav') or size > 2_000_000:
            return False
        return ('ifeval' in name or not name.startswith('outputs/')
                or Path(name).name in {s + '.wav' for s in STYLES})

    if isinstance(source, Path) and source.is_dir():
        for path in source.rglob('*'):
            if path.is_file() and candidate(path.relative_to(source).as_posix(), path.stat().st_size):
                yield path.read_bytes()
        return
    with ZipFile(source) as z:
        for entry in z.infolist():
            if candidate(entry.filename, entry.file_size):
                yield z.read(entry)


def stage_audio(bank, hashes, ids, folder, places=PLACES, *, styles=STYLES):
    """Match by digest. ZIP member names are never used as destination paths."""
    wanted = {hashes[clip]: clip for _, _, _, clip, _ in jobs(bank, ids, places, styles=styles)
              if not (AUDIO / clip).exists()}
    if not wanted:
        return
    for source in archives(folder):
        before = len(wanted)
        for data in recordings(source):
            clip = wanted.pop(sha256(data).hexdigest(), None)
            if clip:
                atomic_bytes(AUDIO / clip, data)
            if not wanted:
                break
        print(f"Imported {before-len(wanted)} recordings from {getattr(source, 'name', 'nested kimi-pbif-inputs.zip')}.", flush=True)
        if not wanted:
            return
    missing = set(wanted.values())
    needed = set()
    for clip in missing:
        if clip.startswith('written/'):
            needed.add('kimi-pbif-inputs.zip')
        else:
            needed.add('jenny-six-datasets-audio-*.zip')
    for style in styles:
        count = sum(f'{q}/{style}.wav' in missing for q in ids)
        carrier = 'missing' if f'written/{style}.wav' in missing else 'present'
        coverage = {'spoken': f'spoken {len(ids)-count}/{len(ids)}', 'written': f'written clip {carrier}'}
        print(style, ', '.join(coverage[p] for p in places), flush=True)
    raise SystemExit(f'Missing {len(missing)} verified clips. Check {folder} for {sorted(needed)}.')


def check_audio(bank, hashes, ids, places=PLACES, *, styles=STYLES):
    files = {clip for _, _, _, clip, _ in jobs(bank, ids, places, styles=styles)}
    for clip in sorted(files):
        path = AUDIO / clip
        if not path.is_file() or digest(path) != hashes[clip]:
            raise ValueError(f'Missing or changed recording at {path}')
    print(f"Verified {len(files)} WAVs for {len(ids)} prompts ({', '.join(places)}) across {', '.join(styles)}.")


def model_files():
    """Use the checkpoint's own audio weights and the pinned SenseVoice frontend."""
    from huggingface_hub import snapshot_download
    sense = snapshot_download('FunAudioLLM/SenseVoiceSmall', revision=SENSE,
                              allow_patterns=['*.mvn', '*.model', 'config.yaml', 'configuration.json'])
    os.environ['OMNI_SENSE_DIR'] = sense
    src = Path(snapshot_download(MODEL, revision=REV, max_workers=3))
    dest = OUT / 'models' / ('omni_' + REV)
    dest.mkdir(exist_ok=True, parents=True)
    # Keep cached hub files immutable. DeepSpeed is only used in the training branch.
    changes = {
        'modeling_dream.py': [('\nimport deepspeed\n', '\n'),
                              ('deepspeed.checkpointing.checkpoint(', 'torch.utils.checkpoint.checkpoint(')],
        'modeling_sensevoice.py': [('from huggingface_hub import snapshot_download', 'import os'),
                                   ('snapshot_download(repo_id="FunAudioLLM/SenseVoiceSmall")',
                                    'os.environ["OMNI_SENSE_DIR"]')],
    }
    for p in src.iterdir():
        dst = dest / p.name
        if p.name in changes:
            code = p.read_text()
            for a, b in changes[p.name]:
                if code.count(a) != 1:
                    raise ValueError(f'Unexpected code in {p.name}')
                code = code.replace(a, b)
            dst.write_text(code)
        elif p.is_file() and not dst.exists():
            dst.symlink_to(p.resolve())
    return dest


def load():
    import torch
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use a CUDA GPU with BF16 support')
    model_path = model_files()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model, info = AutoModel.from_pretrained(
        model_path, trust_remote_code=True, use_safetensors=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', output_loading_info=True, low_cpu_mem_usage=True)
    if info['missing_keys'] or info['mismatched_keys'] or len(model.model.layers) != 28:
        raise RuntimeError(f'Incomplete Dream weights: {info}')
    model.eval().to('cuda')
    model.model.audio_model.kwargs['device'] = 'cuda'
    if tokenizer.eos_token_id != EOS or tokenizer.encode('<|im_end|>') != [EOT]:
        raise ValueError('Unexpected text vocabulary')
    return model, tokenizer


def features(frontend, path):
    import torchaudio
    from funasr.utils.load_utils import extract_fbank
    audio, rate = torchaudio.load(str(path))
    audio = audio.mean(0)
    if rate != 16000:
        audio = torchaudio.transforms.Resample(rate, 16000)(audio)
    # FunASR adds random dither. Give the same clip identical features after a restart.
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        feats, lengths = extract_fbank(audio, data_type='sound', frontend=frontend)
    if int(lengths[0]) != len(feats[0]) or feats.shape[-1] != 560:
        raise ValueError('Unexpected SenseVoice features')
    return feats[0]


def model_inputs(tokenizer, prompt, feats, device):
    import torch
    # Same user template and four SenseVoice query slots as upstream tools/inference.py.
    chat = [{'role': 'user', 'content': prompt + '\n<|audio|>'}]
    ids = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
    tag, start, context, end = [tokenizer.convert_tokens_to_ids(t) for t in
                               ('<|audio|>', '<|begin_of_audio|>', '<|context_of_audio|>', '<|end_of_audio|>')]
    if ids.count(tag) != 1 or len({tag, start, context, end}) != 4:
        raise ValueError('Expected a single audio slot')
    i = ids.index(tag)
    size = len(feats) + 4
    ids[i:i+1] = [start] + [context] * size + [end]
    positions = torch.arange(i+1, i+1+size).unsqueeze(0)
    indices = torch.stack([torch.zeros_like(positions), positions])
    return dict(input_ids=torch.tensor([ids], device=device), audios=[feats], audio_indices=[indices])


def text_logits(step, tokens, logits):
    logits[..., EOS+1:EOT] = -float('inf')
    logits[..., EOT+1:] = -float('inf')
    return logits


def generate(model, tokenizer, prompt, feats):
    inputs = model_inputs(tokenizer, prompt, feats, model.device)
    prefix = inputs['input_ids'].shape[1]
    tokens, _ = model.generate(**inputs, **DECODING, generation_logits_hook_func=text_logits)
    answer = tokens[0, prefix:].tolist()
    if len(answer) != BUDGET or any(i > EOS and i != EOT for i in answer):
        raise ValueError('Unexpected diffusion output or non-text tokens')
    n = next((j for j, t in enumerate(answer) if t in (EOS, EOT)), len(answer))
    response = tokenizer.decode(answer[:n], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return dict(response=response, output_tokens=n, cutoff=n == BUDGET, audio_slots=len(feats)+4,
                input_tokens=prefix, token_ids=answer)


def result_path(q, style, place):
    return OUT / place / q / (style + '.json')


def records(bank, hashes, ids, places=PLACES, *, styles=STYLES):
    for q, style, place, clip, prompt in jobs(bank, ids, places, styles=styles):
        receipt = dict(question_id=q, style=style, placement=place, clip=clip,
                       audio_sha256=hashes[clip], prompt=prompt)
        path = result_path(q, style, place)
        row = json.loads(path.read_text()) if path.is_file() else None
        if row is not None and (row['record'] != receipt or 'scores' not in row):
            raise ValueError(f'Unexpected result at {path}')
        yield receipt, path, row


def run(bank, hashes, ids, places=PLACES):
    import torch
    check_audio(bank, hashes, ids, places)
    ifeval.release(CACHE)
    evaluator = ifeval.official_scorer(CACHE)
    todo = [(r, path) for r, path, row in records(bank, hashes, ids, places) if row is None]
    print(f'{len(todo)} answers pending.')
    if not todo:
        return
    with gpu(), torch.inference_mode():
        seed()
        model, tokenizer = load()
        frontend = model.model.audio_model.kwargs['frontend']
        carriers = {}
        for j, (record, path) in enumerate(todo, 1):
            started = time.monotonic()
            q, clip = record['question_id'], record['clip']
            feat = carriers.get(clip)
            if feat is None:
                feat = features(frontend, AUDIO / clip)
                if record['placement'] == 'written':
                    carriers[clip] = feat
            result = generate(model, tokenizer, record['prompt'], feat)
            scores = instruction_score(bank[q], result['response'], evaluator)
            elapsed = time.monotonic() - started
            write_json(path, dict(record=record, scores=scores, seconds=elapsed, **result))
            print(f"{j}/{len(todo)} {q} {record['placement']} {record['style']} "
                  f"{result['output_tokens']} tokens {elapsed:.1f}s", flush=True)


def summary(bank, hashes, ids, places=PLACES, show=False, *, styles=STYLES):
    rows = {}
    for r, path, row in records(bank, hashes, ids, places, styles=styles):
        if row is None:
            continue
        q, style, place = r['question_id'], r['style'], r['placement']
        rows[q, style, place] = row
        if show:
            if style == 'neutral' and place == places[0]:
                print(f"\n{q}  {bank[q]['prompt'][:400]}")
            print(f"{place} {style} ({row['output_tokens']} tokens) {row['response'][:250]!r}")
    matched = [q for q in ids if all((q,s,p) in rows for s in styles for p in places)]
    total = len(ids) * len(styles) * len(places)
    print(f"{len(rows)}/{total} answers, {len(matched)}/{len(ids)} matched ({', '.join(places)}).")
    if not matched:
        return
    print('Percent, changes vs neutral in pp, unadjusted McNemar (prompt) or paired t (instructions).')
    for place in places:
        print(f"\n{place.upper()} | " + " | ".join(styles))
        for mode in ('strict', 'loose'):
            for kind in ('prompt', 'instructions'):
                values = {}
                for s in styles:
                    a = [rows[q,s,place]['scores'][mode][kind] for q in matched]
                    values[s] = a if kind == 'prompt' else list(map(mean, a))
                base = values['neutral']
                cells = [f'{mean(base):.1%}']
                for s in styles[1:]:
                    pairs = list(zip(base, values[s], strict=True))
                    stats = paired(pairs) if kind == 'prompt' else paired_mean([b-a for a,b in pairs])
                    p = stats.get('p', stats.get('mcnemar_exact_p'))
                    label = f'{p:.4g}' if p is not None else 'n/a'
                    cells.append(f"{mean(values[s]):.1%} ({stats['gain_pp']:+.2f}, p={label})")
                print(f'{mode} {kind} | ' + ' | '.join(cells))
        sample = [rows[q,s,place] for q in matched for s in styles]
        if all('seconds' in x for x in sample):
            average = mean(x['seconds'] for x in sample)
            left = len(ids)*len(styles) - sum(key[2] == place for key in rows)
            print(f'{average:.1f} s/answer · estimated {average*left/3600:.1f} GPU hours left for {place}')
        print('Empty', sum(not x['response'].strip() for x in sample),
              'at limit', sum(x['cutoff'] for x in sample),
              'mean tokens', round(mean(x['output_tokens'] for x in sample), 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage', 'check', 'run', 'summary', 'examples'))
    parser.add_argument('--archives', type=Path, default=Path('/workspace'))
    parser.add_argument('--limit', type=int, default=508)
    parser.add_argument('--placement', choices=(*PLACES, 'both'), default=os.environ.get('OMNI_PLACEMENT', 'spoken'))
    args = parser.parse_args()
    if args.placement not in (*PLACES, 'both'):
        parser.error('Use OMNI_PLACEMENT=spoken, written or both')
    places = PLACES if args.placement == 'both' else (args.placement,)
    if not 1 <= args.limit <= 508:
        parser.error('Use 1 to 508 prompts')
    bank, hashes, ids = plan()
    ids = ids[:args.limit]
    if args.action in ('stage', 'check'):
        if args.action == 'stage':
            stage_audio(bank, hashes, ids, args.archives, places)
        check_audio(bank, hashes, ids, places)
        return
    # Freeze the shared protocol over all supported placements. A later run can
    # add the written condition without changing any existing spoken result.
    protocol = dict(model=MODEL, revision=REV, sense=SENSE, decoding=DECODING,
                    carriers={s: WAV_HASHES[s] for s in STYLES}, source=digest(SOURCE),
                    scorer=ifeval.REVISION, spoken=ifeval.INSTRUCTION, written=CARRIER,
                    styles=list(STYLES), placements=list(PLACES), text_only=True,
                    dither_seed=42, prompt_order='text, newline, audio', dtype='bf16', seed=42)
    if args.action == 'run':
        with lock(OUT / 'worker.lock'):
            freeze(OUT / 'protocol.json', protocol)
            run(bank, hashes, ids, places)
    elif (OUT / 'protocol.json').is_file() and json.loads((OUT / 'protocol.json').read_text()) != protocol:
        raise ValueError('Changed protocol')
    summary(bank, hashes, ids, places, show=args.action == 'examples')


if __name__ == '__main__':
    main()
