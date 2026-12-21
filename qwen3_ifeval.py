"""Natural Qwen3-Omni IFEval on paired Jenny spoken and written requests."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time
from zipfile import BadZipFile, ZipFile

import omni_ifeval as o
from qwen_omni_text import SYSTEM_PROMPT, conversation

OUT = o.ROOT / 'outputs/qwen3-omni-ifeval-1024'
NLTK = o.OUT / 'nltk'
PLACES = ('spoken', 'written')
MODEL = 'Qwen/Qwen3-Omni-30B-A3B-Instruct'
REV = '26291f793822fb6be9555850f06dfe95f2d7e695'
CACHE = Path('/dev/shm/qwen3-omni')
STOP = (151645, 151643)
BUDGET = 1024


def selected_styles(emotion=None):
    path = OUT/'selection.json'
    if emotion is None:
        emotion = json.loads(path.read_text())['emotion'] if path.is_file() else 'all'
    if emotion == 'all':
        return o.STYLES
    if emotion not in o.STYLES[1:]:
        raise ValueError(f'Unknown Qwen3 emotion {emotion!r}')
    return ('neutral', emotion)


def stage_written(folder, hashes, styles=o.STYLES):
    """Only import the default-rate long carrier. The short flip kit is a different phrase."""
    wanted = {}
    for style in styles:
        clip = f'written/{style}.wav'
        if not (o.AUDIO / clip).exists():
            wanted[hashes[clip]] = clip
    if not wanted:
        return True
    for pattern in ('omni-written*', 'kimi-pbif-inputs*', 'kimi-ifeval-flip-inputs*'):
        for path in sorted(folder.glob(pattern)):
            if not path.is_file():
                continue
            try:
                with ZipFile(path) as archive:
                    for member in archive.infolist():
                        if member.filename.lower().endswith('.wav') and member.file_size < 2_000_000:
                            data = archive.read(member)
                            clip = wanted.pop(sha256(data).hexdigest(), None)
                            if clip:
                                o.atomic_bytes(o.AUDIO / clip, data)
                                print(f'Imported {clip} from {path.name}.')
                            if not wanted:
                                return True
            except BadZipFile:
                print(f'Incomplete ZIP at {path}.')
    return False


def configure():
    for var in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'TRANSFORMERS_CACHE', 'HUGGINGFACE_HUB_CACHE'):
        os.environ.pop(var, None)
    os.environ.update(HF_HOME=str(CACHE), HF_HUB_CACHE=str(CACHE/'hub'), HF_HUB_DISABLE_XET='1',
                      NLTK_DATA=str(NLTK), HF_HUB_DOWNLOAD_TIMEOUT='180')


def checkpoint():
    from huggingface_hub import snapshot_download
    CACHE.mkdir(exist_ok=True, parents=True)
    blobs = CACHE/'hub'/('models--'+MODEL.replace('/', '--'))/'blobs'
    cached = sum(p.stat().st_size for p in blobs.glob('*') if p.is_file() and len(p.name) == 64)
    if shutil.disk_usage(CACHE).free < max(0, 70_519_637_090 - cached) + 2**30:
        raise RuntimeError(f'Insufficient free shared memory for the checkpoint at {CACHE}.')
    print(f'Fetching {MODEL} into {CACHE} (about 66 GiB on first run).')
    return snapshot_download(MODEL, revision=REV, max_workers=3,
                             allow_patterns=['*.safetensors', '*.json', 'merges.txt'])


def load(path, precision, device='cuda:0'):
    import torch
    from transformers import (BitsAndBytesConfig, Qwen3OmniMoeConfig, Qwen3OmniMoeProcessor,
                              Qwen3OmniMoeThinkerForConditionalGeneration)
    processor = Qwen3OmniMoeProcessor.from_pretrained(path, local_files_only=True, use_fast=True)
    if (processor.tokenizer.eos_token_id, processor.tokenizer.pad_token_id) != STOP:
        raise ValueError('Unexpected Qwen3-Omni stop tokens')
    config = Qwen3OmniMoeConfig.from_pretrained(path, local_files_only=True).thinker_config
    kwargs = {}
    if precision == 'nf4':
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=['audio_tower', 'visual', 'lm_head', 'gate'])
    model, info = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
        path, config=config, local_files_only=True, device_map={'': device}, dtype=torch.bfloat16,
        attn_implementation='sdpa', use_safetensors=True, output_loading_info=True, **kwargs)
    # Speech generation modules from the full checkpoint are intentionally unused.
    info['unexpected_keys'] = [k for k in info['unexpected_keys'] if not k.startswith(('talker.', 'code2wav.'))]
    if any(info.values()) or any(p.is_meta for p in model.parameters()):
        raise RuntimeError(f'Incomplete Qwen3-Omni Thinker weights: {str(info)[:1000]}')
    return model.eval(), processor


def prepare_inputs(model, processor, prompt, path):
    import librosa
    audio, _ = librosa.load(path, sr=16000, mono=True)
    hop = processor.feature_extractor.hop_length
    frames = (len(audio) + hop - 1) // hop
    chat = processor.apply_chat_template(conversation(prompt), tokenize=False, add_generation_prompt=True)
    inputs = processor(text=chat, audio=[audio], return_tensors='pt',
                       audio_kwargs={'sampling_rate': 16000, 'truncation': False, 'return_attention_mask': True})
    slots = int((inputs.input_ids == model.config.audio_token_id).sum())
    if not slots or abs(int(inputs.feature_attention_mask.sum()) - frames) > 1:
        raise ValueError(f'Missing or truncated audio for {path}')
    return inputs.to(model.device).to(model.dtype), slots


def generate_prepared(model, processor, prepared, budget):
    inputs, slots = prepared
    prefix = inputs.input_ids.shape[1]
    ids = model.generate(**inputs, max_new_tokens=budget, do_sample=False, use_cache=True,
                         eos_token_id=list(STOP), pad_token_id=STOP[1])
    raw = ids[0, prefix:].tolist()
    n = next((i for i, token in enumerate(raw) if token in STOP), len(raw))
    response = processor.tokenizer.decode(raw[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(response=response, token_ids=raw, output_tokens=n, cutoff=n == budget,
                input_tokens=prefix, audio_slots=slots)


def generate(model, processor, prompt, path):
    return generate_prepared(model, processor, prepare_inputs(model, processor, prompt, path), BUDGET)


def run(bank, hashes, ids, places, precision, styles=o.STYLES):
    total = len(ids) * len(styles) * len(places)
    todo = [(r, path) for r, path, row in o.records(bank, hashes, ids, places, styles=styles) if row is None]
    print(f'{len(todo)}/{total} answers pending for {", ".join(places)}.')
    if not todo:
        return
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    o.ifeval.release(o.CACHE)
    evaluator = o.ifeval.official_scorer(o.CACHE)
    snapshot = checkpoint()
    print('Waiting for the shared GPU lock and an idle GPU.')
    with o.gpu():
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Requires a BF16-capable CUDA GPU.')
        o.seed()
        print(f'Loading Qwen3-Omni Thinker ({precision}).')
        model, processor = load(snapshot, precision)
        with torch.inference_mode():
            for j, (record, path) in enumerate(todo, total-len(todo)+1):
                started = time.monotonic()
                q = record['question_id']
                result = generate(model, processor, record['prompt'], o.AUDIO / record['clip'])
                scores = o.instruction_score(bank[q], result['response'], evaluator)
                o.write_json(path, dict(record=record, seconds=time.monotonic()-started, scores=scores, **result))
                print(f"{j}/{total} ({j/total:.1%}) {record['placement']} {q} {record['style']} "
                      f"{result['output_tokens']} tokens {result['response'][:90]!r}", flush=True)


def protocol(ids, precision):
    return dict(model=MODEL, revision=REV, precision=precision,
                styles=list(o.STYLES), placements=list(PLACES), ids=ids, source=o.digest(o.SOURCE),
                carrier=o.CARRIER, carriers={s: o.WAV_HASHES[s] for s in o.STYLES},
                instruction=o.ifeval.INSTRUCTION, system=SYSTEM_PROMPT, prompt_order='audio, text',
                budget=BUDGET, stop=list(STOP), do_sample=False, seed=42, scorer=o.ifeval.REVISION,
                transformers='4.57.6')


def queue(bank, hashes, ids, folder, precision, check=False, styles=o.STYLES):
    o.stage_audio(bank, hashes, ids, folder, ('spoken',), styles=styles)
    o.check_audio(bank, hashes, ids, ('spoken',), styles=styles)
    written = stage_written(folder, hashes, styles)
    if written:
        o.check_audio(bank, hashes, ids, ('written',), styles=styles)
    else:
        print(f'Missing verified written clips. Upload omni-written.zip or kimi-pbif-inputs.zip to {folder}.')
        if check:
            raise SystemExit(1)
    if check:
        return
    # The frozen protocol describes every supported condition. Selection filters
    # pending jobs only, so switching never invalidates existing scored answers.
    o.freeze(OUT/'protocol.json', protocol(ids, precision))
    o.write_json(OUT/'selection.json', dict(emotion=styles[1] if len(styles) == 2 else 'all'))
    if written:
        run(bank, hashes, ids, PLACES, precision, styles=styles)
    else:
        print('Starting spoken first. Written will follow once its clips are available.')
        run(bank, hashes, ids, ('spoken',), precision, styles=styles)
        print('Spoken complete. Waiting for written clips without holding the GPU lock.')
        while not stage_written(folder, hashes, styles):
            time.sleep(30)
        o.check_audio(bank, hashes, ids, ('written',), styles=styles)
        run(bank, hashes, ids, ('written',), precision, styles=styles)


def stop_natural():
    """Only replace the natural launcher in this checkout, never another GPU job."""
    import signal
    lock = OUT/'worker.lock'

    def matches(proc):
        if (proc/'cwd').resolve() != o.ROOT:
            return False
        cmd = (proc/'cmdline').read_bytes().split(b'\0')
        return cmd[1:5] == [b'-u', b'qwen3_ifeval.py', b'run', b'--precision'] and any(
            fd.resolve() == lock for fd in (proc/'fd').iterdir())

    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if not matches(proc):
                continue
            pid = int(proc.name)
            if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
                handle = os.pidfd_open(pid)
                try:
                    if not matches(proc):
                        continue
                    signal.pidfd_send_signal(handle, signal.SIGTERM)
                finally:
                    os.close(handle)
            else:
                # Some Python builds omit pidfd support.
                stat = proc/'stat'
                started = stat.read_text().rsplit(')', 1)[1].split()[19]
                if not matches(proc) or stat.read_text().rsplit(')', 1)[1].split()[19] != started:
                    continue
                os.kill(pid, signal.SIGTERM)
            print(f'Restarting natural worker {pid}. The unfinished answer will be retried.')
            return
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'check', 'summary', 'examples', 'switch'))
    parser.add_argument('--archives', type=Path, default=Path('/workspace'))
    parser.add_argument('--precision', choices=('bf16', 'nf4'))
    parser.add_argument('--emotion', choices=('all', *o.STYLES[1:]))
    args = parser.parse_args()
    configure()
    o.OUT = OUT
    bank, hashes, ids = o.plan()
    styles = selected_styles(args.emotion)
    print(f'Qwen3-Omni · {", ".join(styles)} · {len(ids)*len(PLACES)*len(styles)} planned answers')
    if args.action == 'switch':
        if not args.emotion:
            parser.error('Specify --emotion before switching')
        # Check the requested WAVs before interrupting the existing worker.
        queue(bank, hashes, ids, args.archives, None, True, styles)
        stop_natural()
        return
    if args.action in ('run', 'check'):
        if args.action == 'run' and not args.precision:
            parser.error('Use bash setup_qwen3_ifeval.sh start to select precision for this GPU.')
        with o.lock(OUT/'worker.lock'):
            queue(bank, hashes, ids, args.archives, args.precision, args.action == 'check', styles)
        if args.action == 'check':
            return
    for place in PLACES:
        o.summary(bank, hashes, ids, (place,), show=args.action == 'examples', styles=styles)


if __name__ == '__main__':
    main()
