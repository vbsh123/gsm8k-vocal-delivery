"""Natural Jenny IFEval screen on Ultravox v0.5, using the Voxtral development cohort."""
import argparse
import json
from pathlib import Path
import random
import time

import omni_ifeval as o
from qwen3_ifeval import stage_written
from v2.examples import split_ids

OUT = o.ROOT / 'outputs/ultravox-ifeval-128'
MODEL = 'fixie-ai/ultravox-v0_5-llama-3_1-8b'
REV = '0af98d142de21a4d91e12afa50152c8cde1eff5e'
BUNDLE = 'FriendliAI/ultravox-v0_5-llama-3_1-8b'
BUNDLE_REV = 'd06d21ac55ef49cecb1555346c3236566d50f011'
BACKBONE = 'Llama-3.1-8B-Instruct'
PLACES = ('spoken', 'written')
STOP = (128001, 128008, 128009)
BUDGET = 1024


def plan():
    bank, hashes, _ = o.plan()
    pool, test = split_ids(o.ROOT/'configs/ifeval-spoken508-split.json', bank, 'ifeval')
    if len(pool) != 254 or len(test) != 254:
        raise ValueError('Unexpected IFEval split')
    # Preserve both the initial Voxtral screen and its 64-prompt extension.
    first = random.Random(42).sample(pool, 64)
    return bank, hashes, first + random.Random(42).sample([q for q in pool if q not in first], 64)


def stage(bank, hashes, ids, folder):
    o.stage_audio(bank, hashes, ids, folder, ('spoken',))
    if not stage_written(folder, hashes):
        raise FileNotFoundError(f'Need the four written carriers from omni-written or kimi-pbif-inputs.zip in {folder}')
    o.check_audio(bank, hashes, ids, PLACES)


def checkpoint():
    from huggingface_hub import snapshot_download
    print('Fetching Ultravox and its Llama backbone into the shared memory cache.')
    uv = snapshot_download(MODEL, revision=REV, max_workers=3,
                           allow_patterns=['*.json', '*.py', 'model.safetensors'])
    # Only use configuration and safetensors from the bundle. All code comes from Fixie.
    base = snapshot_download(BUNDLE, revision=BUNDLE_REV, max_workers=3,
                             allow_patterns=[f'{BACKBONE}/config.json', f'{BACKBONE}/model-*.safetensors',
                                             f'{BACKBONE}/model.safetensors.index.json'])
    return Path(uv), Path(base)/BACKBONE


def build(uv, cfg):
    from accelerate import init_empty_weights
    from transformers import AutoTokenizer, GenerationConfig, WhisperFeatureExtractor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module as get

    config = get('ultravox_config.UltravoxConfig', str(uv))(**cfg)
    model_cls = get('ultravox_model.UltravoxModel', str(uv))
    processor_cls = get('ultravox_processing.UltravoxProcessor', str(uv))
    with init_empty_weights():
        model = model_cls(config)
    model.generation_config = GenerationConfig.from_pretrained(uv, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(uv, local_files_only=True)
    if tokenizer.eos_token_id != STOP[-1] or model.generation_config.eos_token_id != list(STOP):
        raise ValueError('Unexpected Ultravox stop tokens')
    # The bundled preprocessor JSON specifies 80 bins. Whisper v3 turbo uses 128.
    extractor = WhisperFeatureExtractor(feature_size=config.audio_config.num_mel_bins)
    processor = processor_cls(audio_processor=extractor, tokenizer=tokenizer, stack_factor=config.stack_factor,
                              audio_context_size=model.audio_tower_context_length)
    return model, processor


def configuration(uv, base):
    cfg = json.loads((uv/'config.json').read_text())
    if cfg['text_model_id'] != f'meta-llama/{BACKBONE}':
        raise ValueError('Unexpected Ultravox backbone')
    return dict(cfg, text_model_id=None, text_config=json.loads((base/'config.json').read_text()))


def load(uv, base):
    import torch
    from safetensors.torch import load_file
    model, processor = build(uv, configuration(uv, base))
    weights = load_file(str(uv/'model.safetensors'))
    for shard in sorted(base.glob('model-*.safetensors')):
        weights.update({'language_model.' + k: v for k, v in load_file(str(shard)).items()})
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().to(device='cuda:0', dtype=torch.bfloat16), processor


def prepare(processor, prompt, path):
    import soundfile as sf
    import soxr
    audio, rate = sf.read(path, dtype='float32')
    if audio.ndim != 1 or not len(audio):
        raise ValueError(f'Expected a nonempty mono clip at {path}')
    if rate != 16000:
        audio = soxr.resample(audio, rate, 16000)
    chat = processor.tokenizer.apply_chat_template(
        [dict(role='user', content='<|audio|>\n' + prompt)], tokenize=False, add_generation_prompt=True)
    batch = processor(text=chat, audio=audio, sampling_rate=16000, return_tensors='pt')
    hop = processor.audio_processor.hop_length
    if batch.audio_values.shape[1] != 128 or int(batch.audio_lens.sum()) != (len(audio)+hop-1)//hop:
        raise ValueError(f'Incorrect or truncated audio features for {path}')
    return batch


def generate(model, processor, prompt, path, budget=BUDGET):
    batch = prepare(processor, prompt, path).to(model.device)
    return generate_batch(model, processor, batch, budget)


def generate_batch(model, processor, batch, budget=BUDGET):
    prefix = batch.input_ids.shape[1]
    ids = model.generate(**batch, max_new_tokens=budget, do_sample=False, use_cache=True)
    raw = ids[0, prefix:].tolist()
    n = next((i for i, token in enumerate(raw) if token in STOP), len(raw))
    response = processor.tokenizer.decode(raw[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(response=response, token_ids=raw, output_tokens=n, cutoff=n == budget,
                input_tokens=prefix, audio_slots=int(batch.audio_token_len.sum()))


def protocol(ids):
    return dict(model=MODEL, revision=REV, bundle=BUNDLE, bundle_revision=BUNDLE_REV,
                ids=ids, places=list(PLACES), styles=list(o.STYLES), max_new_tokens=BUDGET, do_sample=False,
                seed=42, audio_first=True, dtype='bfloat16', carrier=o.CARRIER)


def run(bank, hashes, ids):
    import torch
    o.freeze(OUT/'protocol.json', protocol(ids))
    total = len(ids)*len(PLACES)*len(o.STYLES)
    todo = [(r, path) for r, path, row in o.records(bank, hashes, ids, PLACES) if row is None]
    print(f'{len(todo)}/{total} answers pending.')
    if not todo:
        return
    torch.set_num_threads(min(4, torch.get_num_threads()))
    o.ifeval.release(o.CACHE)
    evaluator = o.ifeval.official_scorer(o.CACHE)
    paths = checkpoint()
    print('Waiting for the shared GPU lock and an idle GPU.')
    with o.gpu():
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Requires a BF16-capable GPU.')
        o.seed()
        model, processor = load(*paths)
        with torch.inference_mode():
            for j, (r, path) in enumerate(todo, total-len(todo)+1):
                started = time.monotonic()
                q = r['question_id']
                result = generate(model, processor, r['prompt'], o.AUDIO/r['clip'])
                scores = o.instruction_score(bank[q], result['response'], evaluator)
                o.write_json(path, dict(record=r, scores=scores, seconds=time.monotonic()-started, **result))
                print(f"{j}/{total} ({j/total:.1%}) {r['placement']} {q} {r['style']} "
                      f"{result['output_tokens']} tokens {result['response'][:80]!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'run', 'summary', 'examples'])
    parser.add_argument('--archives', type=Path, default=Path('/workspace'))
    args = parser.parse_args()
    o.OUT = OUT
    bank, hashes, ids = plan()
    print('Ultravox v0.5 Llama 3.1 8B · IFEval development · 128 prompts × 4 styles × 2 configurations')
    if args.action in ('check', 'run'):
        with o.lock(OUT/'worker.lock'):
            stage(bank, hashes, ids, args.archives)
            if args.action == 'check':
                return
            run(bank, hashes, ids)
    show = args.action == 'examples'
    for place in PLACES:
        o.summary(bank, hashes, ids[:3] if show else ids, (place,), show=show)


if __name__ == '__main__':
    main()
