"""Run the original DIFFA on the four spoken Omni pilot questions, without touching Omni results."""
import argparse
import json
import os
from pathlib import Path
import sys
from statistics import mean

import omni_ifeval as omni
from v2.benchmarks import ifeval
from v2.scoring import instruction_score
from v2.utils import ROOT, digest, freeze, gpu, lock, release_file, seed, write_json

OUT = ROOT / 'outputs/diffa1-spoken-pilot'
CODE = '0a87594e110984fbaf00ebf5bfe5840c212e4438'
FILES = {
    'configuration_DIFFA': 'e5f8ae00cc12d11558eb61faa73468137efcfd799c3003aca356d31d0261a660',
    'dataloader': 'a8a54e27a385c829927df523e55497d45a54fd85420009676bdfba91cb9c2317',
    'llm_generate': 'c7f42d2286fcf274cf486df65fd9df1cfa6a3a7d4c4071655693139083ea53e7',
    'modeling_DIFFA': '54596ed6c4d68915fd4944d8eb0229871bd7e76cbe5dd3c8fe0c6160cd8f1396',
    'modeling_whisper_encoder': '108ef08036841c63c3943233b6e5b9361bdd7ea83ba1e592bc7524b8af9ba102',
    'subsample': '9134e1591c4b9afc7ec7bcf8c55baa2e51c809d8f6d41d051fbc6201d321ee80',
}
LLM = 'GSAI-ML/LLaDA-8B-Instruct'
VOICE = 'openai/whisper-small'
ADAPTER = 'zhoujiaming777/DIFFA'
REVS = {LLM: '08b83a6feb34df1a6011b80c3c00c7563e963b07',
        VOICE: '973afd24965f72e36ca33b3055d56a652f456b4d',
        ADAPTER: 'e91d27d9bd13beb6fabec0174eefb4cd438887cd'}
SYSTEM = 'You are a helpful voice assistant.'
DECODE = dict(steps=256, max_new_tokens=256, block_length=32, temperature=0.,
              cfg_scale=0., remasking='low_confidence', mask_id=126336)


def load():
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer, WhisperFeatureExtractor, WhisperModel

    source = OUT / CODE
    for name, checksum in FILES.items():
        url = f'https://raw.githubusercontent.com/NKU-HLT/DIFFA/{CODE}/DIFFA-1/src/{name}.py'
        release_file(source / 'src' / (name + '.py'), url, checksum)
    (source / 'src/__init__.py').touch()
    sys.path.insert(0, str(source))
    from src.modeling_DIFFA import DIFFAModel, DIFFAConfig

    tokenizer = AutoTokenizer.from_pretrained(LLM, revision=REVS[LLM])
    def adapter_file(name):
        return Path(hf_hub_download(ADAPTER, name, revision=REVS[ADAPTER]))

    config = DIFFAConfig(**json.loads(adapter_file('config.json').read_text()))
    model = DIFFAModel(config, tokenizer=tokenizer, stage=2)
    weights = adapter_file('pytorch_model.bin')
    if digest(weights) != 'f4aaeb3673f25d8421075fc7d79f31629049ca300662b8e5e0ab32ff154384c9':
        raise ValueError('Unexpected DIFFA-1 checkpoint')
    missing, extra = model.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'), strict=False)
    if extra or any(not k.startswith('whisper_model.') for k in missing):
        raise ValueError('Incomplete DIFFA-1 connectors')
    extractor = WhisperFeatureExtractor.from_pretrained(VOICE, revision=REVS[VOICE])
    whisper = WhisperModel.from_pretrained(VOICE, revision=REVS[VOICE], use_safetensors=True)
    model.whisper_model.load_state_dict(whisper.encoder.state_dict())
    del whisper
    print('DIFFA-1 adapters and Whisper loaded. Loading LLaDA-8B-Instruct.', flush=True)
    model.llm_model = AutoModel.from_pretrained(LLM, revision=REVS[LLM], trust_remote_code=True,
                                               use_safetensors=True, torch_dtype=torch.bfloat16,
                                               low_cpu_mem_usage=True)
    return model.eval(), extractor


def answer(model, extractor, path):
    import torchaudio
    audio, rate = torchaudio.load(str(path))
    audio = torchaudio.functional.resample(audio.mean(0), rate, 16000)
    if len(audio) > extractor.n_samples:
        raise ValueError(f'Clip exceeds Whisper input window at {path}')
    features = extractor(audio.numpy(), sampling_rate=16000, return_tensors='pt',
                         return_attention_mask=True).to(model.device)
    return model.generate(tokenizer=model.tokenizer, input_audio_features=features.input_features,
                          input_audio_mask=features.attention_mask, system_prompt=SYSTEM,
                          input_texts=[ifeval.INSTRUCTION], **DECODE).strip()


def results(bank, hashes, ids, generate=False):
    rows = {}
    model = None
    for q, style, _, clip, prompt in omni.jobs(bank, ids, ('spoken',)):
        path = OUT / q / (style + '.json')
        if not path.exists():
            if not generate:
                continue
            if model is None:
                import torch
                seed()
                evaluator = ifeval.official_scorer(omni.CACHE)
                model, extractor = load()
                model.to('cuda')
            with torch.inference_mode():
                response = answer(model, extractor, omni.AUDIO / clip)
            scores = instruction_score(bank[q], response, evaluator)
            write_json(path, dict(question_id=q, style=style, prompt=prompt, audio_sha256=hashes[clip],
                                  response=response, scores=scores))
        row = json.loads(path.read_text())
        if (row['question_id'], row['style'], row['prompt'], row['audio_sha256']) != (q, style, prompt, hashes[clip]):
            raise ValueError(f'Unexpected record at {path}')
        rows[q, style] = row
        print(q, style, repr(row['response'][:200]), flush=True)
    matched = [q for q in ids if all((q, s) in rows for s in omni.STYLES)]
    print(f"DIFFA-1 pilot · {len(rows)}/{len(ids)*len(omni.STYLES)} answers · {len(matched)} matched "
          f"· {sum(not r['response'].strip() for r in rows.values())} empty")
    if matched:
        print('Metric | ' + ' | '.join(omni.STYLES))
        for mode in ('strict', 'loose'):
            for kind in ('prompt', 'instructions'):
                values = []
                for s in omni.STYLES:
                    checks = [rows[q,s]['scores'][mode][kind] for q in matched]
                    values.append(mean(checks if kind == 'prompt' else map(mean, checks)))
                print(f'{mode} {kind} | ' + ' | '.join(f'{x:.1%}' for x in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'summary', 'check'))
    args = parser.parse_args()
    bank, hashes, ids = omni.plan()
    ids = ids[:4]
    if args.action == 'summary':
        return results(bank, hashes, ids)
    omni.check_audio(bank, hashes, ids, ('spoken',))
    if args.action == 'check':
        return
    # Keep the large model files off the small system disk.
    cache = Path('/dev/shm/diffa1')
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(HF_HOME=str(cache), HF_HUB_CACHE=str(cache / 'hub'), HF_HUB_DISABLE_XET='1',
                      NLTK_DATA=str(omni.OUT / 'nltk'))
    for key in ('TRANSFORMERS_CACHE', 'HUGGINGFACE_HUB_CACHE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ.pop(key, None)
    with lock(OUT / 'worker.lock'), gpu():
        import torch
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('Use a BF16 CUDA GPU')
        freeze(OUT / 'protocol.json', dict(code=CODE, models=REVS, decoding=DECODE, system=SYSTEM,
               instruction=ifeval.INSTRUCTION, scorer=ifeval.REVISION, questions=ids,
               styles=list(omni.STYLES), source=digest(omni.SOURCE), seed=42))
        results(bank, hashes, ids, generate=True)


if __name__ == '__main__':
    main()
