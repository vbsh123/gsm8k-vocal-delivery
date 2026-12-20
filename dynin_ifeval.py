"""Full Dynin-Omni IFEval on the Jenny WAVs already staged for Omni-Diffusion."""
import argparse
import importlib
import os
from pathlib import Path
import sys

import omni_ifeval as o

OUT = o.ROOT / 'outputs/dynin-ifeval-1024'
NLTK = o.OUT / 'nltk'
BUDGET = 1024
MASK = 126336
STOP = (126081, 126348)
MODEL = 'snu-aidas/Dynin-Omni'
REV = 'ebdefada8dfbcfe8d8b21fac6f8fb671d7505d87'
SOURCES = {
    'configuration_llada.py': 'c947a64d8b735affa69d5adeb416c83ce607c8925270884e4471ae11068e2bfe',
    'modeling_dynin_omni.py': '35558958660461f4bf366b8cae12416ce154fa3c067e007751231c3c80779a2e',
    'modeling_llada.py': 'f0d0b42d63559ffc250917e5606e144ad5ed822f4c5f81f614fb2a01e4e28047',
    'sampling.py': 'c261d90ea703276c1887f6149bf62592d4945b3ae47e6169ec485c89004bc5e4',
}


def load(device='cuda'):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    print('Loading Dynin-Omni. The first run downloads ~16 GB to /dev/shm/dynin.')
    path = Path(snapshot_download(
        repo_id=MODEL, revision=REV, max_workers=3,
        allow_patterns=['*.safetensors', '*.json', *SOURCES],
    ))
    for src, expected in SOURCES.items():
        if o.digest(path / src) != expected:
            raise ValueError('Model source hash mismatch for ' + src)
    sys.path.insert(0, str(path.parent))
    cls = importlib.import_module(path.name+'.modeling_dynin_omni').DyninOmniModelLM
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    if (len(tokenizer), tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|eot_id|>')) != (126372, *STOP):
        raise ValueError('Unexpected Dynin tokenizer')
    model, info = cls.from_pretrained(
        str(path), local_files_only=True, torch_dtype=torch.bfloat16,
        use_safetensors=True, low_cpu_mem_usage=True, output_loading_info=True,
    )
    if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise RuntimeError(str(info)[:1200])
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError('Some weights were not loaded')
    return model.eval().to(device), tokenizer


def generate(model, tokenizer, prompt, units):
    import torch
    # Same speech block and vocabulary offset as Dynin validation/speech.py.
    text = ('<|start_header_id|>user<|end_header_id|>\n'+prompt+
            '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n')
    speech_offset = len(tokenizer) + 8192
    prefix = [126096, 126097, *(speech_offset+x for x in units), 126098]
    ids = prefix + tokenizer(text).input_ids
    if len(ids)+BUDGET > model.config.max_sequence_length:
        raise ValueError('Context limit exceeded')
    raw = decode(model, torch.tensor([ids], device=model.device), BUDGET)
    n = next((i for i, token in enumerate(raw) if token in STOP), len(raw))
    response = tokenizer.decode(raw[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(response=response, output_tokens=n, cutoff=n == BUDGET, token_ids=raw,
                nontext=sum(x >= len(tokenizer) or x == MASK for x in raw[:n]))


def decode(model, prompt, budget):
    """Greedy Dynin S2T, two positions per block, one commit per forward.

    Preserve the entire masked context for attention. Only project the active
    block to the vocabulary and stop once a complete block contains EOS/EOT.
    """
    import torch
    start = prompt.shape[1]
    tokens = torch.nn.functional.pad(prompt, (0, budget), value=MASK)
    head = model.get_output_embeddings()
    for offset in range(start, start+budget, 2):
        block = tokens[:, offset:offset+2]
        def active_block(module, args):
            return (args[0][:, offset:offset+2],)
        handle = head.register_forward_pre_hook(active_block)
        try:
            for _ in range(2):
                logits = model(tokens).logits
                predicted = logits.argmax(-1)
                prob = logits.double().softmax(-1).gather(-1, predicted.unsqueeze(-1)).squeeze(-1)
                index = prob.masked_fill(block != MASK, -torch.inf).argmax(-1, keepdim=True)
                block.scatter_(1, index, predicted.gather(1, index))
        finally:
            handle.remove()
        pair = block[0].tolist()
        if MASK in pair:
            raise RuntimeError('Dynin predicted a mask in a completed block')
        if any(token in STOP for token in pair):
            break
    return tokens[0, start:offset+2].tolist()


def configure():
    for var in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'TRANSFORMERS_CACHE', 'HUGGINGFACE_HUB_CACHE'):
        os.environ.pop(var, None)
    os.environ.update(HF_HOME='/dev/shm/dynin', HF_HUB_CACHE='/dev/shm/dynin/hub',
                      HF_HUB_DISABLE_XET='1', NLTK_DATA=str(NLTK), HF_HUB_DOWNLOAD_TIMEOUT='120')


def run(bank, hashes, ids, places):
    import torch
    import dynin_emova as encoder

    protocol = dict(model=MODEL, revision=REV, encoder=encoder.MODEL, encoder_revision=encoder.REV,
                    encoder_code=o.digest(encoder.__file__), source=o.digest(o.SOURCE),
                    styles=list(o.STYLES), questions=ids, carrier=o.CARRIER, spoken=o.ifeval.INSTRUCTION,
                    budget=BUDGET, block_length=2, temperature=0, remasking='low_confidence',
                    stop=list(STOP), seed=42, scorer=o.ifeval.REVISION)
    o.freeze(OUT/'protocol.json', protocol)
    todo = [(r, path) for r, path, row in o.records(bank, hashes, ids, places) if row is None]
    total = len(ids)*len(places)*len(o.STYLES)
    print(f'{len(todo)}/{total} answers pending.')
    if not todo:
        return
    torch.set_num_threads(min(4, torch.get_num_threads()))
    o.ifeval.release(o.CACHE)
    evaluator = o.ifeval.official_scorer(o.CACHE)
    print('Waiting for the GPU.')
    with o.gpu(), torch.inference_mode():
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Requires BF16 CUDA')
        o.seed()
        weights = encoder.weights()
        model, tokenizer = load()
        carriers = {}
        for j, (record, path) in enumerate(todo, total-len(todo)+1):
            clip, q = record['clip'], record['question_id']
            units = carriers.get(clip)
            if units is None:
                units = encoder.encode(weights, o.AUDIO/clip)
                if not units or not all(0 <= u < 4096 for u in units):
                    raise ValueError(f'Invalid speech units for {clip}')
                if record['placement'] == 'written':
                    carriers[clip] = units
            result = generate(model, tokenizer, record['prompt'], units)
            scores = o.instruction_score(bank[q], result['response'], evaluator)
            o.write_json(path, dict(record=record, scores=scores, units=units, **result))
            print(f"{j}/{total} ({j/total:.1%}) {record['placement']} {q} {record['style']} "
                  f"{result['output_tokens']} tokens, extra={result['nontext']} {result['response'][:100]!r}",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'check', 'summary', 'examples'))
    parser.add_argument('--placement', choices=('spoken', 'written', 'both'), default='spoken')
    parser.add_argument('--archives', type=Path, default=Path('/workspace'))
    args = parser.parse_args()
    configure()
    bank, hashes, ids = o.plan()
    places = ('spoken', 'written') if args.placement == 'both' else (args.placement,)
    # Only change the result tree. Keep the original Jenny WAV and evaluator paths.
    o.OUT = OUT
    if args.action in ('run', 'check'):
        with o.lock(OUT/'worker.lock'):
            o.stage_audio(bank, hashes, ids, args.archives, places)
            o.check_audio(bank, hashes, ids, places)
            if args.action == 'check':
                return
            run(bank, hashes, ids, places)
    o.summary(bank, hashes, ids, places, show=args.action == 'examples')


if __name__ == '__main__':
    main()
