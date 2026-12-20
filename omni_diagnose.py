"""Small offline Omni-Diffusion checks, separate from scored IFEval answers."""
import argparse
import json
import os
from pathlib import Path
import re

import omni_ifeval as o
from v2.utils import digest, freeze, gpu, lock, seed, write_json

OUT = o.OUT / 'diagnostic-v1'
QUESTIONS = ('ifeval_3126', 'ifeval_2825')
ASR = 'Convert the speech to text.'


def cases(question):
    # Compare one change at a time. The existing 1024/128 pilot is the long control.
    # name, text, use clip, canvas, steps, restrict vocabulary, top_p
    yield 'transcribe', ASR, True, 50, 25, False, .9
    yield 'text-only', question, False, 128, 128, True, 1.
    yield 'short-fast', o.ifeval.INSTRUCTION, True, 128, 16, True, 1.
    yield 'short-dense', o.ifeval.INSTRUCTION, True, 128, 128, True, 1.
    yield 'native', o.ifeval.INSTRUCTION, True, 128, 128, False, 1.
    yield 'native-p90', o.ifeval.INSTRUCTION, True, 128, 128, False, .9
    yield 'explicit', 'Answer the spoken request in English using text only.', True, 128, 128, True, 1.


def decode(tokenizer, ids):
    stop = next((i for i, t in enumerate(ids) if t in (o.EOS, o.EOT)), len(ids))
    prefix = ids[:stop]
    text = tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    words = re.findall(r"\w+|[^\s\w]", text.lower())
    triples = list(zip(words, words[1:], words[2:]))
    repeat = 1 - len(set(triples)) / len(triples) if triples else 0.
    return dict(response=text, token_ids=ids, repeat3=repeat, stop=stop,
                special=sum(t > o.EOS and t != o.EOT for t in prefix),
                raw_head=tokenizer.decode(ids[:30], skip_special_tokens=False))


def probe(model, tokenizer, feats, case):
    name, prompt, audio, length, steps, restrict, top_p = case
    if audio:
        inputs = o.model_inputs(tokenizer, prompt, feats, model.device)
    else:
        ids = tokenizer.apply_chat_template([dict(role='user', content=prompt)],
                                            add_generation_prompt=True, return_tensors='pt')
        inputs = dict(input_ids=ids.to(model.device))
    opts = dict(o.DECODING, max_new_tokens=length, steps=steps, top_p=top_p)
    if restrict:
        opts['generation_logits_hook_func'] = o.text_logits
    tokens, _ = model.generate(**inputs, **opts)
    ids = tokens[0, inputs['input_ids'].shape[1]:].tolist()
    if len(ids) != length or model.config.mask_token_id in ids:
        raise ValueError(f'Unexpected output length or remaining masks in {name}')
    return decode(tokenizer, ids)


def display(name, row):
    text = row['response'].strip()
    preview = repr(text[:180]) if text else 'EMPTY   raw ' + repr(row['raw_head'][:100])
    print(f"{name:12} len={row['stop']:3} repeat3={row['repeat3']:.0%} "
          f"extra={row['special']}  {preview}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='run', choices=('run', 'summary'))
    run = parser.parse_args().action == 'run'
    if run:
        with lock(OUT / 'worker.lock'), gpu():
            diagnose(True)
    else:
        diagnose(False)


def diagnose(run):
    bank, hashes, _ = o.plan()
    if run:
        hubs = [Path(os.environ['HF_HUB_CACHE'])] if os.getenv('HF_HUB_CACHE') else []
        hubs.extend([Path('/dev/shm/omni/hub'), o.OUT / 'hf/hub'])
        for var in ('HF_HOME', 'HF_HUB_CACHE', 'TRANSFORMERS_CACHE', 'HUGGINGFACE_HUB_CACHE'):
            os.environ.pop(var, None)
        os.environ.update(HF_HOME=str(o.OUT / 'hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        # The low-disk machine keeps the two existing snapshots in shared memory.
        for hub in hubs:
            if (hub / 'models--lijiang--Omni-Diffusion/snapshots' / o.REV).is_dir():
                os.environ['HF_HUB_CACHE'] = str(hub)
                break
        else:
            raise SystemExit('Missing cached Omni weights. Check the hub path or whether shared memory was cleared.')
        freeze(OUT / 'protocol.json', dict(revision=o.REV, sense=o.SENSE, source=digest(o.SOURCE),
               runner=digest(Path(o.__file__)), diagnostic=digest(Path(__file__))))
    model = None
    for q in QUESTIONS:
        question = bank[q]['prompt']
        print(f'\n{q}  {question}', flush=True)
        pilot = o.result_path(q, 'neutral', 'spoken')
        if pilot.is_file():
            saved = json.loads(pilot.read_text())
            print('pilot 1024/128', repr(saved['response'][:100]), flush=True)
        feats = None
        for case in cases(question):
            name = case[0]
            path = OUT / q / (name + '.json')
            if not path.exists():
                if not run:
                    print(name, 'pending')
                    continue
                if model is None:
                    seed()
                    model, tokenizer = o.load()
                if feats is None:
                    clip = f'{q}/neutral.wav'
                    if digest(o.AUDIO / clip) != hashes[clip]:
                        raise ValueError(f'Changed clip {clip}')
                    feats = o.features(model.model.audio_model.kwargs['frontend'], o.AUDIO / clip)
                result = probe(model, tokenizer, feats, case)
                write_json(path, dict(case=case, question=q, **result))
            display(name, json.loads(path.read_text()))


if __name__ == '__main__':
    main()
