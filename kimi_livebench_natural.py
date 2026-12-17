"""Evaluate spoken LiveBench on Kimi reusing any matching Phi input clips."""
from argparse import Namespace
import json
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp

from v2 import evaluation, examples, experiment, recordings
from v2.benchmarks import livebench
from v2.natural_summary import report
from v2.utils import ROOT, digest, freeze, read_rows

SOURCE = ROOT / 'outputs/phi4-spoken-livebench-1024'
RUN = ROOT / 'outputs/v2/kimi-spoken-livebench-1024' / livebench.NOVEMBER
STYLES = ('neutral', 'angry', 'happy', 'sad', 'terrified')
TOTAL = 200 * len(STYLES)


SHM = Path('/dev/shm')


def completed():
    """Completed natural scores remain usable after a temporary WAV cache expires."""
    path = RUN / 'completed.json'
    if not path.is_file():
        return False
    saved = json.loads(path.read_text())
    if saved != completion():
        raise ValueError('Changed Kimi LiveBench results')
    return True


def completion():
    return {name: digest(RUN / name) for name in
            ('plan.json', 'recordings.json', 'model.json', 'natural/scores.jsonl', 'natural/summary.json')}


def audio_dir(plan, allow_shm):
    audio = RUN / 'audio'
    if audio.is_symlink() and not audio.exists():
        raise RuntimeError('Temporary LiveBench cache expired. Restore the missing recordings before resuming.')
    if not audio.exists() and allow_shm:
        count = sum(not (SOURCE / 'audio' / f'{key}.json').is_file() for key in plan['requests'])
        needed = count * 180 * 48000 + 512 * 1024**2
        if (count and shutil.disk_usage(RUN).free < needed and SHM.is_dir()
                and shutil.disk_usage(SHM).free >= needed):
            audio.symlink_to(mkdtemp(prefix='kimi-livebench-', dir=SHM), target_is_directory=True)
    audio.mkdir(exist_ok=True)
    if audio.is_symlink():
        print(f'WAVs use temporary storage at {audio.resolve()}. Answers and scores stay in {RUN}.')
    return audio


def prepare(*, synthesize=False, check_only=False, allow_shm=False):
    """Validate the same prompts, SSML and clip digests. Keep model outputs separate."""
    cache = RUN / 'release'
    if not cache.exists() and (SOURCE / 'release').is_dir():
        shutil.copytree(SOURCE / 'release', cache)
    args = Namespace(run=RUN, bank=None, ids=None, limit=None, model='kimi',
                     placement='spoken', styles=list(STYLES), budget=1024,
                     voice='en-US-JennyNeural', intensity=1.5, instruction=livebench.INSTRUCTION)
    examples.prepare(livebench, 'livebench', args)
    plan = json.loads((RUN / 'plan.json').read_text())
    if len(plan['records']) != TOTAL or len(plan['requests']) != TOTAL:
        raise ValueError('Unexpected November LiveBench inputs')
    probe = [dict(question_id=q, response='Yes.') for q in plan['bank']]
    if sum(m['strict_prompt'] for m in livebench.score(cache, plan['bank'], probe)) != 3:
        raise ValueError('LiveBench scorer preflight failed')
    expected = {}
    if (SOURCE / 'protocol.json').is_file():
        spec = json.loads((SOURCE / 'protocol.json').read_text())
        if (spec['plan'] != digest(SOURCE / 'plan.json')
                or json.loads((SOURCE / 'plan.json').read_text()) != dict(plan, model='phi4')):
            raise ValueError('Changed Phi LiveBench plan')
        expected = spec['hashes']
    missing = {}
    audio = audio_dir(plan, allow_shm and synthesize)
    for key, request in plan['requests'].items():
        receipt = audio / f'{key}.json'
        if not receipt.exists() and (SOURCE / 'audio' / receipt.name).is_file():
            wav = recordings.clip_path(SOURCE, key)
            if expected and digest(wav) != expected[key]:
                raise ValueError(f'Changed Phi recording {key}')
            for path in (wav, wav.with_suffix('.json')):
                dest = audio / path.name
                if not dest.exists():
                    dest.symlink_to(path.resolve())
        if receipt.is_file():
            recordings.clip_path(RUN, key)
        else:
            missing[key] = request
    chars = sum(len(req['text']) for req in missing.values())
    print(f'LiveBench {TOTAL-len(missing)}/{TOTAL} existing clips, {chars:,} missing source characters.', flush=True)
    if missing:
        if (RUN / 'recordings.json').exists():
            raise RuntimeError('Restore the missing frozen Kimi recordings before resuming.')
        if not synthesize:
            raise RuntimeError('Missing spoken LiveBench clips. No audio was synthesized.')
        if not all(os.getenv(key) for key in ('AZURE_SPEECH_KEY', 'AZURE_SPEECH_REGION')):
            raise RuntimeError('Export AZURE_SPEECH_KEY and AZURE_SPEECH_REGION before starting.')
        needed = len(missing) * 180 * 48000 + 512 * 1024**2
        if shutil.disk_usage(audio).free < needed:
            raise RuntimeError(f'Allow about {needed/2**30:.1f} GiB for pending audio and outputs.')
        if check_only:
            return plan
        keys = list(missing)
        for start in range(0, len(keys), 10):
            recordings.audio(RUN, dict(requests={k: missing[k] for k in keys[start:start+10]}))
            print(f'Synthesized {min(start+10, len(keys))}/{len(keys)} missing clips.', flush=True)
    hashes = {k: json.loads((audio / f'{k}.json').read_text())['audio_sha256'] for k in plan['requests']}
    freeze(RUN / 'recordings.json', dict(plan=digest(RUN / 'plan.json'), hashes=hashes))
    return plan


def generate():
    plan = json.loads((RUN / 'plan.json').read_text())
    if (plan['model'], plan['placement'], plan['budget']) != ('kimi', 'spoken', 1024):
        raise ValueError('Expected spoken Kimi 1k')
    if json.loads((RUN / 'recordings.json').read_text())['plan'] != digest(RUN / 'plan.json'):
        raise ValueError('Plan changed after preflight')
    experiment.generate(RUN, plan)


def score(plan):
    folder = RUN / 'natural'
    files = sorted((folder / 'answers').glob('*.json'))
    rows = evaluation.load_answers(files, plan['records'], digest(RUN / 'plan.json'))
    hashes = json.loads((RUN / 'recordings.json').read_text())['hashes']
    if (len(rows) != TOTAL or any(r['audio_sha256'] != hashes[r['record']['clip']] for r in rows)
            or (RUN / 'steered').exists()):
        raise ValueError('Expected all 1,000 natural Kimi responses and matching recordings')
    evaluation.evaluate(RUN, plan, livebench)
    if len(read_rows(folder / 'scores.jsonl')) != TOTAL:
        raise RuntimeError('Incomplete LiveBench scores')
    freeze(RUN / 'completed.json', completion())
    report(RUN, TOTAL)
