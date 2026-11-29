"""Portable, default-rate carrier inputs for the flipped IFEval reruns."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from cloud_tts_smoke import azure_ssml

BUNDLE = "ifeval-default-carriers.zip"
NATURAL = Path("outputs/diffa-ifeval-flipped-long-six-rate0")
KIMI = Path("outputs/kimi-ifeval-flipped-long-six-rate0")


def verified(files):
    from diffa_flipped_natural import SIX, VOICE, PHRASE
    requests = [json.loads(line) for line in files["plan.jsonl"].splitlines() if line.strip()]
    results = json.loads(files["carrier-e2v.json"])
    by_style = {r["style"]: r for r in requests}
    scores = {r["requested_style"]: r for r in results}
    if len(requests) != len(SIX) or len(results) != len(SIX) or set(by_style) != set(SIX) or set(scores) != set(SIX):
        raise ValueError("Expected all six synthesis requests and emotion2vec results")
    clips = {}
    for style in SIX:
        name = f"q00000-azure-{style}.wav"
        request, result = by_style[style], scores[style]
        checksum = sha256(files[name]).hexdigest()
        if (request["request"] != azure_ssml(PHRASE, style, VOICE, 1.5, 0)
                or request["provider"] != "azure" or request["voice"] != VOICE
                or request["question"] != PHRASE or request["audio_path"] != name
                or result["voice"] != VOICE or result["audio_path"] != name
                or result["model"] != "emotion2vec/emotion2vec_plus_large"
                or result["rate"] != 0 or result["audio_sha256"] != checksum):
            raise ValueError(f"Invalid default-rate synthesis or classification receipt for {style}")
        clips[style] = dict(name=name, audio_sha256=checksum)
    if len({c["audio_sha256"] for c in clips.values()}) != len(SIX):
        raise ValueError("Expected six distinct recordings")
    return clips


def filenames():
    from diffa_flipped_natural import SIX
    return ["plan.jsonl", *(f"q00000-azure-{s}.wav" for s in SIX), "carrier-e2v.json"]


def natural_files():
    directory = NATURAL/"carriers"/"rate+0"
    return {n: ((NATURAL if n == "carrier-e2v.json" else directory)/n).read_bytes() for n in filenames()}


def pack():
    files = natural_files()
    verified(files)
    dest = Path("outputs")/BUNDLE
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    tmp.replace(dest)
    print(f"Verified six default-rate carriers and their receipts: {dest}")


def source(folder, bank, styles):
    from diffa_flipped_natural import REFERENCE, make_plan
    directory = folder/"default-carriers"
    names = filenames()
    cached = (directory/"carrier-e2v.json").is_file()
    if cached:
        files = {n:(directory/n).read_bytes() for n in names}
        clips = verified(files)
        if (NATURAL/"carrier-e2v.json").is_file() and clips != verified(natural_files()):
            raise ValueError("Cached carrier hashes differ from the local natural evaluation")
    else:
        if (NATURAL/"carrier-e2v.json").is_file():
            files = natural_files()
        else:
            bundle = next((p/BUNDLE for p in (Path("/workspace"), Path("outputs"), Path(".")) if (p/BUNDLE).is_file()), None)
            if bundle is None:
                raise FileNotFoundError(f"Place {BUNDLE} in /workspace or outputs.")
            with ZipFile(bundle) as archive:
                files = {n:archive.read(n) for n in names}
        clips = verified(files)
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            tmp = directory/(name+".tmp")
            tmp.write_bytes(files[name])
            tmp.replace(directory/name)
    audio = {(0,s):dict(audio_file=str((directory/c["name"]).resolve()), audio_sha256=c["audio_sha256"])
             for s,c in clips.items()}
    plan = make_plan("ifeval", folder, json.loads(REFERENCE.read_text())["ifeval"], bank, audio)
    plan["records"] = [r for r in plan["records"] if r["style"] in styles]
    return plan


def kimi(mode):
    import kimi_ifeval_flip as flip
    from diffa_flipped_natural import SIX
    from evaluate_kimi_audio import MODEL, REVISION, SOURCE_REVISION, TOKENIZER_MODEL, TOKENIZER_REVISION
    config = KIMI/"run_config.json"
    if mode == "summary":
        if config.exists():
            flip.spoken.official.setup_official()
            flip.report(json.loads(config.read_text()), KIMI, SIX)
        else:
            print("Awaiting default-rate Kimi preparation.")
        return
    with flip.job_lock(KIMI):
        if mode == "generate":
            flip.spoken.generate(json.loads(config.read_text()), KIMI)
            return
        bank = flip.bank()
        plan = source(KIMI, bank, SIX)
        flip.freeze(config, dict(protocol="kimi-ifeval-flipped-long-default-v1", task="ifeval", model=MODEL,
                    revision=REVISION, source_revision=SOURCE_REVISION, tokenizer_model=TOKENIZER_MODEL,
                    tokenizer_revision=TOKENIZER_REVISION, seed=42, params=dict(flip.spoken.kimi.PARAMS, max_new_tokens=1024),
                    official_revision=flip.spoken.official.REVISION, primary_metric="strict_prompt",
                    bank=bank, records=plan["records"]))
        print(f"Prepared {len(plan['records'])} natural responses across six deliveries.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("pack","prepare","generate","summary"))
    action = p.parse_args().action
    if action == "pack":
        pack()
    else:
        kimi(action)
