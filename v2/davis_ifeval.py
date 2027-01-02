"""DIFFA-2 written IFEval pilot on the five reviewed Davis WAVs."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tarfile

from . import evaluation, experiment, kimi_l26 as l26
from .benchmarks import ifeval
from .examples import CARRIER
from .utils import ROOT, atomic_bytes, digest, freeze, lock

MODULE = "v2.davis_ifeval"
OUT = ROOT / "outputs/diffa-davis-ifeval-100"
PREVIEW = ROOT / "outputs/aria-davis-preview"
ARCHIVE = ROOT.parent / "diffa-davis-ifeval-100.tar.gz"
MIX = ROOT.parent / "diffa-mix"
HUB = Path(f"/dev/shm/diffa-mix-{os.getuid()}/hub")
WAV = {
    "neutral": "2198c8759be542b35cf24d09ce13f476fee6623eb60c9a5e810b028ee29b5411",
    "angry": "9ff303177d50ba3d16bf551b689bcaadfdb24b18d2d6f425a330ea9ca9da9ade",
    "happy": "577c629f8028cb68c8cab42908958c8877facb4bf013b4638c794e2b0ca29ae2",
    "sad": "f6c82d006026f7dc707b7334856d50107219fab569e1203dd5ef00f62c8f5ed8",
    "terrified": "f2dba9ce0082c4891dedf3920ba099c32a35959ad00dd2704b2b956c101a70fe",
}
# Ordered IDs and exact written texts sampled from the archived Jenny run.
PROMPTS = "2130c1d3b6969e9b093a1f1cdab22b1342c2dcb2fd66226c9356ca84ca719cbb"
MODEL = dict(model="diffa", decoder="fast_dllm", budget=1024, steps=128, block_length=32,
             temperature=0.0, chunk_seconds=30, checkpoint={
                 "zhoujiaming777/DIFFA-2": "8aea6122bafb25578cb49d142c6ac1f8e83e3dea",
                 "GSAI-ML/LLaDA-8B-Instruct": "08b83a6feb34df1a6011b80c3c00c7563e963b07",
                 "openai/whisper-large-v3": "06f233fe06e710322aca913c1bc4249a0d71fce1"})


def sample(run):
    package = "instruction_following_eval"
    for name, expected in ifeval.CHECKSUMS.items():
        dest = run / "release" / package / name
        for cache in (ROOT/"outputs/kimi-written-ifeval-508/release",
                      ROOT/"outputs/kimi-spoken-ifeval-remaining33/release",
                      ROOT/"outputs/v2/kimi-spoken-2048/ifeval/release",
                      MIX/"outputs/diffa-mix-1024/release/ifeval", ROOT/"external/ifeval"):
            src = cache / package / name
            if not dest.exists() and src.is_file() and digest(src) == expected:
                atomic_bytes(dest, src.read_bytes())
                break
    bank = ifeval.examples(run / "release")
    ids = random.Random(42).sample(sorted(bank), 100)
    signature = json.dumps([(q, bank[q]["prompt"]) for q in ids]).encode()
    if len(bank) != 541 or sha256(signature).hexdigest() != PROMPTS:
        raise ValueError("Unexpected IFEval questions")
    return bank, ids


def prepare():
    bank, ids = sample(OUT)
    for style, checksum in WAV.items():
        path = OUT / "audio" / (style + ".wav")
        if not path.exists():
            data = (PREVIEW / f"Davis-{style}.wav").read_bytes()
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"Different Davis preview for {style}")
            atomic_bytes(path, data)
        if digest(path) != checksum:
            raise ValueError(f"Changed saved audio for {style}")
        freeze(path.with_suffix(".json"), dict(clip_id=style, audio_sha256=checksum))
    records = [dict(question_id=q, order="", style=s, clip=s, prompt=bank[q]["prompt"])
               for q in ids for s in WAV]
    plan = dict(benchmark="ifeval", revision=ifeval.REVISION, model="diffa", placement="flipped",
                voice="en-US-DavisNeural", intensity=1.5, rate_offset=0, carrier=CARRIER,
                styles=list(WAV), audio=WAV, seed=42, budget=1024, bank={q:bank[q] for q in ids},
                records=records)
    freeze(OUT / "plan.json", plan)
    freeze(OUT / "model.json", MODEL)
    print("Verified 100 original written prompts and five Davis clips. 500 responses including resume.")
    return plan


def environment():
    source = next((p for p in (ROOT/"external/DIFFA/DIFFA-2", MIX/"external/DIFFA/DIFFA-2")
                   if (p/"src/modeling_DIFFA.py").is_file()), None)
    if source is None:
        raise FileNotFoundError("Missing DIFFA source")
    nltk = [ROOT/"outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk",
            ROOT/"outputs/kimi-spoken-ifeval-remaining33/nltk", MIX/"outputs/diffa-mix-1024/nltk"]
    env = dict(os.environ, HF_HOME=str(HUB.parent), HF_HUB_CACHE=str(HUB),
               HUGGINGFACE_HUB_CACHE=str(HUB), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1",
               NLTK_DATA=os.pathsep.join([*map(str,nltk), os.getenv("NLTK_DATA","")]))
    env.pop("TRANSFORMERS_CACHE", None)
    return env


def check_weights(revisions, hub=None):
    for model, rev in MODEL["checkpoint"].items():
        folder = (hub or HUB) / ("models--" + model.replace("/", "--"))
        ref = folder / "refs/main"
        revision = revisions.get(model) or (ref.read_text().strip() if ref.exists() else None)
        snapshot = folder / "snapshots" / rev
        if revision != rev or not (snapshot / "config.json").is_file():
            raise ValueError(f"Expected {model} revision {rev}, found {revision} in {folder}")
        names = ["pytorch_model.bin"]
        if model != "zhoujiaming777/DIFFA-2":
            for weights in ("model.safetensors", "pytorch_model.bin"):
                index = snapshot / (weights + ".index.json")
                if (snapshot / weights).is_file():
                    names = [weights]
                    break
                if index.is_file():
                    names = set(json.loads(index.read_text())["weight_map"].values())
                    break
        if not names or not all((snapshot / name).is_file() for name in names):
            raise ValueError(f"Missing weights in {snapshot}")


def check():
    import nltk
    from src.modeling_DIFFA import DIFFAModel
    from src.fast_dllm.model.modeling_llada import LLaDAModelLM
    from peft import get_peft_model
    from .diffa import model_revisions

    prepare()
    ifeval.official_scorer(OUT / "release")
    nltk.word_tokenize("Test.")
    check_weights(model_revisions())
    print("DIFFA inputs, model cache and IFEval scorer ready.")


def summary():
    natural = OUT / "natural"
    print("Davis written IFEval", len(list((natural/"answers").glob("*.json"))), "/ 500 generated")
    path = natural / "summary.json"
    if path.exists():
        rows = json.loads(path.read_text())
        for s in WAV:
            for r in rows:
                if r["style"] != s:
                    continue
                t = r.get("vs_neutral")
                text = f"{s} {r['metric']} {r['rate']:.2%}"
                if t:
                    p = t.get("mcnemar_exact_p", t.get("paired_swap_p"))
                    text += f" ({t['gain_pp']:+.2f} pp, p={p:.5g})"
                print(text)
    print("Log", OUT / "run.log")
    if ARCHIVE.exists():
        print("Download", ARCHIVE)


def run():
    plan = prepare()
    experiment.generate(OUT, plan)
    evaluation.evaluate(OUT, plan, ifeval)
    tmp = ARCHIVE.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as t:
        for name in ("plan.json", "audio", "model.json", "natural/scores.jsonl", "natural/summary.json"):
            t.add(OUT / name, arcname=name)
    tmp.replace(ARCHIVE)
    summary()


def verified_l26(pid):
    proc = Path("/proc") / str(pid)
    actual = (proc/"cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    expected = [os.fsencode(l26.full.extra.KIMI), b"-u", b"-m", b"v2.kimi_l26", b"run"]
    return (pid > 1 and actual[:5] == expected and (proc/"cwd").resolve() == ROOT
            and any(f.resolve() == l26.OUT/"worker.lock" for f in (proc/"fd").iterdir()))


def priority(pid, waiting, execute):
    if not pid:
        with lock(l26.full.extra.LEASE, wait=True):
            return execute()
    if not verified_l26(pid):
        raise ValueError("Expected this repository's active Kimi L26 worker")
    # The written worker is waiting on L26's lease. Keep it from jumping ahead.
    if not waiting or not l26.handoff(waiting):
        raise ValueError("Expected the queued written MathIF generator")
    interrupted = False
    try:
        with lock(l26.written.OUT / "worker.lock", wait=True):
            pass
        if not verified_l26(pid):
            raise ValueError("Kimi worker changed during handoff")
        os.kill(pid, signal.SIGTERM)
        interrupted = True
        with lock(l26.OUT / "worker.lock", wait=True):
            pass
        print("Paused Kimi at saved checkpoints. Davis has priority.", flush=True)
        with lock(l26.full.extra.LEASE, wait=True):
            execute()
    finally:
        if interrupted:
            print("Requeuing L26 followed by written MathIF", flush=True)
            l26.start(None, resume_written=True)
        else:
            l26.written.start()


def worker(args):
    print("Checking Davis pilot prerequisites before taking the GPU.", flush=True)
    env = environment()
    def call(phase):
        subprocess.run([sys.executable, "-u", "-m", MODULE, phase], env=env, cwd=ROOT, check=True)
    call("check")
    priority(args.pause_l26, args.waiting_written, lambda: call("run"))


def start(args):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"worker.lock").open("a") as lease, (OUT/"run.log").open("a") as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already queued", log.name)
            return
        if ARCHIVE.exists():
            summary()
            return
        cmd = [sys.executable, "-u", "-m", MODULE, "worker"]
        if args.pause_l26:
            cmd.extend(["--pause-l26", str(args.pause_l26), "--waiting-written", str(args.waiting_written)])
        proc = subprocess.Popen(cmd, cwd=ROOT, pass_fds=(lease.fileno(),), start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("Davis preflight PID", proc.pid, "Log", log.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start","worker","check","run","summary"))
    parser.add_argument("--pause-l26", type=int)
    parser.add_argument("--waiting-written", type=int)
    args = parser.parse_args()
    if bool(args.pause_l26) != bool(args.waiting_written):
        parser.error("Specify both Kimi PIDs to request priority.")
    if args.action in ("start","worker"):
        (start if args.action=="start" else worker)(args)
    else:
        {"check":check, "run":run, "summary":summary}[args.action]()
