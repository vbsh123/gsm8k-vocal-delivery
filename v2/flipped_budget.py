"""Queue the four natural DIFFA flipped evaluations at a 2,048-token answer budget."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .examples import CARRIER
from .utils import ROOT, digest, lock
from .workflow import main as stage

OUTPUTS = ROOT / "outputs"
RUNS = OUTPUTS / "v2" / "diffa-flipped-2048"
QUEUES = {"original": ("ifeval", "pbif"), "phi": ("mathif", "ifbench")}
BANKS = {
    "ifeval": ("diffa-ifeval-flipped-long-six-rate0", 541),
    "pbif": ("diffa-pbif-added-styles-rate0", 198),
    "mathif": ("diffa-mathif-flipped", 420),
    "ifbench": ("diffa-ifbench-flipped", 300),
}
# Original default-rate Jenny recordings of "Complete the task provided in the text."
WAV_HASHES = {
    "neutral": "ccd4fc8029efb43bc2ecb2c35260492ff0818c14ef9894e7269284a88c6e36e0",
    "angry": "f3acd1aa30850f8951c07c9793637bd189d85d25bdb004a8f0e4e44991643bcb",
    "sad": "e3edda6426e3c003602be1c2411fdcd37920380cdceea5b58d94e9ff4d8af7c2",
    "happy": "3a533c4b983b4f5436064090ae79ddeabe9de9694f2917c6dccc42bf2cf6a821",
    "terrified": "2e2ff5313864e7a70c0c8689a94645f9c491cf5a57ec33631ec46c484161a74f",
}


def carrier(style, saved_paths):
    filename = f"{style}.wav"
    original = f"q00000-azure-{style}.wav"
    paths = [*saved_paths,
             OUTPUTS / "diffa-ifeval-flipped-long-six-rate0/carriers/rate+0" / original,
             OUTPUTS / "diffa-pbif-flipped-emotion-x1/audio" / filename,
             OUTPUTS / "diffa-pbif-added-styles-rate0/audio/rate+0" / original,
             OUTPUTS / "diffa-pbif-neutral-angry-rate0/audio/rate+0" / original,
             OUTPUTS / "diffa-pbif-placement-vectors" / filename]
    for path in paths:
        if path.is_file() and digest(path) == WAV_HASHES[style]:
            return path.read_bytes()
    for parent in (ROOT / "inputs/flipped-steering", Path("/workspace"), OUTPUTS, ROOT):
        bundle = parent / "kimi-pbif-inputs.zip"
        if bundle.is_file():
            with ZipFile(bundle) as archive:
                data = archive.read(filename)
            if sha256(data).hexdigest() == WAV_HASHES[style]:
                return data
    raise FileNotFoundError(f"Missing original {style} WAV. Place kimi-pbif-inputs.zip in /workspace.")


def prepare(task):
    source, size = BANKS[task]
    config = OUTPUTS / source / "run_config.json"
    old = json.loads(config.read_text())
    if len(old["bank"]) != size or old["max_new_tokens"] != 1024:
        raise ValueError(f"Unexpected 1,024-token reference bank in {config}")
    run = RUNS / task
    stage(task, ["prepare", "--run", str(run), "--bank", str(config), "--model", "diffa",
                 "--placement", "flipped", "--budget", "2048", "--styles", *WAV_HASHES])
    plan = json.loads((run / "plan.json").read_text())
    prompts = {(r["question_id"], r["order"]): r["prompt"] for r in plan["records"]}
    saved_paths = {s: set() for s in WAV_HASHES}
    reference_prompts = {}
    for row in old["records"]:
        style = row["style"]
        if style in WAV_HASHES:
            if (row["audio_sha256"] != WAV_HASHES[style] or row.get("carrier_rate", 0) != 0
                    or row["spoken_prompt"] != CARRIER):
                raise ValueError(f"Carrier mismatch for {style} in {config}")
            key = row["question_id"], row.get("order", "")
            if prompts[key] != row["prompt"]:
                raise ValueError(f"Written prompt differs from reference: {key}")
            reference_prompts[key] = row["prompt"]
            saved_paths[style].add(Path(row["audio_file"]))
    if prompts != reference_prompts or len(plan["records"]) != size * len(WAV_HASHES) * (2 if task == "pbif" else 1):
        raise ValueError(f"Incorrect prompt coverage for {task}")
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        rows = []
        for request in plan["requests"].values():
            style = request["style"]
            filename = style + ".wav"
            (directory / filename).write_bytes(carrier(style, saved_paths[style]))
            rows.append(dict(provider="azure", question_id="carrier", request=request["ssml"], audio_path=filename))
        manifest = directory / "plan.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
        stage(task, ["audio", "--run", str(run), "--manifest", str(manifest)])


def reuse_scorer_cache(task):
    """Use locally installed release files when present; the v2 scorer fetches missing files."""
    from .benchmarks import ifbench, mathif, pbif

    if task == "mathif":
        cache, names = OUTPUTS / "mathif-release", mathif.HASHES
    elif task == "ifbench":
        cache, names = ROOT / "external/ifbench", ifbench.FILES
    elif task == "pbif":
        cache, names = OUTPUTS / BANKS[task][0] / "upstream", pbif.SOURCES
    else:
        cache = ROOT / "external/ifeval"
        package = cache / "instruction_following_eval"
        names = [f.relative_to(cache) for f in package.glob("*.py")]
        names += ["instruction_following_eval/requirements.txt",
                  "instruction_following_eval/data/input_data.jsonl"]
    for name in names:
        src, dest = cache / name, RUNS / task / "release" / name
        if src.is_file() and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", choices=QUEUES)
    parser.add_argument("action", choices=("prepare", "start", "run", "summary"))
    args = parser.parse_args()
    os.chdir(ROOT)
    RUNS.mkdir(parents=True, exist_ok=True)
    log = RUNS / f"{args.queue}.log"
    if args.action == "start":
        # Pass the locked file descriptor to the worker so duplicate starts cannot race.
        import fcntl
        with (RUNS / f"{args.queue}.start.lock").open("a") as owner:
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"{args.queue} queue already started. Log: {log}")
                return
            with log.open("a") as out:
                worker = subprocess.Popen([sys.executable, "-u", "-m", "v2.flipped_budget", args.queue, "run"],
                                          stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                          pass_fds=(owner.fileno(),), start_new_session=True)
        print(f"{args.queue} queue PID {worker.pid}. Log: {log}")
        return
    if args.action == "summary":
        for task in QUEUES[args.queue]:
            run = RUNS / task / "natural"
            total = BANKS[task][1] * len(WAV_HASHES) * (2 if task == "pbif" else 1)
            print(f"{task}: {sum(1 for _ in (run/'answers').glob('*.json'))}/{total} responses")
            if (run / "summary.json").exists():
                for row in json.loads((run / "summary.json").read_text()):
                    if delta := row.get("vs_neutral"):
                        print(f"  {row['order']} {row['style']} {row['metric']}: {delta['gain_pp']:+.2f} pp")
        return
    if "HF_HOME" not in os.environ and Path("/workspace/.hf_home/hub").is_dir():
        os.environ["HF_HOME"] = "/workspace/.hf_home"
    failed = []
    with lock(RUNS / f"{args.queue}.lock"):
        for task in QUEUES[args.queue]:
            try:
                prepare(task)
                reuse_scorer_cache(task)
                if args.action == "run":
                    for action in ("generate", "score"):
                        subprocess.run([sys.executable, "-u", "-m", f"v2.benchmarks.{task}",
                                        action, "--run", str(RUNS / task)], check=True)
            except Exception:
                traceback.print_exc()
                failed.append(task)
    if failed:
        raise SystemExit(f"Failed: {', '.join(failed)}. Rerun after correcting the logged error.")


if __name__ == "__main__":
    main()
