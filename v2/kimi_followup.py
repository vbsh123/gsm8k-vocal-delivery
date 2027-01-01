"""Run the retrospective spoken IFEval dev sweep, then written Kimi MathIF."""
import argparse
from collections import Counter
import fcntl
import gc
from hashlib import sha256
import json
import os
import resource
import subprocess
import tarfile
from zipfile import ZipFile

from . import evaluation, experiment, kimi_dev_layers as dev
from .benchmarks import mathif
from .examples import CARRIER, task_split
from .kimi_reasoning import BUNDLE, STYLES, read, written_audio
from .utils import ROOT, atomic_bytes, digest, freeze, lock

MODULE = "v2.kimi_followup"
OUT = ROOT / "outputs/kimi-written-mathif-L22"
ARCHIVE = ROOT.parent / "kimi-written-mathif-L22.tar.gz"
GRADE = dev.sweep.overnight.SCORER
KIMI = dev.sweep.overnight.KIMI_PYTHON
# ID sets from the original spoken MathIF run, separately sorted within each half.
SPLIT_HASH = "6dc6bc9173a3b34146d13b8a4cc707a8dd48bd1a74669bae730312bd9dd70c9e"
CACHES = [ROOT / "outputs/v2" / name / "mathif/release"
          for name in ("kimi-spoken-2048", "kimi-spoken-missing-emotions-1024")]


def prepare():
    cache = OUT / "release"
    for name, checksum in mathif.HASHES.items():
        if not (cache / name).exists():
            for source in CACHES:
                path = source / name
                if path.is_file() and digest(path) == checksum:
                    atomic_bytes(cache / name, path.read_bytes())
                    break
    bank = mathif.examples(cache)
    fit, test = task_split("mathif", bank)
    key = json.dumps([sorted(fit), sorted(test)]).encode()
    if (len(fit) != 210 or len(test) != 210 or len(set(fit + test)) != 420
            or set(fit + test) != set(bank) or sha256(key).hexdigest() != SPLIT_HASH):
        raise ValueError("Expected the original spoken MathIF 210/210 split")
    styles = ["neutral", *STYLES]
    with ZipFile(BUNDLE) as bundle:
        audio = written_audio(OUT, bundle)
    if set(audio) != set(styles):
        raise ValueError("Expected all five Jenny clips")
    records = [dict(question_id=q, order="", style=s, clip=s, prompt=mathif.prompt(bank[q]))
               for q in fit + test for s in styles]
    plan = dict(benchmark="mathif", model="kimi", placement="flipped", input_order="text-first",
                budget=1024, seed=42, styles=styles, bank=bank, audio=audio, carrier=CARRIER,
                data_revision=mathif.DATA_REV, code_revision=mathif.CODE_REV, records=records,
                full_delivery=True, reasoning_split=dict(collection_ids=fit, test_ids=test),
                layer=22, strength=1, method="divergence", schedule="all")
    freeze(OUT / "plan.json", plan)
    return plan


def generate():
    plan = prepare()
    split = plan["reasoning_split"]
    with lock(dev.LEASE, wait=True):
        experiment.generate(OUT, plan)
        for style in STYLES:
            gc.collect()
            path = experiment.collect(OUT, plan, split["collection_ids"], split["test_ids"],
                                      style, 22, "answer", None, method="divergence")
            gc.collect()
            experiment.generate(OUT, plan, vector=path, strength=1, schedule="all")


def edits():
    return {s: OUT / "steered" / f"{s}-L22-answer-divergence-all-x1" for s in STYLES}


def score():
    plan = prepare()
    split = plan["reasoning_split"]
    if set((OUT / "steered").glob("*")) != set(edits().values()):
        raise ValueError("Expected all four written MathIF edits")
    if not (OUT / "natural/answers").is_dir():
        raise ValueError("Missing delivery responses")
    files = ["plan.json", "model.json", "audio", "vectors",
             "natural/scores.jsonl", "natural/summary.json"]
    for style, folder in edits().items():
        vector = OUT / "vectors" / f"{style}-L22-answer-divergence"
        fit = read(vector / "fit.json")
        spec = read(folder / "intervention.json")
        expected = dict(vector_sha256=digest(vector / "direction.pt"), source_benchmark="mathif",
                        target_ids=sorted(split["test_ids"]), emotion=style, layer=22, group="answer",
                        head=None, strength=1, schedule="all", method="divergence")
        if (spec != expected or fit["plan_sha256"] != digest(OUT / "plan.json")
                or any(fit[k] != v for k, v in split.items())):
            raise ValueError(f"Unexpected MathIF intervention for {style}")
        files.extend(folder.relative_to(OUT) / f for f in
                     ("intervention.json", "scores.jsonl", "summary.json"))
    # The released checker scores every saved response. Paired tests use matched IDs.
    evaluation.evaluate(OUT, plan, mathif)
    temp = ARCHIVE.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz") as tar:
        for name in files:
            tar.add(OUT / name, arcname=str(name))
    temp.replace(ARCHIVE)


def summary():
    folder = dev.sweep.OUT / dev.SPLIT
    n = sum(len(list((folder / arm).glob("*.json"))) for arm in dev.ARMS)
    print(f"Spoken IFEval dev64: {n}/1792 layer responses including reused L12")
    if (folder / "paired.json").is_file():
        dev.report(read(folder / "paired.json")["results"])
    if dev.ARCHIVE.is_file():
        print("Download", dev.ARCHIVE)
    counts = Counter(read(p)["record"]["style"] for p in (OUT / "natural/answers").glob("*.json"))
    print("Written MathIF", *(f"{s}={counts[s]}/420" for s in ("neutral", *STYLES)))
    for style, path in [(None, OUT / "natural"), *edits().items()]:
        if style:
            print(f"steered-{style} {len(list((path / 'answers').glob('*.json')))}/210")
        if (path / "summary.json").is_file():
            for row in read(path / "summary.json"):
                label = "steered-" + style if style else row["style"]
                text = f"{label} {row['metric']} N={row['n']} {100 * row['rate']:.2f}%"
                if "vs_neutral" in row:
                    test = row["vs_neutral"]
                    p = test.get("mcnemar_exact_p", test.get("p"))
                    text += f" ({test['gain_pp']:+.2f} pp vs matched Neutral"
                    text += (f", p={p:.5g}" if p is not None else "") + ")"
                print(text)
    if ARCHIVE.is_file():
        print("Download", ARCHIVE)
    print("Queue log", OUT / "run.log")


def worker():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    print("Starting retrospective development sweep")
    with lock(dev.sweep.OUT / dev.SPLIT / "worker.lock", wait=True):
        sweep = subprocess.run([GRADE, "-u", "-m", dev.MODULE, "worker"], cwd=ROOT)
    if sweep.returncode:
        print("Development sweep failed. Continuing independent fixed-L22 MathIF run.")
    print("Starting written MathIF, 420 delivery and 210 held-out steering prompts")
    subprocess.run([KIMI, "-u", "-m", MODULE, "generate"], cwd=ROOT, check=True)
    score()
    summary()
    sweep.check_returncode()
    print("Both jobs finished.")


def start():
    for path in (GRADE, KIMI):
        if not path.is_file():
            raise FileNotFoundError(path)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "worker.lock").open("a") as lease, (OUT / "run.log").open("a") as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already queued.", log.name)
            return
        env = dict(os.environ, HF_HOME=str(dev.sweep.HUB.parent), HF_HUB_DISABLE_XET="1",
                   PYTHONDONTWRITEBYTECODE="1", TQDM_DISABLE="1")
        env.pop("TRANSFORMERS_CACHE", None)
        env["NLTK_DATA"] = os.pathsep.join([
            str(ROOT / "outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk"),
            str(ROOT / "outputs/kimi-spoken-ifeval-remaining33/nltk"), env.get("NLTK_DATA", "")])
        proc = subprocess.Popen([GRADE, "-u", "-m", MODULE, "worker"], cwd=ROOT, env=env,
                                start_new_session=True, pass_fds=(lease.fileno(),),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f"Queued dev64 then written MathIF. PID {proc.pid}. Log {log.name}")
        return proc


if __name__ == "__main__":
    actions = dict(start=start, worker=worker, generate=generate, summary=summary, score=score)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
