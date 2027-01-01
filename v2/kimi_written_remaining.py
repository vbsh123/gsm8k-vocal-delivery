"""Complete written Kimi IFEval on Vox using only the 33 missing questions."""
import argparse
import fcntl
import os
import subprocess
from zipfile import ZipFile

from . import kimi_written_ifeval as prior
from .utils import ROOT, atomic_bytes, digest, freeze, lock

MODULE = "v2.kimi_written_remaining"
OUT = ROOT / "outputs/kimi-written-ifeval-remaining33"
ARCHIVE = ROOT.parent / "kimi-written-ifeval-remaining33.tar.gz"
KIMI = ROOT / ".venv-kimi-vox/bin/python"
GRADE = ROOT / ".venv-omni/bin/python"
PLAN = "25a0cfda339def915254e8028a55e772468610cd6f0793bb5e392ae00326dc85"
MODEL = "fdcde53eb8e4ba452623839e0ee0768fd7993be38d96fdde64f127004a9540f8"


def prepare():
    for name, sha in (("plan.json", PLAN), ("model.json", MODEL)):
        if digest(prior.OUT / name) != sha:
            raise ValueError(f"Unexpected original written IFEval {name}")
    original = prior.read(prior.OUT / "plan.json")
    for name, sha in prior.ifeval.CHECKSUMS.items():
        relative = "instruction_following_eval/" + name
        source = prior.OUT / "release" / relative
        target = OUT / "release" / relative
        if not target.exists() and source.exists() and digest(source) == sha:
            atomic_bytes(target, source.read_bytes())
    release = prior.ifeval.examples(OUT / "release")
    if any(release.get(q) != row for q, row in original["bank"].items()):
        raise ValueError("Written IFEval question bank changed")
    ids = sorted(set(release) - set(original["bank"]))
    bank = {q: release[q] for q in ids}
    if len(ids) != 33 or sum(len(r["instruction_id_list"]) for r in bank.values()) != 68:
        raise ValueError("Expected 33 new prompts and 68 instructions")
    with ZipFile(prior.BUNDLE) as z:
        if prior.written_audio(OUT, z) != original["audio"]:
            raise ValueError("Expected the original five Jenny clips")
    records = [dict(question_id=q, order="", style=s, clip=s, prompt=bank[q]["prompt"])
               for q in ids for s in prior.STYLES_ALL]
    plan = dict(original, bank=bank, records=records, original_plan=PLAN)
    freeze(OUT / "plan.json", plan)
    freeze(OUT / "model.json", prior.read(prior.OUT / "model.json"))
    return plan


def summary():
    prior.summary(OUT, ARCHIVE, "Written Kimi IFEval remaining", 33)
    print("Log", OUT / "run.log")


def worker():
    import nltk
    plan = prepare()
    prior.ifeval.official_scorer(OUT / "release")
    nltk.word_tokenize("Test.")
    print("Verified 33 new prompts and the original protocol. Waiting for Vox GPU.")
    subprocess.run([KIMI, "-u", "-m", MODULE, "generate"], cwd=ROOT, check=True)
    prior.score(plan, OUT, ARCHIVE)
    summary()


def generate():
    with lock(prior.LEASE, wait=True):
        prior.experiment.generate(OUT, prepare())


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
        prepare()
        if ARCHIVE.is_file() and (OUT / "summary.json").is_file():
            summary()
            return
        home = f"/dev/shm/kimi-vox-{os.getuid()}/hf"
        env = dict(os.environ, HF_HOME=home, HF_HUB_CACHE=home + "/hub", HF_HUB_DISABLE_XET="1",
                   PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", TQDM_DISABLE="1")
        for key in ("PYTHONHOME", "PYTHONPATH", "TRANSFORMERS_CACHE"):
            env.pop(key, None)
        env["NLTK_DATA"] = os.pathsep.join([str(ROOT / "outputs/omni-ifeval/nltk"),
            "/workspace/diffa-mix/outputs/diffa-mix-1024/nltk", env.get("NLTK_DATA", "")])
        proc = subprocess.Popen([GRADE, "-u", "-m", MODULE, "worker"], cwd=ROOT, env=env,
                                start_new_session=True, pass_fds=(lease.fileno(),),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f"Queued 165 written Kimi responses. PID {proc.pid}. Log {log.name}")


if __name__ == "__main__":
    actions = dict(start=start, worker=worker, generate=generate, summary=summary)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
