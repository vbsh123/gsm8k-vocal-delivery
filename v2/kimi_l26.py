"""Retrospective spoken Kimi L26 +1 check on all three IF tasks. No new TTS."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import tarfile

from . import kimi_ifeval_541 as full, kimi_followup as written
from .utils import ROOT, digest, freeze, gpu, lock, write_json

old = full.prior.old
read = full.read
MODULE = "v2.kimi_l26"
OUT = ROOT / "outputs/kimi-spoken-IF-L26"
ARCHIVE = ROOT.parent / "kimi-spoken-IF-L26.tar.gz"
STYLES = full.prior.STYLES
# Archived spoken protocols, including the exact fit/test partitions and checkpoint.
SOURCE = {
    "ifeval": "7373bf8a5bae336f84e0001b1f64666c9b7a34f05dee23e8d2da8f873a396dfb",
    "mathif": "6eb572e6ed5238f41748ff61eea9c5c22c035f2012cd1c94267188948de58b0d",
    "pbif": "6e913cd92350afaae917521d585ad8cde5936a376b8d2cd5abaab381a6302084",
}
COUNTS = {"ifeval": 271, "mathif": 210, "pbif": 198}


def folder(task):
    return OUT / task if task == "ifeval" else old.folder(26, 1) / task


def check_source(task, cohort):
    spec, inputs, token = cohort
    if token != SOURCE[task] or set(spec["fit"]) & set(spec["test"]):
        raise ValueError(f"Unexpected {task} protocol or split")
    if task == "ifeval":
        root = folder(task)
        updated = dict(spec, layer=26, neutral_protocol=token)
        freeze(root / "protocol.json", updated)
        receipt = digest(root / "protocol.json")
        for q in spec["test"]:
            row = full.check_answer(full.answer_path("neutral", q), q, full.stamp("neutral", token))
            freeze(root / "neutral/answers" / (q + ".json"),
                   dict(row, settings=full.stamp("neutral", receipt), source_protocol=token))
        for style in STYLES:
            full.original_sum(style, updated, inputs, 26)
        return updated, inputs, receipt

    for style in STYLES:
        reference = read(old.folder(22, 1) / task / style / "protocol.json")
        if reference != dict(task_protocol=token, style=style, layer=22, strength=1,
                             vectors=digest(old.vector_file(task, style))):
            raise ValueError(f"Changed {task}/{style} fit")
        old.sweep_vectors(spec, inputs, token, style)
    for q, order, _, key in old.records(spec, inputs, "test"):
        if old.spoken.answer(old.OUT / task, "neutral", key, token) is None:
            raise ValueError(f"Missing neutral answer for {task}/{q}/{order}")
    return cohort


def prepare():
    cohorts = {}
    for task in SOURCE:
        source = full.prepare() if task == "ifeval" else old.prepare(task)
        cohorts[task] = check_source(task, source)
        print(task, "verified protocol, saved fits and neutral answers", flush=True)
    return cohorts


def generate_ifeval(model, sampler, style, cohort):
    spec, inputs, token = cohort
    root = folder("ifeval")
    v = full.direction(model, sampler, style, spec, inputs, token, out=root)
    v = v.to(next(model.layers[26].parameters()).device)
    settings = full.stamp(style, token, out=root)
    extra = set(spec["test"][254:])
    for i, q in enumerate(spec["test"], 1):
        path = root / style / "answers" / (q + ".json")
        if path.exists():
            full.check_answer(path, q, settings)
            continue
        clip = full.clip(q, "neutral", inputs, extra)
        with old.sweep.intervention(model, ("all", 26, 1), v):
            answer = model.generate(*clip)
        write_json(path, dict(question_id=q, settings=settings, **answer))
        print(f"ifeval {style} {i}/{len(spec['test'])} {q}", flush=True)


def report(task, style):
    root = folder(task) / style
    path = root / "paired.json"
    if not path.exists():
        dest = root / "answers" if task == "ifeval" else root / "answers" / style
        print(task, style, f"{len(list(dest.glob('*.json')))}/{COUNTS[task]} generated")
        return
    for name, r in read(path)["results"].items():
        if task == "ifeval":
            n = r.get("instructions", r["pairs"])
            a, b = r["baseline_correct"]/n, r["steered_correct"]/n
        else:
            a, b = r["neutral"], r["edited"]
        p = r.get("mcnemar_exact_p", r.get("paired_swap_p", r.get("p")))
        value = "NA" if p is None else f"{p:.5g}"
        print(f"{task} {style} {name} {a:.2%} -> {b:.2%} ({r['gain_pp']:+.2f} pp, p={value})")


def score(task, style):
    if task == "ifeval":
        full.score(style, out=folder(task))
    else:
        old.score(task, style, 26, 1, final=True)
    report(task, style)


def summary():
    print("Spoken Kimi, layer 26, +1 at every answer step, paired against original neutral")
    for task in SOURCE:
        for style in STYLES:
            report(task, style)
    print("Log", OUT / "run.log")
    if ARCHIVE.exists():
        print("Download", ARCHIVE)


def export():
    tmp = ARCHIVE.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        for task in SOURCE:
            root = folder(task)
            for style in STYLES:
                if not (root / style / "paired.json").is_file():
                    raise ValueError(f"Missing {task}/{style} scores")
                tar.add(root / style, arcname=f"{task}/{style}")
            base = root if task == "ifeval" else old.OUT / task
            tar.add(base / "protocol.json", arcname=f"{task}/protocol.json")
            if task == "ifeval":
                tar.add(root / "neutral", arcname="ifeval/neutral")
            else:
                tar.add(base / "answers/neutral", arcname=f"{task}/neutral/answers")
                for style in STYLES:
                    tar.add(old.vector_file(task, style), arcname=f"{task}/{style}/vectors.pt")
    tmp.replace(ARCHIVE)
    print("Download", ARCHIVE)


def handoff(pid):
    """Only interrupt the specified atomic-checkpoint MathIF generator, never its group."""
    if pid is None:
        return False
    if pid <= 1:
        raise ValueError("Expected a generator PID")
    proc = Path("/proc") / str(pid)
    fd = None
    try:
        if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            fd = os.pidfd_open(pid)
        argv = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        expected = [os.fsencode(written.KIMI), b"-u", b"-m", b"v2.kimi_followup", b"generate"]
        if argv != expected or (proc / "cwd").resolve(strict=True) != ROOT:
            raise ValueError("PID is not this repository's written MathIF generator")
        print("Releasing GPU from written MathIF generator", pid, flush=True)
        if fd is not None:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
        return True
    except (FileNotFoundError, ProcessLookupError):
        print("Written generator already exited")
        return False
    finally:
        if fd is not None:
            os.close(fd)


def run(pid, *, resume_written=False):
    import torch
    cohorts = prepare()
    interrupted = handoff(pid)
    with lock(full.extra.LEASE, wait=True):
        if interrupted or resume_written:
            # Wait for the old supervisor to exit, then restart behind this lease.
            with lock(written.OUT / "worker.lock", wait=True):
                pass
            if not written.ARCHIVE.exists():
                written.start()
                print("Written MathIF requeued behind L26", flush=True)
        with gpu(), torch.inference_mode():
            model = old.sweep.fit.Kimi(1024)
            from kimia_infer.utils.sampler import KimiASampler
            if len(model.layers) != 28 or any(c[0]["model"] != model.settings for c in cohorts.values()):
                raise ValueError("Kimi settings differ from the original spoken runs")
            for task, cohort in cohorts.items():
                for style in STYLES:
                    print("Starting", task, style, flush=True)
                    if task == "ifeval":
                        generate_ifeval(model, KimiASampler, style, cohort)
                    else:
                        old.generate_arm(model, KimiASampler, task, style, 26, 1, cohort, reuse=True)
                    subprocess.run([full.extra.GRADE, "-u", "-m", MODULE, "score",
                                    "--task", task, "--style", style], cwd=ROOT, check=True)
    export()


def start(pid, *, resume_written=False):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "worker.lock").open("a") as lease, (OUT / "run.log").open("a") as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already queued.", log.name)
            return
        if ARCHIVE.exists():
            summary()
            return
        env = dict(os.environ, HF_HOME=str(ROOT.parent / ".hf_home"),
                   HF_HUB_DISABLE_XET="1", PYTHONDONTWRITEBYTECODE="1")
        env.pop("TRANSFORMERS_CACHE", None)
        env["NLTK_DATA"] = os.pathsep.join([str(ROOT/"outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk"),
                                            str(full.extra.OUT/"nltk"), env.get("NLTK_DATA", "")])
        cmd = [full.extra.KIMI, "-u", "-m", MODULE, "run"]
        if resume_written:
            cmd.append("--resume-written")
        if pid is not None:
            cmd.extend(["--preempt-written", str(pid)])
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True,
                             pass_fds=(lease.fileno(),), stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT)
        print("Queued spoken Kimi L26 PID", p.pid, "Log", log.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "score", "summary"))
    parser.add_argument("--preempt-written", type=int)
    parser.add_argument("--resume-written", action="store_true")
    parser.add_argument("--task", choices=SOURCE)
    parser.add_argument("--style", choices=STYLES)
    args = parser.parse_args()
    if args.action == "score":
        if not args.task or not args.style:
            parser.error("score requires --task and --style")
        score(args.task, args.style)
    elif args.action == "summary":
        summary()
    else:
        (start if args.action == "start" else run)(args.preempt_written, resume_written=args.resume_written)
