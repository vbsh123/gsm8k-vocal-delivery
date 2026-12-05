"""Schedule spoken Kimi IF evaluation on Phi behind its 2,048-token DIFFA queue."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

from run_queues.kimi_phi_space import WORKSPACE, clear_transfers, reserve
from run_queues.kimi_spoken_audio import (
    MISSING_RUNS,
    MISSING_TOTAL,
    REFERENCE,
    ROOT,
    RUNS,
    TOTAL,
    prepare_audio,
)
from v2.utils import lock

DIFFA = ROOT / "outputs/v2/diffa-flipped-2048"
SCORER = ROOT / ".venv-diffa/bin/python"


def space():
    for path in dict.fromkeys((Path("/workspace"), Path.home(), Path("/tmp"))):
        if path.is_dir():
            d = shutil.disk_usage(path)
            print(
                f"{path}: {d.free / 2**30:.1f} GiB free of {d.total / 2**30:.1f}",
                flush=True,
            )


def clean():
    space()
    for python in dict.fromkeys((sys.executable, str(SCORER))):
        if Path(python).is_file():
            subprocess.run([python, "-m", "pip", "cache", "purge"], check=False)
    if shutil.which("conda"):
        subprocess.run(["conda", "clean", "--tarballs", "--yes"], check=False)
    space()


def start(args, runs):
    log_file = runs / "phi.log"
    runs.mkdir(parents=True, exist_ok=True)
    with (runs / "phi.start.lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Already scheduled. Log: {log_file}")
            return
        command = [sys.executable, "-u", "-m", __spec__.name, "run"]
        if args.missing_emotions:
            command.append("--missing-emotions")
        if args.reclaim:
            command.append("--reclaim")
        if args.synthesize_missing:
            command.append("--synthesize-missing")
        with log_file.open("a") as log:
            job = subprocess.Popen(
                command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(owner.fileno(),),
            )
        print(f"Scheduled Phi Kimi queue PID {job.pid}. Log: {log_file}")


def kimi_python():
    envs = json.loads(subprocess.check_output(["conda", "env", "list", "--json"]))[
        "envs"
    ]
    return next(
        (Path(p) / "bin/python" for p in envs if Path(p).name == "kimi-audio"), None
    )


def setup():
    if not shutil.which("conda"):
        raise RuntimeError(
            "Phi needs conda for the isolated Kimi Python 3.10 environment."
        )
    python = kimi_python()
    if (
        not python
        or subprocess.run(
            [str(python), "-u", "evaluate_kimi_audio.py", "--download-only"]
        ).returncode
    ):
        subprocess.run(["bash", "setup_kimi_audio.sh"], check=True)
    return kimi_python()


def run(args, runs, totals):
    with lock(runs / "worker.lock"):
        if (
            not (DIFFA / "phi.lock").exists()
            or not (DIFFA / "mathif/plan.json").is_file()
        ):
            raise RuntimeError(
                "Expected Phi's existing DIFFA 2048 queue. Check the machine before cleanup."
            )
        if not shutil.which("conda") and os.environ.get("CONDA_EXE"):
            os.environ["PATH"] = (
                str(Path(os.environ["CONDA_EXE"]).parent)
                + os.pathsep
                + os.environ["PATH"]
            )
        if shutil.which("conda") is None:
            raise RuntimeError(
                "Run the launcher from Phi's (main) shell with conda on PATH."
            )
        if not SCORER.is_file():
            raise FileNotFoundError(f"Phi scorer unavailable: {SCORER}")
        if args.reclaim:
            clean()
            clear_transfers()
        print("Waiting for Phi's DIFFA MathIF and IFBench 2k evaluations.", flush=True)
        # The queue start lock survives across both benchmark subprocesses. Check the results
        # as well so a crashed or never-started predecessor does not look like completion.
        with (
            lock(DIFFA / "phi.start.lock", wait=True),
            lock(DIFFA / "phi.lock", wait=True),
        ):
            for task, total in (("mathif", 2100), ("ifbench", 1500)):
                scores = DIFFA / task / "natural/scores.jsonl"
                count = len(scores.read_text().splitlines()) if scores.is_file() else 0
                if count != total:
                    raise RuntimeError(
                        f"DIFFA {task} has {count}/{total} scores. Resume its Phi queue first."
                    )
        cache = WORKSPACE / ".hf_home"
        os.environ["HF_HOME"] = str(cache)
        # A waiting unrelated GPU job can acquire the shared lock between benchmark stages.
        # Hold it while evicting weights so no managed model can be loading a shard.
        import_time_check = [
            "-c",
            "import torch, transformers, flash_attn; assert transformers.__version__ == '4.51.3'",
        ]
        env = kimi_python() if shutil.which("conda") else None
        installed = bool(
            env
            and subprocess.run(
                [str(env), *import_time_check], capture_output=True
            ).returncode
            == 0
        )
        reserve(cache, installed, args.reclaim, missing_emotions=args.missing_emotions)
        # Keep space for the model download before writing any new paid recordings.
        python = setup() if args.missing_emotions else None
        failed = []
        for task in totals:
            try:
                if not prepare_audio(
                    task,
                    args.synthesize_missing,
                    missing_emotions=args.missing_emotions,
                ):
                    failed.append(task)
                    continue
                if python is None:
                    python = setup()
                for action, interpreter in (("generate", python), ("score", SCORER)):
                    subprocess.run(
                        [
                            str(interpreter),
                            "-u",
                            "-m",
                            f"v2.benchmarks.{task}",
                            action,
                            "--run",
                            str(runs / task),
                        ],
                        check=True,
                    )
            except Exception:
                traceback.print_exc()
                failed.append(task)
        if failed:
            raise SystemExit(
                f"Incomplete: {', '.join(failed)}. Correct the logged issue and run start again."
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "space", "summary"))
    parser.add_argument(
        "--reclaim",
        action="store_true",
        help="Clear package caches and verified laptop-backed transfers. After DIFFA finishes, "
        "evict redownloadable Phi-4/DIFFA/Whisper weights only if needed.",
    )
    parser.add_argument(
        "--synthesize-missing",
        action="store_true",
        help="Allow paid Azure requests for new style cells missing from local manifests.",
    )
    parser.add_argument(
        "--missing-emotions",
        action="store_true",
        help="Complete only the three absent natural spoken IFBench and MathIF styles at the original 1024-token budget.",
    )
    args = parser.parse_args()
    runs, totals = (
        (MISSING_RUNS, MISSING_TOTAL) if args.missing_emotions else (RUNS, TOTAL)
    )
    os.chdir(ROOT)
    if args.action == "space":
        space()
    elif args.action == "start":
        start(args, runs)
    elif args.action == "summary":
        for task, total in totals.items():
            subprocess.run(
                [
                    str(SCORER),
                    "-m",
                    "v2.natural_summary",
                    str(runs / task),
                    str(total),
                    *(["--reference", str(REFERENCE)] if args.missing_emotions else []),
                ],
                check=True,
            )
    else:
        run(args, runs, totals)


if __name__ == "__main__":
    main()
