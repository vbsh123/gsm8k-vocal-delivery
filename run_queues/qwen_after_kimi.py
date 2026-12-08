"""Run the paired Qwen IFEval pilot on Phi after Kimi finishes the all-layer test."""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from kimi_ifeval_aligned_fit import OUT as KIMI_OUT
from qwen_ifeval import OUT, qwen
from run_queues.kimi_phi_space import GIB, HUB, reclaim_weights
from v2.utils import ROOT, gpu, lock

KIMI = KIMI_OUT.with_name(KIMI_OUT.name + "-all-layers")
SCORER = ROOT / ".venv-diffa/bin/python"
LOG = OUT / "after-kimi.log"
DIFFA_MODELS = ("GSAI-ML/LLaDA-8B-Instruct", "zhoujiaming777/DIFFA-2")
# Published sizes at qwen.REVISION. Count only complete shards in the active cache.
SHARDS = (4985055504, 4991496800, 4991496904, 4969489824, 2425322160)


def disk_target(hub, ready):
    snapshot = hub / "models--Qwen--Qwen2.5-Omni-7B/snapshots" / qwen.REVISION
    missing = 0
    for i, size in enumerate(SHARDS, 1):
        shard = snapshot / f"model-{i:05}-of-00005.safetensors"
        if not shard.is_file() or shard.stat().st_size != size:
            missing += size
    # Workspace and /venv share Phi's overlay. Allow setup space only until installed.
    return missing + (2 if ready else 13) * GIB


def env_ready():
    envs = json.loads(subprocess.check_output(["conda", "env", "list", "--json"]))["envs"]
    for env in map(Path, envs):
        if env.name == "qwen-omni":
            code = ("import librosa, soundfile, torch, torchvision, accelerate, transformers;"
                    "from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor;"
                    "assert torch.__version__.split('+')[0]=='2.7.1' and transformers.__version__=='4.52.4'"
                    " and torch.version.cuda=='12.6'")
            python = env / "bin/python"
            if python.is_file() and subprocess.run([python, "-c", code], stdout=subprocess.DEVNULL).returncode == 0:
                return python
    return None


def print_space(needed):
    free = shutil.disk_usage(ROOT).free
    print(f"Phi disk: {free/GIB:.1f} GiB free, estimated {needed/GIB:.1f} GiB needed, "
          f"{max(0, needed-free)/GIB:.1f} GiB short.", flush=True)
    return free


def wait_for_kimi():
    print("Waiting for Kimi all-layer steering to finish held-out scoring.", flush=True)
    while True:
        with lock(KIMI / "worker.lock", wait=True):
            scores = KIMI / "test-scores.json"
            if scores.exists():
                rows = json.loads(scores.read_text())
                if len(rows) == 4 and all(r["strict_prompt"]["pairs"] == 254 for r in rows.values()):
                    return
        print("Kimi worker lock released without complete test scores. Waiting for its resume.", flush=True)
        time.sleep(60)


def worker(clean):
    os.environ.update(HF_HOME=str(HUB.parent), HF_HUB_CACHE=str(HUB), HF_HUB_DISABLE_XET="1")
    def pilot(python, action):
        subprocess.run([python, "-u", "qwen_ifeval.py", action], cwd=ROOT, check=True)
    pilot(SCORER, "check")
    wait_for_kimi()
    python = env_ready()
    needed = disk_target(HUB, bool(python))
    if clean and print_space(needed) < needed:
        if ROOT.parent != Path("/workspace"):
            raise ValueError("Phi cleanup expects /workspace/gsm8k-vocal-delivery")
        with gpu():
            for model in DIFFA_MODELS:
                if shutil.disk_usage(ROOT).free < needed:
                    reclaim_weights(model, needed)
    if print_space(needed) < needed:
        print("Waiting for more disk. Run the space command to inspect the remaining gap.", flush=True)
        while shutil.disk_usage(ROOT).free < needed:
            time.sleep(60)
    if not python:
        subprocess.run(["bash", "setup_qwen_omni.sh"], cwd=ROOT, check=True)
        python = env_ready()
        if not python:
            raise RuntimeError("Qwen environment failed its import/version check")
    needed = disk_target(HUB, True)
    if print_space(needed) < needed:
        print("Waiting for checkpoint download space after environment setup.", flush=True)
        while shutil.disk_usage(ROOT).free < needed:
            time.sleep(60)
    pilot(python, "run")
    pilot(SCORER, "score")
    pilot(SCORER, "summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "worker", "space"))
    parser.add_argument("--clean-diffa", action="store_true", help="Evict verified downloadable DIFFA weights if needed on Phi.")
    args = parser.parse_args()
    if args.action == "space":
        print_space(disk_target(HUB, bool(env_ready())))
        paths = [HUB / ("models--" + model.replace("/", "--")) for model in DIFFA_MODELS]
        for path in paths:
            if path.exists():
                subprocess.run(["du", "-sh", path], check=True)
        return
    if args.action == "worker":
        worker(args.clean_diffa)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "after-kimi.lock").open("a") as lease, LOG.open("ab") as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Already queued. Log: {LOG}")
            return
        process = subprocess.Popen([sys.executable, "-u", "-m", "run_queues.qwen_after_kimi", "worker",
                                    *(["--clean-diffa"] if args.clean_diffa else [])],
                                   cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, pass_fds=(lease.fileno(),))
        print(f"Queued PID {process.pid}. Log: {LOG}")


if __name__ == "__main__":
    main()
