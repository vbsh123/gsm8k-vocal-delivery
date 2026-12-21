#!/usr/bin/env bash
# Keep Kimi's CUDA environment unchanged. Install the Qwen/scoring overlay on disk.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
out="$PWD/outputs/qwen25-spoken-ifeval-1024-reverse-dev128"
py="${QWEN25_PYTHON:-/venv/kimi-audio/bin/python}"
if [[ ! -x "$py" && -z "${QWEN25_PYTHON:-}" ]]; then py=.venv-omni/bin/python; fi
action="${1:-start}"
case "$action" in
    check) exec python3 -u qwen25_reverse.py check ;;
    summary)
        if [[ -f "$out/run.log" ]]; then tail -n 2 "$out/run.log"; fi
        if [[ ! -x "$py" ]]; then py=python3; fi
        exec "$py" -u qwen25_reverse.py summary ;;
    start|run|worker) ;;
    *) echo 'Usage: bash setup_qwen25_reverse.sh start|run|check|summary'; exit 2 ;;
esac
[[ -x "$py" ]] || { echo 'Use the Kimi GPU machine or set QWEN25_PYTHON to a prepared CUDA Python.'; exit 1; }
mkdir -p "$out"
if [[ "$action" != worker ]]; then
    exec 9>"$out/launch.lock"
    flock -n 9 || { echo "Already running or queued. See $out/run.log"; exit 1; }
    "$py" -u qwen25_reverse.py check
    if [[ "$action" == start ]]; then
        nohup bash setup_qwen25_reverse.sh worker </dev/null >>"$out/run.log" 2>&1 &
        echo "Qwen2.5 launcher PID $! · stops Kimi after preflight, no automatic restart · $out/run.log"
        exit
    fi
else
    flock -n 9 || exit 1
fi
export HF_HUB_CACHE="${QWEN25_CACHE:-/dev/shm/qwen25-omni-$UID/hub}" HF_HUB_DISABLE_XET=1
mkdir -p "$HF_HUB_CACHE"
df -h "$out" "$HF_HUB_CACHE"
"$py" - <<'PY'
import os, shutil
from pathlib import Path
from run_queues.qwen_after_kimi import disk_target
cache = Path(os.environ['HF_HUB_CACHE'])
need = disk_target(cache, True)
if shutil.disk_usage(cache).free < need:
    raise SystemExit(f'Need {need/2**30:.1f} GiB in {cache}. Set QWEN25_CACHE to a larger volume.')
PY
deps="$out/packages-v1"
export PYTHONPATH="$deps" NLTK_DATA="$out/nltk"
if [[ ! -f "$deps/ready" ]]; then
    "$py" -m pip install --target "$deps" --upgrade --no-cache-dir --no-compile --no-deps \
        transformers==4.52.4 tokenizers==0.21.4 huggingface-hub==0.32.4 \
        absl-py langdetect immutabledict nltk==3.9.2 click joblib six
    if ! "$py" -c 'import torchvision' 2>/dev/null; then
        "$py" -c 'import torch; assert torch.__version__.startswith("2.7.1") and torch.version.cuda=="12.8"'
        "$py" -m pip install --target "$deps" --no-cache-dir --no-compile --no-deps \
            torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
    fi
    "$py" -c 'from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor; import librosa, accelerate, scipy, soundfile'
    "$py" -c 'import nltk, os; nltk.download("punkt_tab", download_dir=os.environ["NLTK_DATA"], raise_on_error=True)'
    touch "$deps/ready"
fi
exec "$py" -u qwen25_reverse.py run
