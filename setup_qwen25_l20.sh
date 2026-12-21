#!/usr/bin/env bash
# Detached follow-up to setup_qwen25_reverse.sh. Never interrupt the layer search.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD/outputs/qwen25-spoken-ifeval-1024-reverse-dev128"
out="$PWD/outputs/qwen25-spoken-1024-terrified-l20"
py="${QWEN25_PYTHON:-/venv/kimi-audio/bin/python}"
if [[ ! -x "$py" && -z "${QWEN25_PYTHON:-}" ]]; then py=.venv-omni/bin/python; fi
export NLTK_DATA="$base/nltk"
case "${1:-start}" in
    summary)
        if [[ -f "$out/run.log" ]]; then tail -n 2 "$out/run.log"; fi
        exec .venv-diffa/bin/python -u qwen25_l20.py summary ;;
    check) exec python3 -u qwen25_l20.py check ;;
    start|worker) ;;
    *) echo 'Usage: bash setup_qwen25_l20.sh start|check|summary'; exit 2 ;;
esac
[[ -x "$py" && -x .venv-diffa/bin/python && -f "$base/protocol.json" ]] || {
    echo 'Use the host with the active or completed Qwen2.5 sweep and .venv-diffa scorer.'; exit 1;
}
mkdir -p "$out"
if [[ "${1:-start}" == start ]]; then
    exec 9>"$out/worker.lock"
    flock -n 9 || { echo "Already queued or running. See $out/run.log"; exit 0; }
    nohup bash setup_qwen25_l20.sh worker </dev/null >>"$out/run.log" 2>&1 &
    echo "Qwen2.5 L20 queued after the reverse sweep. PID $! · $out/run.log"
    exit
fi
flock -n 9 || exit 1
echo 'Waiting for the Qwen2.5 sweep and held-out scoring to finish.'
exec 8>"$base/launch.lock"
flock 8
exec 7>"$base/worker.lock"
flock 7
[[ -f "$base/neutral/test/paired.json" ]] || {
    echo 'Sweep stopped before test scoring. Resume it and rerun the L20 start command.'; exit 1;
}
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export HF_HUB_CACHE="${QWEN25_CACHE:-/dev/shm/qwen25-omni-$UID/hub}" HF_HUB_DISABLE_XET=1
export PYTHONPATH="$base/packages-v1"
exec "$py" -u qwen25_l20.py run
