#!/usr/bin/env bash
# Reuse the Voxtral machine's CUDA environment and Jenny recordings.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/dev/shm/ultravox-ifeval HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
export HF_HUB_CACHE="$HF_HOME/hub" NLTK_DATA="$PWD/outputs/omni-ifeval/nltk"
out="$PWD/outputs/ultravox-ifeval-128"
py=.venv-omni/bin/python
deps="$out/packages-v1"
action="${1:-start}"
mkdir -p "$out"
[[ -x "$py" ]] || { echo 'Use the Voxtral machine with .venv-omni.'; exit 1; }
case "$action" in
    steer|steer-check|steer-summary)
        sweep="$out/spoken-angry-reverse-dev128"
        export PYTHONPATH="$deps"
        if [[ "$action" == steer-summary ]]; then
            if [[ -f "$sweep/run.log" ]]; then tail -n 3 "$sweep/run.log"; fi
            exec "$py" -u ultravox_reverse.py summary
        fi
        [[ -f "$deps/ready" && -f "$out/protocol.json" ]] || { echo 'Use the completed Ultravox screen machine.'; exit 1; }
        mkdir -p "$sweep"
        exec 9>"$sweep/launch.lock"
        flock -n 9 || { echo "Ultravox steering already queued. See $sweep/run.log"; exit 0; }
        "$py" -u ultravox_reverse.py check --archives "${OMNI_ARCHIVES:-/workspace}"
        if [[ "$action" == steer-check ]]; then exit 0; fi
        nohup "$py" -u ultravox_reverse.py run --archives "${OMNI_ARCHIVES:-/workspace}" </dev/null >>"$sweep/run.log" 2>&1 &
        echo "Spoken Ultravox angry ×−1 sweep PID $! · $sweep/run.log"
        exit ;;
    summary|examples)
        if [[ -f "$out/run.log" ]]; then tail -n 3 "$out/run.log"; fi
        exec "$py" -u ultravox_ifeval.py "$action" ;;
    check) exec "$py" -u ultravox_ifeval.py check --archives "${OMNI_ARCHIVES:-/workspace}" ;;
    start|run)
        exec 9>"$out/launch.lock"
        flock -n 9 || { echo "Ultravox already queued. See $out/run.log"; exit 0; }
        if [[ "$action" == start ]]; then
            "$py" -u ultravox_ifeval.py check --archives "${OMNI_ARCHIVES:-/workspace}"
            nohup bash "$PWD/setup_ultravox_ifeval.sh" worker </dev/null >>"$out/run.log" 2>&1 &
            echo "Ultravox PID $! · $out/run.log"
            exit
        fi ;;
    worker) flock -n 9 || exit 1 ;;
    *) echo 'Usage: bash setup_ultravox_ifeval.sh start|check|run|summary|examples|steer|steer-check|steer-summary'; exit 2 ;;
esac
df -h . /dev/shm
if [[ ! -f "$deps/ready" ]]; then
    TMPDIR=/dev/shm "$py" -m pip install --no-cache-dir --no-compile --target "$deps" --upgrade \
        --no-deps --only-binary=:all: transformers==4.48.1 peft==0.14.0 accelerate==1.3.0 \
        tokenizers==0.21.4 huggingface-hub==0.36.0 soxr==0.5.0.post1
    PYTHONPATH="$deps" "$py" -c 'import peft, accelerate, transformers, soundfile, soxr; assert transformers.__version__ == "4.48.1"'
    touch "$deps/ready"
fi
export PYTHONPATH="$deps"
exec "$py" -u ultravox_ifeval.py run --archives "${OMNI_ARCHIVES:-/workspace}"
