#!/usr/bin/env bash
# Use the existing Qwen3 machine. Native Python packages need executable disk space.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/dev/shm/voxtral-mini HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
export HF_HUB_CACHE="$HF_HOME/hub" NLTK_DATA="$PWD/outputs/omni-ifeval/nltk"
out="$PWD/outputs/voxtral-mini-3b-dev64"
py=.venv-omni/bin/python
deps="$out/packages-v1"
qwen="$PWD/outputs/qwen3-omni-ifeval-1024/packages-v1"
export PYTHONPATH="$deps:$qwen"
action="${1:-start}"
mkdir -p "$out"
[[ -x "$py" ]] || { echo 'Use the Qwen3 machine with .venv-omni.'; exit 1; }
extra="$out/spoken-followup"
case "$action" in
    steer|steer-check|steer-summary|pbif|pbif-check|pbif-summary)
        [[ -f "$deps/ready" && -f "$out/protocol.json" ]] || { echo 'Use the existing Voxtral screen machine.'; exit 1; }
        sweep="$out/written-reverse-dev128"
        script=voxtral_reverse.py
        label=IFEval
        if [[ "$action" == pbif* ]]; then
            if [[ "$action" != pbif-summary && ! -s "$sweep/selection.json" ]]; then
                echo "No frozen IFEval winner yet. Check bash setup_voxtral_screen.sh steer-summary"; exit 1
            fi
            script=voxtral_pbif_reverse.py
            label=PBIF
            sweep="$sweep/pbif"
        fi
        mkdir -p "$sweep"
        if [[ "$action" == steer || "$action" == pbif ]]; then
            exec 9>"$sweep/launch.lock"
            flock -n 9 || { echo "Voxtral sweep already queued. See $sweep/run.log"; exit 0; }
            nohup "$py" -u "$script" run </dev/null >>"$sweep/run.log" 2>&1 &
            echo "Written $label reverse sweep PID $! · $sweep/run.log"
            exit
        fi
        if [[ "$action" == *-summary && -f "$sweep/run.log" ]]; then tail -n 3 "$sweep/run.log"; fi
        exec "$py" -u "$script" "${action#*-}" ;;
    spoken|spoken-check|spoken-summary|spoken-examples)
        [[ -f "$deps/ready" && -f "$out/protocol.json" ]] || { echo 'Use the existing Voxtral screen machine.'; exit 1; }
        mkdir -p "$extra"
        if [[ "$action" == spoken || "$action" == spoken-check ]]; then
            exec 9>"$extra/launch.lock"
            flock -n 9 || { echo "Spoken follow-up already active. See $extra/run.log"; exit 0; }
        fi
        if [[ "$action" == spoken ]]; then
            nohup "$py" -u voxtral_screen.py spoken </dev/null >>"$extra/run.log" 2>&1 &
            echo "Spoken follow-up PID $! · $extra/run.log"
            exit
        fi
        if [[ -f "$extra/run.log" ]]; then tail -n 3 "$extra/run.log"; fi
        exec "$py" -u voxtral_screen.py "$action" ;;
    summary|examples)
        if [[ -f "$out/run.log" ]]; then tail -n 3 "$out/run.log"; fi
        if [[ ! -f "$deps/ready" ]]; then echo "Check setup in $out/run.log"; exit 1; fi
        exec "$py" -u voxtral_screen.py "$action" ;;
    start|check|run)
        exec 9>"$out/launch.lock"
        flock -n 9 || { echo "Voxtral already queued. See $out/run.log"; exit 1; }
        if [[ "$action" == start ]]; then
            nohup bash "$PWD/setup_voxtral_screen.sh" worker </dev/null >>"$out/run.log" 2>&1 &
            echo "Voxtral PID $! · $out/run.log"
            exit
        fi ;;
    worker) flock -n 9 || exit 1; action=run ;;
    *) echo 'Usage: bash setup_voxtral_screen.sh start|check|run|summary|examples|spoken|spoken-check|spoken-summary|spoken-examples|steer|steer-check|steer-summary|pbif|pbif-check|pbif-summary'; exit 2 ;;
esac
df -h . /dev/shm
if [[ ! -f "$deps/ready" ]]; then
    # Reuse the Qwen3 Transformers installation read-only. Keep additions isolated.
    extras=()
    if [[ ! -d "$qwen/transformers" ]]; then
        extras=(transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.0)
    fi
    TMPDIR=/dev/shm "$py" -m pip install --no-cache-dir --no-compile --target "$deps" --upgrade \
        --only-binary=:all: mistral-common==1.8.5 pydantic-extra-types==2.10.6 \
        numpy==1.26.4 pillow==11.3.0 soxr==0.5.0.post1 soundfile==0.13.1 "${extras[@]}"
    "$py" -m pip install --no-cache-dir --no-compile --target "$deps" --upgrade --no-deps \
        pylatexenc==2.10 antlr4-python3-runtime==4.11.1
    "$py" -c 'import transformers, accelerate, pylatexenc, antlr4; from transformers import VoxtralProcessor, VoxtralForConditionalGeneration; assert transformers.__version__ == "4.57.6"'
    touch "$deps/ready"
fi
if [[ "$action" == run ]]; then
    nvidia-smi --query-gpu=name,memory.free --format=csv
fi
exec "$py" -u voxtral_screen.py "$action"
