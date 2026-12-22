#!/usr/bin/env bash
# Detached follow-up to setup_qwen25_reverse.sh. Never interrupt the layer search.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD/outputs/qwen25-spoken-ifeval-1024-reverse-dev128"
action="${1:-start}"
script=qwen25_l20.py
job="steering at the frozen IFEval winner"
out="$PWD/outputs/qwen25-spoken-1024-terrified-winner"
natural="$PWD/outputs/qwen25-spoken-1024-natural-terrified"
case "$action" in
    refit|refit-check|refit-summary)
        script=qwen25_refit.py
        out="$PWD/outputs/qwen25-spoken-ifeval-1024-reverse-fit254" ;;
    layers|layers-check|layers-summary)
        script=qwen25_layers.py
        out="$base/neutral/exploratory-layers" ;;
    review|review-worker|review-summary|priority|priority-worker)
        job="held-out IFEval +1 and natural MathIF/PBIF" ;;
    natural|natural-check|natural-summary|natural-worker)
        script=qwen25_natural.py
        job="natural MathIF and PBIF only"
        out="$natural"
        action="${action#natural}"
        action="${action#-}"
        action="${action:-start}" ;;
esac
py="${QWEN25_PYTHON:-/venv/kimi-audio/bin/python}"
if [[ ! -x "$py" && -z "${QWEN25_PYTHON:-}" ]]; then py=.venv-omni/bin/python; fi
export NLTK_DATA="$base/nltk"
case "$action" in
    layers-summary|refit-summary)
        if [[ -f "$out/run.log" ]]; then tail -n 2 "$out/run.log"; fi
        exec "$py" -u "$script" "$action" ;;
    x2-summary)
        if [[ -f "$out/x2/run.log" ]]; then tail -n 2 "$out/x2/run.log"; fi
        exec .venv-diffa/bin/python -u "$script" x2-summary ;;
    review-summary)
        if [[ -f "$out/run.log" ]]; then tail -n 2 "$out/run.log"; fi
        .venv-diffa/bin/python -u "$script" summary ifeval
        exec bash setup_qwen25_l20.sh natural-summary ;;
    summary)
        if [[ -f "$out/run.log" ]]; then tail -n 2 "$out/run.log"; fi
        exec .venv-diffa/bin/python -u "$script" summary ;;
    check) exec python3 -u "$script" check ;;
    refit|refit-check|layers|layers-check|x2|x2-check|start|worker|review|review-worker|priority|priority-worker) ;;
    *) echo 'Usage: bash setup_qwen25_l20.sh start|check|summary|priority|review|review-summary|natural|natural-check|natural-summary|x2|x2-check|x2-summary|layers|layers-check|layers-summary|refit|refit-check|refit-summary'; exit 2 ;;
esac
[[ -x "$py" && -x .venv-diffa/bin/python && -f "$base/protocol.json" ]] || {
    echo 'Use the host with the active or completed Qwen2.5 sweep and .venv-diffa scorer.'; exit 1;
}
mkdir -p "$out"
if [[ "$action" == x2* || "$action" == layers* || "$action" == refit* ]]; then
    mode="${action%-check}"
    preflight="$mode-check"
    if [[ "$mode" == refit ]]; then
        job="refit 254, exploratory IFEval ×−1 on 254 across 28 layers"
        if [[ "$action" == refit ]]; then preflight=refit-prepare; fi
    elif [[ "$mode" == x2 ]]; then
        out="$out/x2"
        job="L08 ×−2 and ×+2"
    else
        job="exploratory IFEval ×−1 across 28 layers after ×±2"
    fi
    mkdir -p "$out"
    exec 9>"$out/worker.lock"
    flock -n 9 || { echo "Already queued or running. See $out/run.log"; exit 0; }
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
    export HF_HUB_CACHE="${QWEN25_CACHE:-/dev/shm/qwen25-omni-$UID/hub}" HF_HUB_DISABLE_XET=1
    export PYTHONPATH="$base/packages-v1"
    "$py" -u "$script" "$preflight"
    if [[ "$action" == "$mode" ]]; then
        nohup "$py" -u "$script" "$mode" </dev/null >>"$out/run.log" 2>&1 &
        echo "Qwen2.5 $job PID $! · $out/run.log"
    fi
    exit
fi
if [[ "$action" == priority ]]; then
    # Run the identity and input checks before handing off the GPU.
    exec 5>"$out/priority.lock"
    flock -n 5 || { echo "Priority run already active. See $out/run.log"; exit 0; }
    PYTHONPATH="$base/packages-v1" "$py" -u "$script" pause-reverse
    exec 9>"$out/worker.lock"
    flock -w 30 9 || { echo "Another follow-up holds $out/worker.lock. See $out/run.log"; exit 1; }
    nohup bash setup_qwen25_l20.sh priority-worker </dev/null >>"$out/run.log" 2>&1 &
    echo "Priority takeover PID $! · $job · $out/run.log"
    exit
fi
if [[ "$action" == start || "$action" == review ]]; then
    exec 9>"$out/worker.lock"
    flock -n 9 || { echo "Already queued or running. See $out/run.log"; exit 0; }
    worker=worker
    if [[ "$action" == review ]]; then
        worker=review-worker
    elif [[ "$script" == qwen25_natural.py ]]; then
        "$py" -u "$script" check
        worker=natural-worker
    fi
    nohup bash setup_qwen25_l20.sh "$worker" </dev/null >>"$out/run.log" 2>&1 &
    echo "Qwen2.5 $job queued after the reverse sweep. PID $! · $out/run.log"
    exit
fi
flock -n 9 || exit 1
exec 8>"$base/launch.lock"
exec 7>"$base/worker.lock"
if [[ "$action" == priority-worker ]]; then
    echo 'Taking over from the reverse sweep. Saved −1 answers retained.'
    # Let a previously queued natural-only worker observe the interrupted sweep and exit
    # before taking the sweep locks. Keep the natural slot through the entire takeover.
    mkdir -p "$natural"
    exec 6>"$natural/worker.lock"
    flock -w 60 6 || { echo 'Natural evaluation is already running. See its run.log.'; exit 1; }
    flock -w 60 8 && flock -w 60 7 || { echo 'Sweep lock still busy. Check lslocks.'; exit 1; }
else
    echo 'Waiting for the Qwen2.5 sweep and held-out scoring to finish.'
    flock 8
    flock 7
    [[ -f "$base/neutral/test/paired.json" ]] || {
        echo 'Sweep stopped before test scoring. Resume it and rerun this queue command.'; exit 1;
    }
fi
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export HF_HUB_CACHE="${QWEN25_CACHE:-/dev/shm/qwen25-omni-$UID/hub}" HF_HUB_DISABLE_XET=1
export PYTHONPATH="$base/packages-v1"
if [[ "$action" == review-worker || "$action" == priority-worker ]]; then
    if [[ "$action" == priority-worker && ! -s "$base/neutral/test/paired.json" ]]; then
        "$py" -u "$script" positive
    else
        "$py" -u "$script" run ifeval
    fi
    # A separately queued natural worker may be waiting for our sweep lock.
    # Never block on its worker lock while holding that lock.
    if [[ "$action" == review-worker ]]; then
        mkdir -p "$natural"
        exec 6>"$natural/worker.lock"
        flock -n 6 || { echo 'Natural evaluation already queued. Releasing sweep locks.'; exit 0; }
    fi
    if [[ -s "$natural/mathif/paired.json" && -s "$natural/pbif/paired.json" ]]; then
        echo 'Natural MathIF and PBIF already scored. Stopping for review.'
        exit 0
    fi
    echo "Starting natural MathIF and PBIF only. See $natural/run.log"
    exec "$py" -u qwen25_natural.py run >>"$natural/run.log" 2>&1
fi
exec "$py" -u "$script" run
