#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE
if [[ -z "${HF_HOME:-}" && -d /workspace/.hf_home/hub ]]; then export HF_HOME=/workspace/.hf_home; fi
if [[ -n "${HF_HOME:-}" ]]; then export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"; fi
native="${KIMI_PYTHON:-/venv/kimi-audio/bin/python}"
if [[ ! -x "$native" ]] && command -v conda >/dev/null; then
  native="$(conda run -n kimi-audio python -c 'import sys; print(sys.executable)')"
fi
scorer="${DIFFA_PYTHON:-.venv-diffa/bin/python}"
if [[ ! -x "$scorer" ]]; then scorer="$native"; fi
script_args=()
case "${1:-}" in
  both)
    if [[ "${2:-start}" == summary ]]; then
      exec "$scorer" -u kimi_ifeval_audio_heldout.py brief
    fi
    if [[ "${2:-start}" == full-summary ]]; then
      status=0
      echo 'Spoken IFEval → PBIF · answer steering transfer'
      bash "$0" transfer summary || status=$?
      echo 'Spoken IFEval · held-out answer steering'
      bash "$0" answer summary || status=$?
      echo 'Spoken IFEval · audio-token steering'
      bash "$0" audio summary || status=$?
      echo 'Spoken IFEval · held-out L6 audio steering'
      bash "$0" audio-heldout summary || status=$?
      exit "$status"
    fi
    bash "$0" answer "${2:-start}"
    bash "$0" audio "${2:-start}"
    exit ;;
  pbif-head-window) script=kimi_pbif_head_window.py; log=outputs/kimi-pbif-L09-H25-window.log ;;
  pbif-adaptive) script=kimi_pbif_adaptive.py; log=outputs/kimi-pbif-adaptive-audio.log ;;
  pbif-heads-trio)
    script=kimi_pbif_joint_heads.py
    log=outputs/kimi-pbif-joint-three-x1.log ;;
  pbif-all-heads|pbif-all-heads-x1)
    script=kimi_pbif_all_heads.py
    log=outputs/kimi-pbif-all-heads-recovery-x1.log
    case "${2:-start}" in
      triples) shift 2; exec "$scorer" -u -m archive.experiments.kimi_head_overlap --triples "$@" ;;
      partnerships) shift 2; exec "$scorer" -u -m archive.experiments.kimi_head_overlap --partnerships "$@" ;;
      overlap) shift 2; exec "$scorer" -u -m archive.experiments.kimi_head_overlap "$@" ;;
      run) export KIMI_HEAD_SCORER="$scorer"; exec "$native" -u "$script" run ;;
      stop) pkill -TERM -f '[k]imi_pbif_all_heads\.py run$' || echo 'No PBIF sweep worker found.'; exit ;;
    esac ;;
  divergence) script=kimi_ifeval_divergence.py; log=outputs/kimi-spoken-ifeval-first-divergence.log ;;
  prefill) script=kimi_ifeval_prefill.py; log=outputs/kimi-spoken-ifeval-first-L27-audio-L0.log ;;
  answer-timing)
    script=kimi_ifeval_answer_heldout.py
    log=outputs/kimi-spoken-ifeval-answer-L27-timing.log
    case "${2:-start}" in
      run)
        for schedule in first every-third; do
          "$native" -u "$script" run --layer 27 --schedule "$schedule"
        done
        exec bash "$0" answer-timing summary ;;
      summary)
        for schedule in first every-third; do
          "$scorer" -u "$script" summary --layer 27 --schedule "$schedule" --brief
        done
        exit ;;
    esac ;;
  answer-strengths)
    script=kimi_ifeval_answer_heldout.py
    log=outputs/kimi-spoken-ifeval-answer-L27-strengths.log
    case "${2:-start}" in
      run)
        for strength in 0.5 1.5; do
          "$native" -u "$script" run --layer 27 --strength "$strength"
        done
        exec bash "$0" answer-strengths summary ;;
      summary)
        for strength in 0.5 1 1.5; do
          "$scorer" -u "$script" summary --layer 27 --strength "$strength" --brief
        done
        exit ;;
    esac ;;
  answer) script=kimi_ifeval_answer_heldout.py; log=outputs/kimi-spoken-ifeval-answer-heldout-x1.log ;;
  pbif-heads-alignment) script=kimi_pbif_head_alignment.py; log=outputs/kimi-pbif-head-alignment.log ;;
  pbif-heads-tied)
    script=kimi_pbif_heads.py
    log=outputs/kimi-pbif-spoken-tied-heads.log
    case "${2:-start}" in
      run)
        mkdir -p outputs
        exec 7>outputs/kimi-pbif-spoken-tied-heads.lock
        flock -n 7 || { echo 'Tied-head run already queued.'; exit 0; }
        echo 'Waiting for the individual and eight-head checks to finish.'
        exec 8>outputs/kimi-pbif-spoken-head-checks.lock
        flock 8
        "$native" -u "$script" heldout-tied
        exec "$scorer" -u "$script" tied-summary ;;
      summary) exec "$scorer" -u "$script" tied-summary ;;
      start|log) ;;
      *) exit 2 ;;
    esac ;;
  pbif-heads-checks)
    script=kimi_pbif_heads.py
    log=outputs/kimi-pbif-spoken-head-checks.log
    case "${2:-start}" in
      run)
        mkdir -p outputs
        exec 7>outputs/kimi-pbif-spoken-head-checks.lock
        flock -n 7 || { echo 'Head checks already queued.'; exit 0; }
        echo 'Waiting for earlier PBIF head runs.'
        exec 8>outputs/kimi-pbif-spoken-head-timing-comparison.lock
        flock 8
        for stem in kimi-pbif-spoken-angry-heads-whole-answer kimi-pbif-spoken-angry-heads; do
          exec 9>"outputs/$stem-queue.lock"
          flock 9
        done
        "$native" -u "$script" individual
        "$native" -u "$script" heldout-first
        exec "$scorer" -u "$script" checks-summary ;;
      summary) exec "$scorer" -u "$script" checks-summary ;;
      start|log) ;;
      *) exit 2 ;;
    esac ;;
  pbif-heads-compare)
    log=outputs/kimi-pbif-spoken-head-timing-comparison.log
    case "${2:-start}" in
      run)
        mkdir -p outputs
        exec 8>outputs/kimi-pbif-spoken-head-timing-comparison.lock
        flock -n 8 || { echo 'Head timing comparison already queued.'; exit 0; }
        for mode in pbif-heads pbif-heads-whole; do
          echo "$mode"
          bash "$0" "$mode" resume
        done
        exit ;;
      summary)
        for mode in pbif-heads pbif-heads-whole; do
          echo "$mode"
          bash "$0" "$mode" summary
        done
        exit ;;
      start|log) ;;
      *) exit 2 ;;
    esac ;;
  pbif-heads|pbif-heads-whole)
    script=kimi_pbif_heads.py
    stem=outputs/kimi-pbif-spoken-angry-heads
    if [[ "$1" == pbif-heads-whole ]]; then
      stem+=-whole-answer
      script_args=(--whole-answer)
    fi
    log="$stem.log"
    case "${2:-start}" in
      run|screen|resume)
        mkdir -p outputs
        exec 9>"$stem-queue.lock"
        if [[ "$2" == resume ]]; then
          flock 9
        else
          flock -n 9 || { echo 'PBIF head experiment already running.'; exit 0; }
        fi
        "$native" -u "$script" capture "${script_args[@]}"
        "$scorer" -u "$script" select "${script_args[@]}"
        if [[ "$2" == screen ]]; then exit; fi
        "$native" -u "$script" validation "${script_args[@]}"
        "$scorer" -u "$script" choose "${script_args[@]}"
        "$native" -u "$script" heldout "${script_args[@]}"
        if [[ "$1" == pbif-heads-whole ]]; then
          "$native" -u "$script" heldout-first "${script_args[@]}"
        fi
        exec "$scorer" -u "$script" summary "${script_args[@]}" ;;
      screen-start)
        mkdir -p outputs
        nohup bash "$0" "$1" screen >> "$log" 2>&1 </dev/null &
        echo "$1 screen PID $! · $log"; exit ;;
    esac ;;
  pbif-fit) script=kimi_pbif_spoken_steering.py; log=outputs/kimi-pbif-spoken-angry-answer-x1.log ;;
  transfer) script=kimi_pbif_answer_transfer.py; log=outputs/kimi-pbif-spoken-ifeval-answer-x1.log ;;
  answer-regressions) script=kimi_ifeval_answer_regressions.py; log=outputs/kimi-spoken-ifeval-answer-regressions.log ;;
  regressions) script=kimi_ifeval_audio_regressions.py; log=outputs/kimi-spoken-ifeval-audio-regressions.log ;;
  audio-variants) script=kimi_ifeval_audio_variants.py; log=outputs/kimi-spoken-ifeval-audio-variants.log
    if [[ "${2:-start}" == overlap ]]; then exec "$scorer" -u "$script" overlap; fi ;;
  audio-heldout) script=kimi_ifeval_audio_heldout.py; log=outputs/kimi-spoken-ifeval-audio-heldout-L6-x1.log ;;
  audio) script=kimi_ifeval_audio_sweep.py; log=outputs/kimi-spoken-ifeval-audio-recovery-layers.log ;;
  *) echo "Usage: bash $0 {both|pbif-head-window|pbif-adaptive|pbif-heads-trio|pbif-all-heads-x1|pbif-all-heads|divergence|prefill|answer|answer-strengths|answer-timing|audio|audio-heldout|audio-variants|regressions|answer-regressions|transfer|pbif-fit|pbif-heads|pbif-heads-whole|pbif-heads-compare|pbif-heads-alignment|pbif-heads-checks|pbif-heads-tied} {start|summary|log}"; exit 2 ;;
esac
case "${2:-start}" in
  start)
    mkdir -p outputs
    nohup bash "$0" "$1" run >> "$log" 2>&1 < /dev/null &
    echo "$1 PID $! · $log" ;;
  prepare)
    [[ "$1" == regressions || "$1" == answer-regressions || "$1" == pbif-fit || "$1" == pbif-heads || "$1" == pbif-heads-whole ]] || exit 2
    exec "$scorer" -u "$script" prepare "${script_args[@]}" ;;
  run)
    if [[ "$1" == audio-variants ]]; then "$scorer" -u "$script" overlap; fi
    if [[ "$1" == regressions || "$1" == answer-regressions ]]; then "$scorer" -u "$script" prepare; fi
    "$native" -u "$script" run
    exec "$scorer" -u "$script" summary ;;
  summary) exec "$scorer" -u "$script" summary "${script_args[@]}" ;;
  log) exec tail -n 20 -F "$log" ;;
  *) exit 2 ;;
esac
