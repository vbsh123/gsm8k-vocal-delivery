#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs
log=outputs/diffa-flipped-natural-queue.log
py="${DIFFA_PYTHON:-.venv-diffa/bin/python}"
unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE
if [[ -z "${HF_HOME:-}" && -d /workspace/.hf_home/hub ]]; then export HF_HOME=/workspace/.hf_home; fi
if [[ -n "${HF_HOME:-}" ]]; then export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"; fi
export AZURE_SPEECH_KEY="${AZURE_SPEECH_KEY:-${SPEECH_KEY:-}}"
export AZURE_SPEECH_REGION="${AZURE_SPEECH_REGION:-${SPEECH_REGION:-}}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
queue=all
if [[ ${1:-} == ifeval-steer ]]; then
  shift
  queue=ifeval-steer
  log=outputs/diffa-ifeval-default-eval-then-steer.log
fi
case "${1:-start}" in
  start)
    args=(run)
    if [[ "$queue" == ifeval-steer ]]; then args=(ifeval-steer run); fi
    nohup bash flipped_natural.sh "${args[@]}" >> "$log" 2>&1 </dev/null &
    echo "Queue PID $! · $log" ;;
  log) exec tail -n 25 -F "$log" ;;
  summary)
    if [[ "$queue" == ifeval-steer ]]; then
      "$py" -u diffa_flipped_natural.py ifeval summary
      exec bash ifeval_default.sh steering summary
    fi
    if [[ -n "${2:-}" ]]; then exec "$py" -u diffa_flipped_natural.py "$2" summary; fi
    for task in ifeval mathif ifbench; do "$py" -u diffa_flipped_natural.py "$task" summary; done ;;
  run)
    exec 9>"${log%.log}.lock"
    flock -n 9 || { echo "Queue already running."; exit 0; }
    run_task() {
      case "$1" in
        ifeval)
          if [[ ! -x "${EMOTION_PYTHON:-.venv-emotion/bin/python}" && -z "${EMOTION_PYTHON:-}" ]]; then
            bash setup_emotion.sh || return 1
          fi ;;
        mathif)
          if ! "$py" -c 'import pylatexenc, sympy, nltk, langdetect, immutabledict, antlr4; from importlib.metadata import version; from packaging.version import Version; assert Version(nltk.__version__) >= Version("3.9.1"); assert version("antlr4-python3-runtime").startswith("4.11.")' 2>/dev/null; then
            "$py" -m pip install pylatexenc sympy 'nltk>=3.9.1' langdetect immutabledict 'antlr4-python3-runtime==4.11.1' || return 1
          fi ;;
        ifbench)
          if ! "$py" -c 'import absl, emoji, immutabledict, langdetect, nltk, syllapy' 2>/dev/null; then
            "$py" -m pip install absl-py emoji immutabledict langdetect nltk syllapy || return 1
          fi ;;
      esac
      "$py" -u diffa_flipped_natural.py "$1" run "${@:2}"
    }
    if [[ "$queue" == ifeval-steer ]]; then
      echo "Starting or joining default-rate DIFFA flipped IFEval."
      run_task ifeval --wait
      echo "Natural IFEval complete. Starting four-direction DIFFA steering."
      exec bash ifeval_default.sh steering run
    fi
    status=0
    for task in ifeval mathif ifbench; do
      echo "Starting flipped natural $task"
      run_task "$task" || { echo "Failed $task; continuing with the other tasks. See traceback above."; status=1; }
    done
    exit "$status" ;;
  *) echo "Usage: bash flipped_natural.sh [ifeval-steer] {start|log|summary [ifeval|mathif|ifbench]}" >&2; exit 2 ;;
esac
