#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
task="${1:-}"
case "$task" in ifeval|pbif) ;; *) echo "Usage: bash flipped_steering.sh {ifeval|pbif} {start|run|summary|log|prepare}"; exit 2 ;; esac
mkdir -p outputs
log="outputs/diffa-${task}-flipped-emotion-x1.log"
case "${2:-start}" in
  start) nohup bash "$0" "$task" run >> "$log" 2>&1 </dev/null & echo "$task PID $! · $log"; exit ;;
  log) exec tail -n 25 -F "$log" ;;
  run|prepare|summary) ;;
  *) exit 2 ;;
esac
unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
exec "${DIFFA_PYTHON:-.venv-diffa/bin/python}" -u diffa_flipped_steering.py "$task" "$2"
