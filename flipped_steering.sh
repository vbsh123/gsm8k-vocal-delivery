#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
task="${1:-}"
if [[ "$task" == strength-transfer ]]; then
  log=outputs/diffa-mathif-strength-transfer.log
  action="${2:-start}"
  case "$action" in
    start) nohup bash "$0" "$task" run >> "$log" 2>&1 </dev/null & echo "Phi sweep PID $! · $log"; exit ;;
    log) exec tail -n 25 -F "$log" ;;
    run)
      exec 8>outputs/diffa-mathif-strength-transfer.lock
      flock -n 8 || { echo 'Sweep already queued.'; exit 0; }
      echo 'Waiting for the current added-emotion queue.'
      exec 9>outputs/diffa-mathif-ifbench-emotions-queue.lock
      flock 9
      # The fitting-half replay can also be launched directly.
      if [[ -d outputs/diffa-ifbench-flipped-added-emotions-x1 ]]; then
        flock outputs/diffa-ifbench-flipped-added-emotions-x1/run.lock true
      fi
      bash "$0" ifbench-emotions run
      flock -u 9 ;;
    prepare|summary) ;;
    *) exit 2 ;;
  esac
  unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE
  export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
  export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
  exec "${DIFFA_PYTHON:-.venv-diffa/bin/python}" -u diffa_mathif_strength_transfer.py "$action"
fi
script=diffa_flipped_steering.py
suffix=emotion-x1
case "$task" in
  ifeval|pbif) ;;
  mathif-emotions|ifbench-emotions|mathif-ifbench-emotions) script=diffa_task_steering.py; suffix=added-emotions-x1 ;;
  mathif|ifbench|pbif-mathif|mathif-ifbench) script=diffa_task_steering.py; suffix=angry-x1 ;;
  *) echo "Usage: bash flipped_steering.sh {ifeval|pbif|mathif|ifbench|pbif-mathif|mathif-ifbench|mathif-emotions|ifbench-emotions|mathif-ifbench-emotions} {start|run|summary|log|prepare|overlap|fit-summary}"; exit 2 ;;
esac
mkdir -p outputs
log="outputs/diffa-${task%-emotions}-flipped-${suffix}.log"
case "${2:-start}" in
  start) nohup bash "$0" "$task" run >> "$log" 2>&1 </dev/null & echo "$task PID $! · $log"; exit ;;
  log) exec tail -n 25 -F "$log" ;;
  overlap) [[ "$task" == ifeval ]] || { echo "Use ifeval overlap"; exit 2; } ;;
  fit-summary) [[ "$task" == *-emotions ]] || exit 2 ;;
  run|prepare|summary) ;;
  *) exit 2 ;;
esac
if [[ "$task" == mathif-ifbench || "$task" == mathif-ifbench-emotions ]]; then
  action="$2"
  if [[ "$action" == run ]]; then
    exec 9>"outputs/diffa-${task}-queue.lock"
    flock -n 9 || { echo "MathIF → IFBench queue already running."; exit 0; }
  fi
  status=0
  for next in mathif ifbench; do
    echo "DIFFA flipped $next · $action"
    bash "$0" "${next}${task#mathif-ifbench}" "$action" || status=$?
  done
  exit "$status"
fi
unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
exec "${DIFFA_PYTHON:-.venv-diffa/bin/python}" -u "$script" "$task" "$2"
