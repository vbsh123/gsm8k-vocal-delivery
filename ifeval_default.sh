#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE
if [[ -z "${HF_HOME:-}" && -d /workspace/.hf_home/hub ]]; then export HF_HOME=/workspace/.hf_home; fi
native="${KIMI_PYTHON:-/venv/kimi-audio/bin/python}"
py="${DIFFA_PYTHON:-.venv-diffa/bin/python}"
[[ -x "$py" ]] || py="$native"
case "${1:-}" in
  pack) exec "$py" -u ifeval_default_carriers.py pack ;;
  kimi|steering) task="$1" ;;
  *) echo 'Usage: bash ifeval_default.sh pack | {kimi|steering} {start|summary|log|prepare}'; exit 2 ;;
esac
mkdir -p outputs
log="outputs/ifeval-flipped-default-${task}.log"
action="${2:-start}"
case "$action" in
  start) nohup bash "$0" "$task" run >> "$log" 2>&1 </dev/null & echo "$task PID $! · $log"; exit ;;
  log) exec tail -n 25 -F "$log" ;;
  run|summary|prepare) ;;
  *) exit 2 ;;
esac
if [[ "$task" == steering ]]; then exec "$py" -u diffa_flipped_steering.py ifeval-default "$action"; fi
if [[ "$action" == run ]]; then
  "$py" -u ifeval_default_carriers.py prepare
  "$native" -u ifeval_default_carriers.py generate
  action=summary
fi
exec "$py" -u ifeval_default_carriers.py "$action"
