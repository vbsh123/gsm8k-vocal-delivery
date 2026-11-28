#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model="${1:-}"
case "$model" in
  audio) label=mathif-spoken-inputs; python="${DIFFA_PYTHON:-.venv-diffa/bin/python}" ;;
  diffa) label=diffa-mathif-flipped; python="${DIFFA_PYTHON:-.venv-diffa/bin/python}" ;;
  prompt) exec "${DIFFA_PYTHON:-.venv-diffa/bin/python}" -u mathif_runs.py prompt "${2:-run}" ;;
  kimi) label=kimi-mathif-spoken; python="${KIMI_PYTHON:-/venv/kimi-audio/bin/python}" ;;
  *) echo 'Use bash mathif.sh {audio|diffa|kimi} {start|log|summary}, audio pack, or prompt [ID]' >&2; exit 2 ;;
esac
action="${2:-start}"
log="outputs/$label.log"
case "$action" in
  start) mkdir -p outputs; nohup bash mathif.sh "$model" run >> "$log" 2>&1 </dev/null & echo "PID $! · $log"; exit ;;
  log) exec tail -n 25 -F "$log" ;;
  run|summary|pack) ;;
  *) echo "Unknown action: $action" >&2; exit 2 ;;
esac
unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE
if [[ -z "${HF_HOME:-}" && -d /workspace/.hf_home/hub ]]; then export HF_HOME=/workspace/.hf_home; fi
if [[ -n "${HF_HOME:-}" ]]; then export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"; fi
if [[ "$model" == kimi && ! -x "$python" && -z "${KIMI_PYTHON:-}" ]]; then
  python="$(conda run -n kimi-audio python -c 'import sys; print(sys.executable)')"
fi
if [[ "$model" != audio && "$action" == run ]] && ! "$python" -c 'import pylatexenc, sympy, nltk, langdetect, immutabledict, antlr4; from importlib.metadata import version; from packaging.version import Version; assert Version(nltk.__version__) >= Version("3.9.1"); assert version("antlr4-python3-runtime").startswith("4.11.")' 2>/dev/null; then
  "$python" -m pip install pylatexenc sympy 'nltk>=3.9.1' langdetect immutabledict 'antlr4-python3-runtime==4.11.1'
fi
exec "$python" -u mathif_runs.py "$model" "$action"
