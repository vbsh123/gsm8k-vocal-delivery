#!/usr/bin/env bash
# Phi only: probe the completed connector swap, then resume the existing 2048-token queue.
set -eu
cd "$(dirname "$0")"
py=.venv-diffa/bin/python
logs=outputs/v2/diffa-flipped-2048
mkdir -p "$logs"
exec 9>"$logs/first-decision-then-phi.lock"
flock -n 9 || { echo "Overnight launcher already running."; exit 0; }
echo "Starting spoken IFEval first-decision diagnostic."
if "$py" -u diffa_ifeval_first_decision.py run >> outputs/diffa-ifeval-first-decision.log 2>&1; then
  echo "Diagnostic finished."
else
  echo "Diagnostic exited with status $?. See outputs/diffa-ifeval-first-decision.log. Continuing to the benchmark queue." >&2
fi
# The older job normally remains in place. If only its backup remains, recover missing
# answer JSONs. The v2 generator checks each against the frozen plan and WAV hashes.
archive=/workspace/phi-2048-resume.tar.gz
if [[ -s "$archive" ]]; then
  tar -xzf "$archive" -C "$logs" --skip-old-files --wildcards 'mathif/natural/answers/*.json'
fi
echo "Resuming Phi MathIF then IFBench at 2048 tokens."
exec "$py" -u -m v2.flipped_budget phi start
