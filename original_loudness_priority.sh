#!/usr/bin/env bash
# Run the loudness pilot on original DIFFA, then restart only displaced queues.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-diffa/bin/python
base=outputs/v2
budget=$base/diffa-flipped-2048
heldout=$base/diffa-flipped-heldout-natural-1024
out=$base/diffa-ifeval-loudness-swap
mkdir -p "$out"
exec 9>"$out/priority.lock"
flock -n 9 || { echo "Loudness priority launcher already active."; exit 0; }

worker() {
  local pid found=''
  while read -r pid; do
    [[ "$(readlink "/proc/$pid/cwd" || true)" == "$PWD" ]] || continue
    if [[ -n "$found" ]]; then echo "Multiple matching workers: $found $pid" >&2; return 1; fi
    found=$pid
  done < <(pgrep -f "^([^ ]*/)?python(3([.][0-9]+)?)? (-u )?$1$" || true)
  echo "$found"
}

pilot=$(worker '([^ ]*/)?diffa_ifeval_loudness[.]py run')
if [[ -z "$pilot" ]]; then
  "$py" diffa_ifeval_loudness.py prepare
fi
shopt -s nullglob
answers=("$out"/natural/answers/*.json)
if (( ${#answers[@]} == 200 )); then
  "$py" diffa_ifeval_loudness.py summary
  exit 0
fi

original_pid=$(worker '-m v2[.]flipped_budget original run')
heldout_pid=$(worker '-m v2[.]flipped_heldout run')
for pid in "$original_pid" "$heldout_pid"; do
  [[ -z "$pid" ]] && continue
  [[ "$(ps -o pgid= -p "$pid" | tr -d ' ')" == "$pid" ]] || {
    echo "Queue PID $pid does not own its process group. Check before preempting."; exit 1;
  }
done

paused_original=0
paused_heldout=0
resume() {
  if ((paused_original)); then
    echo "Resuming original 2048 IFEval/PBIF from saved responses."
    if "$py" -m v2.flipped_budget original start 9>&- && ((paused_heldout)); then
      # The held-out queue waits on original.lock. Let the budget worker acquire it first.
      while flock -n "$budget/original.lock" true && ! flock -n "$budget/original.start.lock" true; do
        sleep 1
      done
    fi
  fi
  if ((paused_heldout)); then
    echo "Resuming the original held-out 1024 queue."
    "$py" -m v2.flipped_heldout start 9>&-
  fi
}
trap resume EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Stop the waiter before the owner so it cannot acquire the GPU in between.
if [[ -n "$heldout_pid" ]] && kill -TERM -- "-$heldout_pid"; then
  paused_heldout=1
  flock "$heldout/queue.lock" true
  echo "Paused original held-out queue $heldout_pid."
fi
if [[ -n "$original_pid" ]] && kill -TERM -- "-$original_pid"; then
  paused_original=1
  flock "$budget/original.start.lock" true
  echo "Paused original 2048 queue $original_pid."
fi
if [[ -n "$pilot" ]]; then
  echo "Giving the existing loudness pilot PID $pilot priority."
  while [[ -n "$(worker '([^ ]*/)?diffa_ifeval_loudness[.]py run')" ]]; do sleep 2; done
fi
# Resume any missing answers, including after an earlier pilot exited partway.
"$py" -u diffa_ifeval_loudness.py run >> "$base/ifeval-loudness-swap.log" 2>&1
