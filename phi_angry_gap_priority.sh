#!/usr/bin/env bash
# Give the chosen experiment priority, then resume the Phi jobs it displaced.
set -euo pipefail
# Noninteractive workers need a valid stdin even when started with a directory on fd 0.
exec 0< <(:)
cd "$(dirname "$0")"
py=.venv-diffa/bin/python
mode=${1:-angry-gap}
follow_subspace=0
paired_svd=0
if [[ "$mode" == paired-svd ]]; then
  paired_svd=1
  mode=semantic-subspace
fi
if [[ "$mode" == semantic-subspace ]]; then
  follow_subspace=1
  mode=semantic-replay
fi
case "$mode" in
  learned-semantic) script=diffa_learned_semantic.py; out=outputs/diffa-learned-semantic ;;
  semantic-replay) script=diffa_ifeval_semantic_replay.py; out=outputs/diffa-ifeval-semantic-first-decision ;;
  angry-gap) script=diffa_ifeval_angry_gap.py; out=outputs/diffa-ifeval-angry-gap ;;
  style-probe) script=diffa_angry_style_probe.py; out=outputs/diffa-angry-style-probe ;;
  overnight) script=diffa_style_probe_overnight.py; out=outputs/diffa-angry-style-probe-overnight ;;
  recovery) script=diffa_style_probe_recovery.py; out=outputs/diffa-angry-style-probe/angry-wins ;;
  neutral-semantic-swap) script=diffa_multiarith_neutral_semantic_swap.py; out=outputs/diffa-multiarith-angry-gap/neutral-angry-semantic-swap ;;
  sad-svd-geometry) script=diffa_sad_angry_svd_geometry.py; out=outputs/diffa-ifeval-angry-paired-svd/sad-neutral-geometry ;;
  neutral-svd) script=diffa_neutral_svd_recovery.py; out=outputs/diffa-ifeval-angry-paired-svd/neutral-semantic-swap-cohort ;;
  sad-svd) script=diffa_sad_svd_recovery.py; out=outputs/diffa-ifeval-angry-paired-svd/sad-angry-wins ;;
  matched-gap) script=diffa_style_probe_matched_gap.py; out=outputs/diffa-angry-style-probe/angry-wins/matched-gap ;;
  *) echo "Expected learned-semantic, paired-svd, semantic-subspace, semantic-replay, angry-gap, style-probe, overnight, recovery, matched-gap, neutral-semantic-swap, neutral-svd, sad-svd or sad-svd-geometry."; exit 2 ;;
esac
budget=outputs/v2/diffa-flipped-2048
semantic=outputs/diffa-ifeval-semantic-first-decision
mkdir -p "$out"
exec 9>"$out/priority.lock"
if ((follow_subspace)); then
  if ((paired_svd)); then
    "$py" diffa_angry_paired_svd.py prepare
    echo "Paired SVD prepared. Waiting for any existing Phi priority run."
  else
    "$py" diffa_angry_subspace.py prepare
  fi
  flock 9
  if ((paired_svd)) && [[ -s outputs/diffa-ifeval-angry-paired-svd/complete.json ]]; then
    "$py" diffa_angry_paired_svd.py summary; exit 0
  fi
  if ((!paired_svd)) && [[ -s outputs/diffa-ifeval-angry-subspace/complete.json ]]; then
    "$py" diffa_angry_subspace.py summary; exit 0
  fi
else
  flock -n 9 || { echo "Pilot priority launcher already active."; exit 0; }
fi

# Match a Python entry point from this checkout, including absolute interpreter paths.
worker() {
  local pattern=$1 pid
  while read -r pid; do
    if [[ "$(readlink "/proc/$pid/cwd" || true)" == "$PWD" ]]; then
      echo "$pid"
    fi
  done < <(pgrep -f "^([^ ]*/)?python(3([.][0-9]+)?)? (-u )?$pattern$" || true)
}
pilot="([^ ]*/)?${script%.py}[.]py run"
queue='-m v2[.]flipped_budget phi run'
replay='([^ ]*/)?diffa_ifeval_semantic_replay[.]py run'

queue_pid=$(worker "$queue")
semantic_pid=$(worker "$replay")
pilot_pid=$(worker "$pilot")
for pid in "$queue_pid" "$semantic_pid" "$pilot_pid"; do
  [[ -z "$pid" || "$pid" =~ ^[0-9]+$ ]] || { echo "Multiple matching workers; inspect processes."; exit 1; }
done
if [[ -n "$queue_pid" ]]; then
  # The normal 'phi start' launcher owns a separate session and process group.
  pgid=$(ps -o pgid= -p "$queue_pid" | tr -d ' ')
  [[ "$pgid" == "$queue_pid" ]] || { echo "Phi queue lacks its own process group; inspect PID $queue_pid."; exit 1; }
fi
if [[ -z "$pilot_pid" ]]; then
  if [[ ( "$mode" == learned-semantic || "$mode" == recovery || "$mode" == matched-gap || "$mode" == sad-svd || "$mode" == sad-svd-geometry || "$mode" == neutral-svd || "$mode" == neutral-semantic-swap ) && -s "$out/complete.json" ]]; then "$py" "$script" summary; exit 0; fi
  if [[ "$mode" != semantic-replay ]]; then "$py" "$script" prepare; fi
  shopt -s nullglob
  saved=("$out"/answers/*.json)
  if [[ "$mode" == semantic-replay && $follow_subspace == 0 && ${#saved[@]} == 64 ]]; then "$py" "$script" summary; exit 0; fi
  if [[ "$mode" == angry-gap && ${#saved[@]} == 30 ]]; then exit 0; fi
  if [[ "$mode" == overnight && -s outputs/diffa-angry-style-probe/steering/complete.json ]]; then "$py" "$script" summary; exit 0; fi
  if [[ "$mode" == style-probe && -s "$out/summary.json" ]]; then "$py" "$script" summary; exit 0; fi
fi

paused_queue=0
paused_semantic=0
resume() {
  if ((paused_queue)); then
    echo "Resuming the 2048-token MathIF/IFBench queue."
    "$py" -u -m v2.flipped_budget phi start 9>&-
  fi
  if ((paused_semantic)); then
    echo "Resuming the semantic replay."
    nohup "$py" -u diffa_ifeval_semantic_replay.py run 9>&- >> outputs/diffa-ifeval-semantic-replay.log 2>&1 < /dev/null &
  fi
}
trap resume EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
# Pausing via SIGSTOP would retain GPU memory and the shared lock.
if [[ "$mode" != semantic-replay && -n "$semantic_pid" ]] && kill -TERM "$semantic_pid"; then
  paused_semantic=1
  echo "Paused semantic replay PID $semantic_pid."
  flock "$semantic/.lock" true
fi
if [[ -n "$queue_pid" ]] && kill -TERM -- "-$queue_pid"; then
  paused_queue=1
  echo "Paused Phi queue process group $queue_pid."
  flock "$budget/phi.start.lock" true
fi
if [[ -n "$pilot_pid" ]]; then
  echo "Waiting for the already-started pilot PID $pilot_pid."
  while kill -0 "$pilot_pid" 2>/dev/null; do
    [[ "$(ps -o stat= -p "$pilot_pid" || true)" != Z* ]] || break
    sleep 2
  done
fi
run_log="$out.log"
if [[ "$mode" == learned-semantic || "$mode" == recovery || "$mode" == matched-gap || "$mode" == sad-svd || "$mode" == sad-svd-geometry || "$mode" == neutral-svd || "$mode" == neutral-semantic-swap ]]; then run_log="$out/run.log"; fi
if [[ "$mode" == semantic-replay ]]; then
  shopt -s nullglob
  saved=("$out"/answers/*.json)
  if (( ${#saved[@]} < 64 )); then
    "$py" -u "$script" run >>outputs/diffa-ifeval-semantic-replay.log 2>&1
  fi
else
  "$py" -u "$script" run >> "$run_log" 2>&1
fi
"$py" "$script" summary
if ((follow_subspace)); then
  echo "Starting DIFFA angry subspace fit and adaptive neutral/sad steering."
  if [[ ! -s outputs/diffa-ifeval-angry-subspace/complete.json ]]; then "$py" -u diffa_angry_subspace.py run; fi
fi
if ((paired_svd)); then
  echo "Starting paired angry-neutral SVD, centroid checks and adaptive steering."
  "$py" -u diffa_angry_paired_svd.py run
fi
