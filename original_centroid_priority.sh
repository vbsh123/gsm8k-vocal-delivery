#!/usr/bin/env bash
# Give the carrier-centroid pilot priority on original DIFFA, then resume full LoReFT.
set -euo pipefail
cd -- "$(dirname -- "$0")"
py=.venv-diffa/bin/python
out=outputs/diffa-terrified-carrier-centroid-x1
full=outputs/diffa-terrified-spoken-to-flipped/full-loreft
mkdir -p "$out"
if [[ ${1:-} != --worker ]]; then
    exec 9>"$out/priority.lock"
    if ! flock -n 9; then echo "Centroid priority handoff already active."; exit 0; fi
    nohup bash "$0" --worker >>"$out/priority.log" 2>&1 </dev/null &
    echo "Priority handoff PID $! · $out/priority.log"
    exit 0
fi

complete() {
    local task
    for task in pbif ifeval mathif ifbench; do
        [[ -s "$out/$task/scores.json" ]] || return 1
    done
}
if complete; then echo "Centroid pilot already finished."; exit 0; fi

# Verify controls before interrupting GPU work. Validate a resumed pilot in its own worker.
"$py" -c 'import diffa_terrified_centroid as c; [c.controls(t) for t in c.pilot.TASKS]' 9>&-
root=$(pwd -P)
leader=
while read -r pid; do
    [[ $(readlink "/proc/$pid/cwd" || true) == "$root" ]] || continue
    read -r pgid sid < <(ps -p "$pid" -o pgid=,sid=) || continue
    if [[ $pgid != "$pid" || $sid != "$pid" || -n $leader ]]; then
        echo "Full LoReFT has no unique private session in this checkout. Handoff stopped."
        exit 1
    fi
    leader=$pid
done < <(pgrep -f '(^|[ /])diffa_terrified_pilot\.py run --full-loreft$' || true)

resume=0
restore() {
    if ((resume)); then
        # 'start' uses a nonblocking singleton lock, so first wait for the old session to exit.
        flock "$full/start.lock" true
        echo "Resuming full LoReFT from saved answers."
        "$py" diffa_terrified_pilot.py start --full-loreft 9>&-
    fi
}
trap restore EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
if [[ -n $leader ]]; then
    if kill -TERM -- "-$leader"; then
        resume=1
        echo "Paused full LoReFT process group $leader."
        flock "$full/worker.lock" true
    fi
fi
"$py" diffa_terrified_centroid.py start 9>&-
echo "Waiting for centroid pilot. Generation log: $out/run.log"
flock "$out/start.lock" true
flock "$out/worker.lock" true
if ! complete; then
    echo "Centroid pilot exited before all four score files were saved. See $out/run.log"
    exit 1
fi
echo "Centroid pilot complete."
