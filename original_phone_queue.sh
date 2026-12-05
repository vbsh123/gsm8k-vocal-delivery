#!/usr/bin/env bash
# On original DIFFA, yield the GPU to the two phoneme experiments.
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=$(pwd -P)
py=.venv-diffa/bin/python
out=outputs/diffa-phone-queue
old=outputs/diffa-terrified-carrier-centroid-x1
full=outputs/diffa-terrified-spoken-to-flipped/full-loreft
mkdir -p "$out"
if [[ ${1:-} != --worker ]]; then
    mode=${1:-both}
    case "$mode" in both|--pbif-only) ;; *) echo "Usage: bash $0 [--pbif-only]"; exit 2;; esac
    exec 9>"$out/queue.lock"
    if ! flock -n 9; then echo "Phone queue already active: $out/run.log"; exit 0; fi
    nohup bash "$0" --worker "$mode" >>"$out/run.log" 2>&1 </dev/null &
    echo "Phone queue PID $! · $out/run.log"
    exit 0
fi

mode=${2:-both}
if [[ "$mode" == --pbif-only && -s outputs/diffa-phone-loreft/pbif/scores-five-styles.json ]]; then
    echo "All 100 phone-LoReFT answers already scored. Current work can continue."
    exit 0
fi

leader() {
    local pid pg sid
    while read -r pid; do
        [[ $(readlink "/proc/$pid/cwd" || true) == "$root" ]] || continue
        read -r pg sid < <(ps -p "$pid" -o pgid=,sid=) || continue
        if [[ $pid != "$pg" || $pid != "$sid" ]]; then
            echo "Existing worker $pid has no private session. Leaving it untouched." >&2
            return 1
        fi
        echo "$pid"
    done < <(pgrep -f "$1" || true)
}

stop_worker() {
    local pid=$1
    [[ "$pid" =~ ^[0-9]+$ ]] || { echo "Ambiguous worker: $pid"; return 1; }
    if kill -TERM -- "-$pid" 2>/dev/null; then
        echo "Stopped prior GPU worker group $pid. Saved results are resumable."
    fi
}

"$py" -c 'import diffa_terrified_centroid as c; [c.controls(t) for t in ("ifeval","pbif")]'
restore_centroid=0
restore_full=0
restore() {
    if ((restore_centroid)); then
        "$py" diffa_terrified_centroid.py start 9>&-
        flock "$old/start.lock" true
    fi
    if ((restore_full)); then
        "$py" diffa_terrified_pilot.py start --full-loreft 9>&-
    fi
}
trap restore EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# The old handoff may launch full LoReFT when the centroid exits. Join it
# before looking for the full worker so it cannot take the GPU back later.
while :; do
    pid=$(leader '(^|[ /])diffa_terrified_centroid\.py run$')
    if [[ -n $pid ]]; then
        stop_worker "$pid"
        restore_centroid=1
        flock "$old/start.lock" true
    fi
    [[ -e $old/priority.lock ]] || break
    if flock -w 2 "$old/priority.lock" true; then break; fi
done
pid=$(leader '(^|[ /])diffa_terrified_pilot\.py run --full-loreft$')
if [[ -n $pid ]]; then
    stop_worker "$pid"
    restore_full=1
    flock "$full/start.lock" true
fi
# Join an already-started timing pilot if the user launched it directly.
if [[ "$mode" != --pbif-only ]]; then
    "$py" -u diffa_carrier_timing.py queue
fi
echo "Running or joining frozen LoReFT on PBIF: 20 requests per style, five styles."
"$py" -u diffa_phone_loreft.py queue pbif
