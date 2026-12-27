#!/usr/bin/env bash
# Run after the DIFFA composition jobs on the Kimi host.
set -euo pipefail
cd "$(dirname "$0")"
base="$PWD"
mix="$(dirname "$base")/diffa-mix"
results="$base/outputs/diffa-l18-pilot"
case "$#" in
    0) mode=start ;;
    1) mode="$1" ;;
    *) mode=invalid ;;
esac
case "$mode" in
    summary)
        if [[ -f "$results/run.log" ]]; then tail -6 "$results/run.log"; fi
        exec python3 -m v2.layer_pilot summary ;;
    start|worker|check) ;;
    *) echo 'Usage: bash setup_diffa_l18.sh [check|summary]' >&2; exit 2 ;;
esac
out="$mix/outputs/diffa-mix-1024"
py="$mix/.venv-diffa/bin/python"
src="$mix/external/DIFFA"
unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="${MIX_HF_HOME:-/dev/shm/diffa-mix-$UID}"
export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
export NLTK_DATA="$out/nltk:$base/outputs/omni-ifeval/nltk:$base/outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk:${NLTK_DATA:-}"
if [[ ! -x "$py" && -x "$base/.venv-diffa/bin/python" ]]; then
    py="$base/.venv-diffa/bin/python"
    if [[ -f "$base/external/DIFFA/DIFFA-2/src/modeling_DIFFA.py" ]]; then src="$base/external/DIFFA"; fi
fi
if [[ ! -x "$py" && -f "$out/diffa-packages/ready" ]]; then
    py="$base/.venv-omni/bin/python"
    export PYTHONPATH="$out/diffa-packages"
fi
export PYTHONPATH="$src/DIFFA-2${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -x "$py" || ! -f "$src/DIFFA-2/src/modeling_DIFFA.py" || ! -d "$out" ]]; then
    echo "Run on the Kimi host with the existing DIFFA mix environment." >&2
    exit 1
fi
if [[ -d "$src/.git" && $(git -C "$src" rev-parse HEAD) != 0a87594e110984fbaf00ebf5bfe5840c212e4438 ]]; then
    echo "Unexpected DIFFA revision" >&2
    exit 1
fi
mkdir -p "$results"
if [[ "$mode" == worker ]]; then
    # The background shell inherits the launch lock on fd 6.
    exec 9>"$out/launch.lock"
    flock 9
    exec "$py" -u -m v2.layer_pilot run
fi
exec 6>"$results/launch.lock"
flock -n 6 || { echo 'L18 check already running'; exit 0; }
"$py" -m v2.layer_pilot check
if [[ "$mode" == check ]]; then exit 0; fi
nohup bash setup_diffa_l18.sh worker </dev/null >>"$results/run.log" 2>&1 &
echo "Queued DIFFA L18 and L31, PID $!. Use bash setup_diffa_l18.sh summary"
