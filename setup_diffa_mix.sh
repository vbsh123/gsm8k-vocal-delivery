#!/usr/bin/env bash
# On the original DIFFA machine, pack once. Elsewhere extract the resulting ZIP in its own directory.
set -euo pipefail
cd "$(dirname "$0")"
out="$PWD/outputs/diffa-mix-1024"
mkdir -p "$out"
action=${1:-plan}
if (($#)); then shift; fi
unset PYTHONPATH PYTHONHOME HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_DISABLE_XET=1
# Keep the portable copy separate from the Ultravox checkout and use the
# same queue lock as the original one-line launcher.
base=/workspace/gsm8k-vocal-delivery
portable="$(dirname "$PWD")/diffa-mix"
portable_out="$portable/outputs/diffa-mix-1024"
case "$action" in
    paper-diffa|paper-kimi|paper-vox)
        role="${action#paper-}"
        python3 -m v2.split_reasoning check "$role"
        paper="$PWD/outputs/diffa-paper-followup"
        mkdir -p "$paper"
        exec 8>"$paper/split.lock"
        flock -n 8 || { echo "Already queued. See $paper/split.log"; exit 1; }
        nohup bash "$PWD/setup_diffa_mix.sh" "$action-worker" </dev/null >>"$paper/split.log" 2>&1 &
        echo "$role paper worker queued PID $! · $paper/split.log"
        exit ;;
    paper-diffa-worker)
        flock -n 8 || exit 1
        export PYTHONPATH="$PWD/external/DIFFA/DIFFA-2"
        exec .venv-diffa/bin/python -u -m v2.split_reasoning run diffa ;;
    paper-kimi-worker|paper-vox-worker)
        flock -n 8 || exit 1
        base="$PWD"
        cd "$portable"
        out="$portable_out"
        if [[ "$action" == paper-kimi-worker ]]; then
            export MIX_HF_HOME="${MIX_HF_HOME:-/dev/shm/diffa-mix-$UID}"
        fi ;;
    vox-native-summary)
        log="$PWD/outputs/diffa-vox-native-512/run.log"
        if [[ -f "$log" ]]; then tail -n 5 "$log"; fi
        exec python3 diffa_vox_native.py summary ;;
    vox-native)
        [[ -s "$portable_out/six-task/assignment.json" && -s "$PWD/../diffa-reasoning-transfer.zip" ]] ||
            { echo 'Missing split assignment or transfer bundle on Voxtral.'; exit 1; }
        native="$PWD/outputs/diffa-vox-native-512"
        mkdir -p "$native"
        exec 8>"$native/launch.lock"
        flock -n 8 || { echo "Already queued. See $native/run.log"; exit 1; }
        nohup bash "$PWD/setup_diffa_mix.sh" vox-native-worker </dev/null >>"$native/run.log" 2>&1 &
        echo "Priority Multistep and MATH-500 queued PID $! · $native/run.log"
        exit ;;
    vox-native-worker)
        flock -n 8 || exit 1
        base="$PWD"
        cd "$portable"
        out="$portable_out" ;;
    six-pack) exec .venv-diffa/bin/python -u diffa_transfer_six.py pack ;;
    vox-six-plan) exec python3 diffa_transfer_six.py plan ;;
    vox-six-summary|vox-split-summary|kimi-split-summary)
        if [[ -f "$portable_out/six-task/run.log" ]]; then tail -5 "$portable_out/six-task/run.log"; fi
        if [[ "$action" != vox-six-summary ]]; then set -- --host "${action%%-*}" "$@"; fi
        exec python3 diffa_transfer_six.py summary "$@" ;;
    vox-six|vox-split|kimi-split)
        [[ -s "$portable_out/inputs.json" ]] || { echo 'Missing the original DIFFA mix inputs.'; exit 1; }
        six="$portable_out/six-task"
        mkdir -p "$six"
        if [[ "$action" != vox-six ]]; then
            [[ -s "$PWD/../diffa-reasoning-transfer.zip" ]] || { echo 'Missing /workspace/diffa-reasoning-transfer.zip'; exit 1; }
            if (( $# )) && [[ "$action" != vox-split || "$#" != 1 || "$1" != --replace-resume ]]; then
                echo 'Only vox-split accepts --replace-resume.'; exit 2
            fi
            if [[ "${1:-}" == --replace-resume ]]; then
                python3 diffa_transfer_six.py plan --host vox --replace-resume
            fi
        elif [[ -e "$six/assignment.json" ]]; then
            echo 'This host is split. Use vox-split or kimi-split.'; exit 1
        fi
        exec 6>"$six/launch.lock"
        if [[ "${1:-}" == --replace-resume ]]; then
            flock -w 30 6 || { echo 'Vox is still busy. Do not start Kimi.'; exit 1; }
        else
            flock -n 6 || { echo "Already queued. See $six/run.log"; exit 1; }
        fi
        if [[ "$action" != vox-six ]]; then
            # Recheck after the old worker releases the lock, before confirming the handoff.
            python3 diffa_transfer_six.py plan --host "${action%%-*}"
        fi
        nohup bash "$PWD/setup_diffa_mix.sh" "$action-worker" </dev/null >>"$six/run.log" 2>&1 &
        echo "DIFFA $action queued PID $! · $six/run.log"
        exit ;;
    vox-six-worker|vox-split-worker|kimi-split-worker)
        flock -n 6 || exit 1
        archive="$(dirname "$PWD")/diffa-reasoning-transfer.zip"
        echo "Waiting for $archive"
        until python3 -m zipfile -t "$archive" >/dev/null 2>&1; do sleep 30; done
        exec 9>"$portable_out/launch.lock"
        flock 9
        base="$PWD"
        cd "$portable"
        out="$portable_out"
        if [[ "$action" == kimi-split-worker ]]; then
            export MIX_HF_HOME="${MIX_HF_HOME:-/dev/shm/diffa-mix-$UID}"
            export NLTK_DATA="$base/outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk:${NLTK_DATA:-}"
        fi
        if [[ "$action" != vox-six-worker ]]; then set -- --host "${action%%-*}"; fi ;;
    kimi-full-summary|kimi-full-plan)
        if [[ "$action" == kimi-full-summary ]]; then
            for log in "$portable_out"/{ifeval-pilot100,ifeval-full271}/run.log; do
                if [[ -f "$log" ]]; then tail -3 "$log"; fi
            done
        fi
        exec python3 diffa_ifeval_pilots.py "${action#kimi-}" "$@" ;;
    kimi-full)
        full="$portable_out/ifeval-full271"
        mkdir -p "$full"
        exec 6>"$full/launch.lock"
        flock -n 6 || { echo "Full run already queued. See $full/run.log"; exit 0; }
        python3 diffa_ifeval_pilots.py full-plan
        nohup bash "$PWD/setup_diffa_mix.sh" kimi-full-worker </dev/null >>"$full/run.log" 2>&1 &
        echo "DIFFA held-out IFEval PID $! · $full/run.log"
        exit ;;
    kimi-full-worker)
        flock -n 6 || exit 1
        echo 'Waiting for the 100-prompt pilot including text-only.'
        exec 7>"$portable_out/ifeval-pilot100/launch.lock"
        flock 7
        exec 9>"$portable_out/launch.lock"
        flock 9
        base="$PWD"
        cd "$portable"
        out="$portable_out"
        export MIX_HF_HOME="${MIX_HF_HOME:-/dev/shm/diffa-mix-$UID}"
        export NLTK_DATA="$base/outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk:${NLTK_DATA:-}" ;;
    kimi-pilot-summary|kimi-pilot-plan)
        if [[ "$action" == kimi-pilot-summary ]]; then
            if [[ -f "$portable_out/ifeval-pilot100/run.log" ]]; then tail -3 "$portable_out/ifeval-pilot100/run.log"; fi
            exec python3 diffa_ifeval_pilots.py summary "$@"
        fi
        exec python3 diffa_ifeval_pilots.py plan ;;
    kimi-pilot)
        pilot="$portable_out/ifeval-pilot100"
        mkdir -p "$pilot"
        exec 7>"$pilot/launch.lock"
        flock -n 7 || { echo "Already queued. See $pilot/run.log"; exit 0; }
        python3 diffa_ifeval_pilots.py switch
        nohup bash "$PWD/setup_diffa_mix.sh" kimi-pilot-worker </dev/null >>"$pilot/run.log" 2>&1 &
        echo "DIFFA IFEval pilots PID $! · $pilot/run.log"
        exit ;;
    kimi-pilot-worker)
        flock -n 7 || exit 1
        exec 9>"$portable_out/launch.lock"
        flock 9
        base="$PWD"
        cd "$portable"
        out="$portable_out"
        export MIX_HF_HOME="${MIX_HF_HOME:-/dev/shm/diffa-mix-$UID}"
        export NLTK_DATA="$base/outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk:${NLTK_DATA:-}" ;;
    vox-transfer|kimi-compose)
        mkdir -p "$portable_out"
        # Reserve the launch slot *before* waiting. A pending legacy vox-worker
        # will fail its nonblocking launch check and exit without extracting.
        exec 9>"$portable_out/launch.lock"
        flock -n 9 || { echo "DIFFA already launching or running. No change. See $portable_out/run.log"; exit 1; }
        exec 8>"$portable/queue.lock"
        flock -n 8 || echo 'Reserved the launch slot ahead of the pending split queue.'
        if [[ "$action" == kimi-compose ]]; then
            label='composition only · 54 settings · 12,222 answers'
        else
            label='transfer only · 24 settings · 5,432 answers'
        fi
        nohup bash "$PWD/setup_diffa_mix.sh" "$action-worker" </dev/null >>"$portable_out/run.log" 2>&1 &
        echo "DIFFA $label · PID $! · $portable_out/run.log"
        exit ;;
    vox)
        mkdir -p "$portable_out"
        exec 8>"$portable/queue.lock"
        flock -n 8 || { echo "Already queued. See $portable_out/run.log"; exit 0; }
        nohup bash "$PWD/setup_diffa_mix.sh" vox-worker </dev/null >>"$portable_out/run.log" 2>&1 &
        echo "DIFFA mix 2/2 queue PID $! · $portable_out/run.log"
        exit ;;
    vox-worker|vox-transfer-worker|kimi-compose-worker)
        case "$action" in
            kimi-compose-worker) flock -n 9 || exit 1; set -- compose 1/1 ;;
            vox-transfer-worker) flock -n 9 || exit 1; set -- transfer 1/1 ;;
            vox-worker) flock -n 8 || exit 1; set -- all 2/2 ;;
        esac
        echo "Requested DIFFA $*"
        archive="$(dirname "$PWD")/diffa-mix.zip"
        echo "Waiting for $archive"
        until python3 -m zipfile -t "$archive" >/dev/null 2>&1; do sleep 30; done
        if [[ "$action" == kimi-compose-worker ]]; then
            predecessor="$PWD/outputs/qwen25-spoken-ifeval-1024-reverse-fit254/worker.lock"
        else
            predecessor="$PWD/outputs/ultravox-ifeval-128/spoken-angry-reverse-dev128/launch.lock"
        fi
        if [[ -f "$predecessor" ]]; then
            echo "Waiting for $predecessor"
            flock "$predecessor" true
        fi
        if [[ "$action" != vox-worker ]]; then
            # Let a previously queued split worker finish checking the same
            # ZIP and drop its queue lock before we extract anything.
            flock 8
        else
            exec 9>"$portable_out/launch.lock"
            flock -n 9 || { echo 'Another DIFFA job reserved the launch slot. Skipping split run.'; exit 0; }
        fi
        python3 -m zipfile -e "$archive" "$portable"
        if [[ "$action" != kimi-compose-worker ]]; then
            exec bash "$portable/setup_diffa_mix.sh" worker "$@"
        fi
        # Use the current launcher with the original ZIP's pinned code and data.
        # This also supports a ZIP made before the Kimi queue was added.
        base="$PWD"
        cd "$portable"
        out="$portable_out"
        action=run
        export MIX_HF_HOME="${MIX_HF_HOME:-/dev/shm/diffa-mix-$UID}"
        export NLTK_DATA="$base/outputs/qwen25-spoken-ifeval-1024-reverse-dev128/nltk:${NLTK_DATA:-}" ;;
    vox-summary|vox-transfer-summary|kimi-compose-summary)
        if [[ -f "$portable_out/run.log" ]]; then tail -n 6 "$portable_out/run.log"; fi
        if [[ -s "$portable_out/inputs.json" ]]; then
            if [[ "$action" == kimi-compose-summary ]]; then
                exec python3 "$portable/diffa_mix.py" summary compose 1/1 "$@"
            fi
            if [[ "$action" == vox-transfer-summary ]]; then
                exec python3 "$portable/diffa_mix.py" summary transfer 1/1 "$@"
            fi
            exec python3 "$portable/diffa_mix.py" summary all 2/2 "$@"
        fi
        echo "Waiting for inputs in $portable_out"
        exit ;;
    pack) exec .venv-diffa/bin/python -u diffa_mix.py pack "$@" ;;
    plan) exec python3 diffa_mix.py plan "$@" ;;
    summary)
        if [[ -f "$out/run.log" ]]; then tail -n 3 "$out/run.log"; fi
        exec python3 diffa_mix.py summary "$@" ;;
    start|check|run)
        [[ -s "$out/inputs.json" ]] || { echo 'Run pack on the DIFFA host or extract diffa-mix.zip first.'; exit 1; }
        python3 diffa_mix.py plan "$@" | tail -n 1
        exec 9>"$out/launch.lock"
        flock -n 9 || { echo "Already queued here. See $out/run.log"; exit 0; }
        if [[ "$action" == start ]]; then
            nohup bash "$PWD/setup_diffa_mix.sh" worker "$@" </dev/null >>"$out/run.log" 2>&1 &
            echo "DIFFA mix PID $! · $out/run.log"
            exit
        fi ;;
    worker) action=run ;;
    *) echo "Usage: bash setup_diffa_mix.sh pack|plan|check|start|summary|vox|vox-summary|vox-transfer|vox-transfer-summary|kimi-compose|kimi-compose-summary|kimi-pilot|kimi-pilot-plan|kimi-pilot-summary [all|transfer|compose] [1/2]"; exit 2 ;;
esac
echo "DIFFA mix $action $* · $(date -u)"
py="$PWD/.venv-diffa/bin/python"
source_dir="$PWD/external/DIFFA"
rev=0a87594e110984fbaf00ebf5bfe5840c212e4438
export NLTK_DATA="$out/nltk:$base/outputs/omni-ifeval/nltk:${NLTK_DATA:-}"
if [[ -d "$PWD/outputs/v2/diffa-flipped-1024-followup" || -d /workspace/.hf_home/hub/models--zhoujiaming777--DIFFA-2 ]]; then
    cache=/workspace/.hf_home
elif [[ -w /dev/shm && $(df -Pk /dev/shm | awk 'END {print $4}') -gt 52428800 || -d /dev/shm/diffa-mix/hub ]]; then
    cache=/dev/shm/diffa-mix
else
    cache=/workspace/.hf_home
fi
export HF_HOME="${MIX_HF_HOME:-$cache}"
export HF_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HOME" "$out/nltk"
echo "Model cache at $HF_HOME"
df -h "$PWD" "$HF_HOME"
if [[ ! -x "$py" && -x "$base/.venv-diffa/bin/python" ]]; then
    py="$base/.venv-diffa/bin/python"
    if [[ -f "$base/external/DIFFA/DIFFA-2/src/modeling_DIFFA.py" ]]; then
        source_dir="$base/external/DIFFA"
    fi
fi
if [[ ! -f "$source_dir/DIFFA-2/src/modeling_DIFFA.py" ]]; then
    if [[ ! -d "$source_dir/.git" ]]; then
        git init -q "$source_dir"
    fi
    if ! git -C "$source_dir" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$source_dir" fetch --depth=1 https://github.com/NKU-HLT/DIFFA.git "$rev"
        git -C "$source_dir" checkout --detach "$rev"
    fi
fi
if [[ -x "$py" && ! -e "$out/new-env" ]]; then
    echo 'Using existing DIFFA environment.'
else
    # Only the small, disk-limited Omni host reuses its CUDA runtime.
    if [[ ! -e "$out/new-env" && -x "$base/.venv-omni/bin/python" ]]; then
        py="$base/.venv-omni/bin/python"
        deps="$out/diffa-packages"
        if [[ ! -f "$deps/ready" ]]; then
            echo 'Installing isolated DIFFA packages over the Omni CUDA runtime.'
            "$py" -m pip install --no-compile --target "$deps" --upgrade --no-deps \
                -r requirements-diffa.txt pylatexenc==2.10 antlr4-python3-runtime==4.11.1
            touch "$deps/ready"
        fi
        export PYTHONPATH="$deps"
    else
        touch "$out/new-env"
    fi
    if [[ -e "$out/new-env" && ! -e "$out/env-ready" ]]; then
        bash setup_diffa.sh
        "$py" -m pip install absl-py langdetect immutabledict nltk==3.9.2 scipy==1.15.3 \
            pylatexenc==2.10 antlr4-python3-runtime==4.11.1
        touch "$out/env-ready"
    fi
fi
if [[ -d "$source_dir/.git" && $(git -C "$source_dir" rev-parse HEAD) != "$rev" ]]; then
    echo 'Unexpected DIFFA source revision.' >&2
    exit 1
fi
export PYTHONPATH="$source_dir/DIFFA-2${PYTHONPATH:+:$PYTHONPATH}"
"$py" - "$out/nltk" <<'PY'
import nltk, sys
try:
    nltk.word_tokenize("Test.")
except LookupError:
    nltk.download('punkt_tab', download_dir=sys.argv[1], raise_on_error=True)
    nltk.word_tokenize("Test.")
from src.dataloader import build_chat_prompt
from src.modeling_DIFFA import DIFFAModel
from src.fast_dllm.model.modeling_llada import LLaDAModelLM
from peft import get_peft_model
PY
if [[ "$action" == vox-native-worker ]]; then
    exec "$py" -u "$base/diffa_vox_native.py" run
fi
if [[ "$action" == paper-kimi-worker || "$action" == paper-vox-worker ]]; then
    role="${action#paper-}"
    cd "$base"
    exec "$py" -u -m v2.split_reasoning run "${role%-worker}"
fi
if [[ "$action" == kimi-pilot-worker ]]; then
    exec "$py" -u "$base/diffa_ifeval_pilots.py" run
fi
if [[ "$action" == vox-six-worker || "$action" == *-split-worker ]]; then
    exec "$py" -u "$base/diffa_transfer_six.py" run "$@"
fi
if [[ "$action" == kimi-full-worker ]]; then
    exec "$py" -u "$base/diffa_ifeval_pilots.py" full
fi
exec "$py" -u diffa_mix.py "$action" "$@"
