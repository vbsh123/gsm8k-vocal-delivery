#!/usr/bin/env bash
# Reuse the staged Jenny inputs and the working Omni CUDA environment.
set -euo pipefail
cd "$(dirname "$0")"
script="$PWD/$(basename "$0")"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
out="$PWD/outputs/qwen3-omni-ifeval-1024"
py=.venv-omni/bin/python
mkdir -p "$out"
action="${1:-start}"
if (( $# )); then shift; fi
if (( $# )) && [[ $# != 2 || "$1" != --emotion || ! "${2:-}" =~ ^(all|angry|happy|sad)$ ]]; then
    echo 'Use --emotion angry, happy, sad or all.'
    exit 2
fi
case "$action" in
    check) exec python3 -u qwen3_ifeval.py check "$@" ;;
    summary|examples)
        if [[ -f "$out/run.log" ]]; then
            tail -n 2 "$out/run.log"
        fi
        exec "$py" -u qwen3_ifeval.py "$action" "$@" ;;
    start|run|switch) ;;
    worker) flock -n 9 || exit 1 ;;
    *) echo 'Usage: bash setup_qwen3_ifeval.sh start|run|switch|check|summary|examples [--emotion angry|happy|sad|all]'; exit 2 ;;
esac
[[ -x "$py" ]] || { echo 'Missing .venv-omni. Use the machine with the working Dynin environment.'; exit 1; }
if [[ "$action" != worker ]]; then
    exec 9>"$out/launch.lock"
    if [[ "$action" == switch ]]; then
        exec 8>"$out/switch.lock"
        flock -n 8 || { echo 'An emotion switch is already in progress.'; exit 1; }
        "$py" -u qwen3_ifeval.py switch "$@"
        flock -w 60 9 || { echo 'Launch lock still busy. Check run.log.'; exit 1; }
        exec 8>&-
        action=start
    else
        flock -n 9 || { echo "Qwen3 is already queued. See $out/run.log"; exit 1; }
    fi
fi
if [[ "$action" == start ]]; then
    # Pass the open lock to the detached worker, including dependency setup.
    nohup bash "$script" worker "$@" </dev/null >>"$out/run.log" 2>&1 &
    echo "Qwen3 launcher PID $! · $out/run.log"
    exit
fi
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
df -h . /dev/shm
mib=$("$py" -c 'import torch; print(torch.cuda.get_device_properties(0).total_memory // 2**20)')
if (( mib >= 69632 )); then
    mode=bf16
elif (( mib >= 22528 )); then
    mode=nf4
else
    echo 'Insufficient VRAM. Use a 24 GiB or larger GPU.'
    exit 1
fi
echo "Qwen3-Omni IFEval · $mode · shared-memory checkpoint cache · 508 prompts × 2 placements"
deps="$out/packages-v1"
export PYTHONPATH="$deps"
if [[ ! -f "$deps/$mode.ready" ]]; then
    need=350
    if [[ "$mode" == nf4 ]]; then need=650; fi
    if (( $(df -Pm . | awk 'NR==2 {print $4}') < need )); then
        echo "Need about $need MiB free on the project disk for dependencies and answers. No files deleted."
        exit 1
    fi
    # Only wheel extraction uses noexec tmpfs. Native libraries stay on disk.
    install_qwen_packages() {
        TMPDIR=/dev/shm "$py" -m pip install --only-binary=:all: --no-cache-dir --no-compile \
            --target "$deps" --upgrade --no-deps "$@"
    }
    install_qwen_packages transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.0
    "$py" -c 'import torchvision' 2>/dev/null || install_qwen_packages torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
    if [[ "$mode" == nf4 ]]; then
        install_qwen_packages bitsandbytes==0.48.2
        "$py" -c 'import bitsandbytes'
    fi
    "$py" -c 'from transformers import Qwen3OmniMoeProcessor, Qwen3OmniMoeThinkerForConditionalGeneration; import librosa, accelerate, torchvision'
    touch "$deps/$mode.ready"
fi
exec "$py" -u qwen3_ifeval.py run --precision "$mode" "$@"
