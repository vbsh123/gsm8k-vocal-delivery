#!/usr/bin/env bash
# Kimi written reasoning on the small Vox disk. Keep executable code on disk,
# reuse Omni's CUDA stack read-only and put only downloads/cache in shared memory.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
out="$PWD/outputs/kimi-written-reasoning-L22"
base="$PWD/.venv-omni/bin/python"
envdir="$PWD/.venv-kimi-vox"

export KIMI_REASONING_GRADER="$PWD/outputs/diffa-vox-native-512/grader/bin/python"
export KIMI_REASONING_CACHE="/dev/shm/kimi-vox-$UID/hf"
tasks=()
case "${1:-}" in
    diffa-*)
        base="$PWD/.venv-diffa/bin/python"
        envdir="$PWD/.venv-kimi-written"
        export KIMI_REASONING_GRADER="$base"
        export KIMI_REASONING_CACHE="/dev/shm/kimi-written-$UID/hf"
        tasks=(--tasks temporal_sequences tracking_shuffled_objects_three_objects)
        action=${1#diffa-}
        case "$action" in check|start|summary|score|export) ;; *) exit 2 ;; esac
        ;;
    math-only)
        [[ -x "$base" && -d "$out" ]] || exit 1
        touch "$out/vox-math-only"
        echo "Future written generation and scoring children will skip Temporal and Tracking on Vox."
        exit 0 ;;
    all-tasks)
        rm -f "$out/vox-math-only"
        echo "All tasks enabled for the next run."
        exit 0 ;;
    *) action=${1:-} ;;
esac
if [[ -f "$out/vox-math-only" && -z "${tasks[*]}" ]]; then
    tasks=(--tasks bbh_multistep gsm8k math500)
fi
export KIMI_REASONING_PYTHON="$envdir/bin/python"
export HF_HOME="$KIMI_REASONING_CACHE" HF_HUB_CACHE="$KIMI_REASONING_CACHE/hub"
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
py="$KIMI_REASONING_PYTHON"
grader="$KIMI_REASONING_GRADER"
scratch="${HF_HOME%/hf}"
export NLTK_DATA="$PWD/outputs/omni-ifeval/nltk:/workspace/diffa-mix/outputs/diffa-mix-1024/nltk:${NLTK_DATA:-}"
case "$action" in
    ifeval-summary)
        if [[ -f "$out/setup.log" ]]; then tail -n 5 "$out/setup.log"; fi
        exec "$base" -m v2.kimi_written_ifeval summary ;;
    ifeval-score) exec "$base" -m v2.kimi_written_ifeval score ;;
    summary)
        if [[ -f "$out/setup.log" ]]; then tail -n 4 "$out/setup.log"; fi
        if [[ -f "$out/run.log" ]]; then tail -n 3 "$out/run.log"; fi
        exec "$base" -m v2.kimi_reasoning summary ;;
    export) exec "$base" -m v2.kimi_reasoning export ;;
    score) exec "$grader" -m v2.kimi_reasoning score "${tasks[@]}" ;;
    start|check|ifeval) ;;
    *) echo "Usage: bash setup_kimi_vox.sh check|start|summary|score|export|ifeval|ifeval-summary|ifeval-score"; exit 2 ;;
esac
for f in "$base" "$grader" ../diffa-reasoning-transfer.zip; do
    [[ -s "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done
mkdir -p "$out"
if [[ "${KIMI_VOX_CHILD:-}" != 1 ]]; then exec 9>"$out/setup.lock"; fi
flock -n 9 || { echo "Vox setup already running. See $out/setup.log"; exit 0; }
if ! flock -n "$out/worker.lock" true; then
    echo "Kimi written worker already running. See $out/run.log"
    exit 0
fi
if [[ "$action" != check && "${KIMI_VOX_CHILD:-}" != 1 ]]; then
    # Pass the open lock into the detached process, then release it before start.
    export KIMI_VOX_CHILD=1
    nohup bash "$PWD/setup_kimi_vox.sh" "$1" 9>&9 </dev/null >>"$out/setup.log" 2>&1 &
    echo "Vox setup PID $! · $out/setup.log"
    exit 0
fi
check_reasoning() {
"$base" -m v2.kimi_reasoning check "${tasks[@]}"
if [[ "$1" == diffa-* ]]; then
    "$grader" - <<'PYTHON'
from v2.bbh_scorer import BBHScorer
from v2.kimi_reasoning import OUT, TRACK, TEMP
for task in (TRACK, TEMP):
    BBHScorer(task, OUT / task / "release")
PYTHON
    return
fi
"$grader" - <<'PY'
from importlib.metadata import version
from diffa_vox_native import GRADE, OUT, install_grader
assert (OUT / "grader/versions.json").is_file() and GRADE.is_file()
install_grader()
assert version("math-verify") == "0.8.0"
from lm_eval.tasks.minerva_math import utils
from v2.bbh_scorer import BBHScorer
from v2.scoring import HarnessTaskScorer
from v2.kimi_reasoning import OUT as target, TRACK, TEMP
HarnessTaskScorer("gsm8k", target / "gsm8k/release")
for task in (TRACK, TEMP):
    BBHScorer(task, target / task / "release")
PY
}
echo "Checking written inputs and CUDA packages at $(date -u)"
if [[ "$1" == ifeval ]]; then
    "$base" -m v2.kimi_written_ifeval check
fi

abi=$("$base" - "$1" <<'PY'
import sys,torch,torchaudio
if sys.argv[1].startswith("diffa-"):
    assert sys.version_info[:2] in ((3,10),(3,11),(3,12))
    assert torch.__version__ == torchaudio.__version__ == "2.6.0+cu124"
else:
    assert sys.version_info[:2] == (3,11)
    assert torch.__version__ == torchaudio.__version__ == "2.7.1+cu128"
assert torch.cuda.is_available()
print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())
PY
)
df -h "$PWD" /dev/shm
if [[ "$action" == check ]]; then
    check_reasoning "$1"
    exit 0
fi
umask 077
mkdir -p "$scratch/tmp" "$HF_HOME"
if [[ ! -d "$HF_HUB_CACHE/models--moonshotai--Kimi-Audio-7B-Instruct" ]] && (( $(df -Pk /dev/shm | awk 'END {print $4}') < 32*1024*1024 )); then
    echo "Insufficient shared memory for a fresh model download."; exit 1
fi
rev=349251e1d8f4f98d58fda59246381faecd7392e0
src="$PWD/external/Kimi-Audio"
export GIT_LFS_SKIP_SMUDGE=1
if [[ ! -e "$src" ]]; then git init -q "$src"; fi
[[ -d "$src/.git" ]] || { echo "Unexpected Kimi source directory"; exit 1; }
if ! git -C "$src" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$src" fetch --depth=1 https://github.com/MoonshotAI/Kimi-Audio.git "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || { echo "Kimi source mismatch"; exit 1; }
git -C "$src" submodule update --init --recursive --depth 1
if [[ ! -f "$envdir/vox-v1.ready" ]]; then
    "$base" -m venv --without-pip "$envdir"
    site=$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
    "$base" -c 'import sysconfig;print(sysconfig.get_path("purelib"))' > "$site/omni.pth"
    wheel="flash_attn-2.8.3+cu12torch2.7cxx11abi${abi}-cp311-cp311-linux_x86_64.whl"
    case "$abi" in
        TRUE) hash=cd1a45ebfc1731a13e55ad68e0c9ad92390ddfffba306f9222be67c6d5a805af ;;
        FALSE) hash=200a1f38a4f783badadde3d8d92d054dae712e055c4e48120c52c310dba8844d ;;
        *) exit 1 ;;
    esac
    release=2.8.3
    if [[ "$1" == diffa-* ]]; then
        tag=$("$base" -c 'import sys; print("cp%d%d" % sys.version_info[:2])')
        release=2.7.4.post1
        wheel="flash_attn-${release}+cu12torch2.6cxx11abi${abi}-${tag}-${tag}-linux_x86_64.whl"
        hash=""
    fi
    # The venv has its own site directory before the read-only Omni packages.
    # Use --target and wheels only, so pip never upgrades the existing environment.
    TMPDIR="$scratch/tmp" "$base" -m pip install --no-cache-dir --no-compile --only-binary=:all: \
        --no-deps --target "$site" --upgrade --timeout 180 \
        "https://github.com/Dao-AILab/flash-attention/releases/download/v${release}/${wheel/+/%2B}${hash:+#sha256=$hash}" \
        transformers==4.51.3 tokenizers==0.21.4 huggingface-hub==0.30.2 accelerate==1.8.1 \
        loguru==0.7.3 tiktoken==0.9.0 sentencepiece==0.2.0 einops==0.8.1
fi
# tiktoken loads local vocabulary files through blobfile. The overlay has no
# pip of its own, so target it explicitly, including on previously set up hosts.
if ! "$py" -c 'import blobfile' 2>/dev/null; then
    echo "Installing the missing Kimi tokenizer dependency in $envdir"
    TMPDIR="$scratch/tmp" "$base" -m pip --python "$py" install --no-cache-dir --no-compile \
        --only-binary=:all: --timeout 180 blobfile==3.0.0
fi
"$py" - <<'PY'
from tiktoken.load import read_file
from pathlib import Path

probe = Path("setup_kimi_vox.sh").resolve()
if read_file(str(probe)) != probe.read_bytes():
    raise RuntimeError("Kimi tokenizer local read failed")
print("Kimi tokenizer local read passed", flush=True)

import torch, torchaudio, flash_attn, transformers, librosa
from v2.kimi import assets, SOURCE_REVISION
from v2.utils import ROOT
assert transformers.__version__ == "4.51.3"
print("Vox runtime", torch.__version__, flash_attn.__version__, transformers.__version__, SOURCE_REVISION, flush=True)
assets(ROOT/"external/Kimi-Audio")
PY
touch "$envdir/vox-v1.ready"
if [[ "$1" == ifeval ]]; then
    echo "Starting Kimi written IFEval before written reasoning"
    "$py" -u -m v2.kimi_written_ifeval generate
    "$base" -u -m v2.kimi_written_ifeval score || echo "Scoring deferred. Reuse answers with ifeval-score."
fi
check_reasoning "$1"
"$py" -u -m v2.kimi_reasoning start "${tasks[@]}" 9>&-
