#!/usr/bin/env bash
# Start on a single BF16 CUDA GPU. Read the existing Drive archives in /workspace.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1 HF_HUB_DISABLE_XET=1
export HF_HOME="$PWD/outputs/omni-ifeval/hf" NLTK_DATA="$PWD/outputs/omni-ifeval/nltk"
export TQDM_DISABLE=1
action="${1:-pilot}"
limit="${2:-508}"
case "$action" in
    pilot) limit=4 ;;
    run|summary|examples|stage|check) ;;
    *) echo "Usage: bash setup_omni_ifeval.sh pilot|run|summary|examples|stage|check [limit]"; exit 2 ;;
esac
py=.venv-omni/bin/python
if [[ "$action" == check ]]; then
    exec python3 omni_ifeval.py check --limit "$limit"
fi
if [[ "$action" == summary || "$action" == examples ]]; then
    exec "$py" -u omni_ifeval.py "$action" --limit "$limit"
fi
mkdir -p outputs/omni-ifeval
exec 9>outputs/omni-ifeval/launch.lock
flock -n 9 || { echo 'An Omni setup or run is already active.'; exit 1; }
python3 omni_ifeval.py stage --archives "${OMNI_ARCHIVES:-/workspace}" --limit "$limit"
if [[ "$action" == stage ]]; then exit 0; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [[ ! -x "$py" ]]; then
    python3 -m pip install --target outputs/omni-ifeval/bootstrap uv==0.8.22
    outputs/omni-ifeval/bootstrap/bin/uv venv --python 3.11 --seed .venv-omni
fi
if [[ ! -f .venv-omni/prepared-v1 ]]; then
    "$py" -m pip install "pip<26" "setuptools<81" wheel
    "$py" -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
    "$py" -m pip install torch==2.7.1 torchaudio==2.7.1 transformers==4.51.3 tokenizers==0.21.4 \
        huggingface-hub==0.32.4 accelerate==1.8.1 numpy==1.26.4 scipy==1.15.3 \
        funasr==1.2.7 modelscope==1.25.0 omegaconf==2.3.0 hydra-core==1.3.2 \
        librosa==0.11.0 soundfile==0.13.1 pydub einops addict simplejson "setuptools<81" \
        absl-py langdetect immutabledict nltk==3.9.2
    "$py" -c 'import nltk,os; nltk.download("punkt_tab", download_dir=os.environ["NLTK_DATA"], raise_on_error=True)'
    "$py" -c 'from omni_ifeval import CACHE, ifeval; ifeval.release(CACHE); ifeval.official_scorer(CACHE)'
    touch .venv-omni/prepared-v1
fi
"$py" -u omni_ifeval.py run --limit "$limit"
if [[ "$action" == pilot ]]; then
    "$py" -u omni_ifeval.py examples --limit 4
fi
