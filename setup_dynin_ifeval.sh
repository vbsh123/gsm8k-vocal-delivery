#!/usr/bin/env bash
# Reuse the Omni environment, evaluator and Jenny recordings.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
py=.venv-omni/bin/python
if [[ "${1:-}" == run ]]; then
    "$py" -c 'from PIL import Image' 2>/dev/null || "$py" -m pip install --no-cache-dir Pillow
fi
exec "$py" -u dynin_ifeval.py "$@"
