#!/usr/bin/env bash
# Run the frozen spoken IFEval validation pilot using the bundled WAVs and fits.
set -euo pipefail
cd "$(dirname "$0")/../.."
run=outputs/v2/ifeval-spoken-acoustic-pilot
py=${DIFFA_PYTHON:-.venv-diffa/bin/python}
mkdir -p outputs/v2
exec 8>"$run.queue.lock"
flock -n 8 || { echo "Acoustic pilot is already running."; exit 0; }
tar -xzf data/diffa-spoken-ifeval-acoustic-pilot.tar.gz -C outputs/v2
if [[ -z "${HF_HOME:-}" && -d /workspace/.hf_home/hub ]]; then
  export HF_HOME=/workspace/.hf_home
fi
"$py" -u -m v2.benchmarks.ifeval generate --run "$run"
for layer in 0 8; do
  arm=angry-L${layer}-acoustic
  "$py" -u -m v2.benchmarks.ifeval steer --run "$run" \
    --vector "$run/vectors/$arm/direction.pt" --strength 1 --schedule all
  "$py" -u -m v2.benchmarks.ifeval score --run "$run"
  "$py" - "$run/steered/$arm-all-x1/summary.json" "$layer" <<'PY'
import json
import sys
from pathlib import Path

for row in json.loads(Path(sys.argv[1]).read_text()):
    if row["metric"] in ("strict_prompt", "loose_prompt"):
        effect = row["vs_neutral"]
        print(f"L{sys.argv[2]} {row['metric']} (N={effect['pairs']}): "
              f"{effect['wins']} rescued, {effect['losses']} broken, "
              f"{effect['gain_pp']:+.2f} pp, exact p={effect['mcnemar_exact_p']:.4g}")
PY
done
