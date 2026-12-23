#!/usr/bin/env bash
# Run a runlist sequentially on one machine (Mac M-series: MPS; Linux workstation: CUDA).
#   bash scripts/run_local.sh configs/runlists/P.txt
# Safe to interrupt (Ctrl-C) and restart: finished runs are skipped, partial ones resume.
set -uo pipefail
cd "$(dirname "$0")/.."
LIST=${1:?usage: bash scripts/run_local.sh configs/runlists/P.txt}
export PYTORCH_ENABLE_MPS_FALLBACK=1   # ops without MPS kernels fall back to CPU instead of failing
mkdir -p logs
while read -r NAME; do
  [[ -z "$NAME" ]] && continue
  echo "=== $NAME $(date)"
  python -m xdl.train "configs/runs/${NAME}.yaml" --runs-dir runs "${@:2}" 2>&1 | tee -a "logs/${NAME}.log"
done < "$LIST"
echo "all runs in $LIST processed; next: python scripts/postprocess.py"
