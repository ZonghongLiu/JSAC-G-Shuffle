#!/usr/bin/env zsh
set -euo pipefail

cd "/Users/csi/Documents/Codex/2026-06-09/G-Shuffle revision"

AGG_DIR="results/11_cifar10_multi_data_binomial_rect_geometric_pure_rect_maxiter10000_paths20"
TARGET="${TARGET:-100}"
MAX_SECONDS="${MAX_SECONDS:-0}"
MAX_BATCHES="${MAX_BATCHES:-0}"
DRY_RUN="${DRY_RUN:-0}"
LOCK_DIR="${AGG_DIR}/run.lock"
started_at=$(date +%s)
batches_run=0
mkdir -p /tmp/gshuffle_mplconfig

if [[ "${DRY_RUN}" != "1" ]]; then
  if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
    lock_pid="unknown"
    [[ -f "${LOCK_DIR}/pid" ]] && lock_pid=$(cat "${LOCK_DIR}/pid")
    echo "[run-to-100] lock exists pid=${lock_pid}; exiting without starting a duplicate $(date)"
    exit 0
  fi
  echo "$$" > "${LOCK_DIR}/pid"
  trap 'rm -rf "${LOCK_DIR}"' EXIT INT TERM
fi

while true; do
  completed=$(.venv/bin/python - <<'PY'
import json
from pathlib import Path

p = Path("results/11_cifar10_multi_data_binomial_rect_geometric_pure_rect_maxiter10000_paths20/aggregate_summary.json")
if p.exists():
    print(json.loads(p.read_text()).get("before_path_count", 0))
else:
    print(0)
PY
)
  echo "[run-to-100] completed=${completed} target=${TARGET} $(date)"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[run-to-100] dry run; no training started $(date)"
    break
  fi
  if [[ "${completed}" -ge "${TARGET}" ]]; then
    echo "[run-to-100] done $(date)"
    break
  fi
  if [[ "${MAX_BATCHES}" -gt 0 && "${batches_run}" -ge "${MAX_BATCHES}" ]]; then
    echo "[run-to-100] reached MAX_BATCHES=${MAX_BATCHES} $(date)"
    break
  fi
  if [[ "${MAX_SECONDS}" -gt 0 ]]; then
    now=$(date +%s)
    elapsed=$((now - started_at))
    if [[ "${elapsed}" -ge "${MAX_SECONDS}" ]]; then
      echo "[run-to-100] reached MAX_SECONDS=${MAX_SECONDS} elapsed=${elapsed} $(date)"
      break
    fi
  fi

  MPLCONFIGDIR=/tmp/gshuffle_mplconfig .venv/bin/python \
    simulations/11_cifar10_multi_data_binomial_rect_geometric.py \
    --append-results \
    --aggregate-name pure_rect_maxiter10000_paths20 \
    --cluster-class1-probs 0,1 \
    --max-iter 10000 \
    --num-path-before 1 \
    --num-path-after 1 \
    --shuffle-steps 10000 \
    --train-seed 0
  batches_run=$((batches_run + 1))
done
