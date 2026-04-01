#!/usr/bin/env bash
set -euo pipefail

DATASET_PATH="${1:?dataset path required}"
CONFIG_NAME="${2:?config name required}"
REPO_ID="${3:-robomme}"
POLL_SECONDS="${4:-60}"

while [[ ! -f "${DATASET_PATH}/meta/stats.json" ]]; do
  sleep "${POLL_SECONDS}"
done

cd /home/user/mohiuddin/robomme_policy_learning
uv run scripts/compute_norm_stats.py \
  --config-name "${CONFIG_NAME}" \
  --repo-id "${REPO_ID}" \
  --dataset-path="${DATASET_PATH}"
