#!/bin/bash
set -eo pipefail

cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_PROJECT=robomme
export WANDB_ENTITY="${WANDB_ENTITY:?Set WANDB_ENTITY in ~/.env}"

LOGDIR=/app/logs/train_campaign
mkdir -p "$LOGDIR"

ROUND2_PATTERN="/app/scripts/train_variants.sh --mode resume --from-step 1999 --num-steps 7000"

while pgrep -f "$ROUND2_PATTERN" >/dev/null 2>&1; do
  sleep 120
done

if [ -d "/app/runs/ckpts/mme_vla_suite/fast-recurrent-rmt-expert/6999" ]; then
  echo "MEMER variant already trained to step 6999"
  exit 0
fi

BASE_CMD=".venv/bin/python scripts/train.py mme_vla_suite"
BASE_CMD="$BASE_CMD --exp-name=fast-recurrent-rmt-expert"
BASE_CMD="$BASE_CMD --batch-size=8"
BASE_CMD="$BASE_CMD --num-train-steps=7000"
BASE_CMD="$BASE_CMD --log-interval=50"
BASE_CMD="$BASE_CMD --save-interval=1000"
BASE_CMD="$BASE_CMD --fsdp-devices=1"
BASE_CMD="$BASE_CMD --num-workers=2"
BASE_CMD="$BASE_CMD --dataset-path=/app/data/robomme_preprocessed_data"
BASE_CMD="$BASE_CMD --model.use_history"
BASE_CMD="$BASE_CMD --model.history_config=recurrent-rmt-expert.yaml"
BASE_CMD="$BASE_CMD --lr-schedule.decay-lr 5e-6"
BASE_CMD="$BASE_CMD --project-name=robomme"

if [ -d "/app/runs/ckpts/mme_vla_suite/fast-recurrent-rmt-expert/500" ]; then
  CMD="$BASE_CMD --resume --resum-ckpt-id=500"
else
  CMD="$BASE_CMD --overwrite"
fi

eval "$CMD" 2>&1 | tee "$LOGDIR/train_recurrent-rmt-expert_round2.log"
