#!/bin/bash
# Willow 2000-step training for 11 variants (excluding RMT)
# Config: configs/willow_short_train.yaml
set -e
cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_PROJECT=robomme
export WANDB_ENTITY="${WANDB_ENTITY:?Set WANDB_ENTITY in ~/.env}"

VARIANTS=(
  symbolic-simple-subgoal
  symbolic-grounded-subgoal
  perceptual-framesamp-context
  perceptual-framesamp-modul
  perceptual-framesamp-expert
  perceptual-tokendrop-context
  perceptual-tokendrop-modul
  perceptual-tokendrop-expert
  recurrent-ttt-context
  recurrent-ttt-modul
  recurrent-ttt-expert
)

for variant in "${VARIANTS[@]}"; do
  echo "=== Training: $variant ==="
  batch=16
  [[ "$variant" == *expert* ]] && batch=8

  .venv/bin/python scripts/train.py mme_vla_suite     --exp-name=fast-$variant     --batch-size=$batch     --num-train-steps=2000     --log-interval=50     --save-interval=500     --fsdp-devices=1     --num-workers=2     --dataset-path=/app/data/robomme_preprocessed_data     --model.use_history     --model.history_config=${variant}.yaml     --lr-schedule.decay-lr 5e-6     --overwrite     --project-name=robomme     2>&1 | tee logs/fast_train_${variant}.log

  echo "=== Done: $variant ==="
done
echo "ALL TRAINING COMPLETE"
