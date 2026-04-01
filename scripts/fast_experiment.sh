#!/bin/bash
# Fast architecture experiment on Blackwell (willow)
# Usage: ./fast_experiment.sh <variant> [stage]
# Stages: overfit (200 steps), train (2000 steps), both (default)
#
# Example:
#   ./fast_experiment.sh recurrent-rmt-context          # both stages
#   ./fast_experiment.sh recurrent-ttt-modul overfit     # overfit only
#   ./fast_experiment.sh recurrent-rmt-expert train      # short train only

set -eo pipefail

VARIANT=${1:?Usage: $0 <variant> [overfit|train|both]}
STAGE=${2:-both}

cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_PROJECT=robomme
export WANDB_ENTITY=rafaymhddn-unibonn

DATASET=data/robomme_preprocessed_data
LOGDIR=logs
mkdir -p $LOGDIR

echo "=== Fast Experiment: $VARIANT (stage: $STAGE) ==="
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

# Stage 1: Overfit test (200 steps, batch 8)
if [ "$STAGE" = "overfit" ] || [ "$STAGE" = "both" ]; then
    echo ""
    echo "=== Stage 1: Overfit Test (200 steps, batch 8) ==="
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train.py mme_vla_suite \
      --exp-name=overfit-${VARIANT} \
      --batch-size=8 \
      --num-train-steps=200 \
      --log-interval=10 \
      --save-interval=100 \
      --fsdp-devices=1 \
      --num-workers=2 \
      --dataset-path=$DATASET \
      --model.use_history \
      --model.history_config=${VARIANT}.yaml \
      --overwrite \
      --project-name=robomme \
      2>&1 | tee $LOGDIR/overfit_${VARIANT}.log

    echo ""
    echo "=== Overfit Done ==="
    grep "^Step" $LOGDIR/overfit_${VARIANT}.log | tail -5
fi

# Stage 2: Short training (2000 steps, batch 16)
if [ "$STAGE" = "train" ] || [ "$STAGE" = "both" ]; then
    echo ""
    echo "=== Stage 2: Short Training (2000 steps, batch 16) ==="
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train.py mme_vla_suite \
      --exp-name=fast-${VARIANT} \
      --batch-size=16 \
      --num-train-steps=2000 \
      --log-interval=50 \
      --save-interval=500 \
      --fsdp-devices=1 \
      --num-workers=2 \
      --dataset-path=$DATASET \
      --model.use_history \
      --model.history_config=${VARIANT}.yaml \
      --overwrite \
      --project-name=robomme \
      2>&1 | tee $LOGDIR/fast_train_${VARIANT}.log

    echo ""
    echo "=== Training Done ==="
    grep "^Step" $LOGDIR/fast_train_${VARIANT}.log | tail -5
fi

echo ""
echo "=== Experiment Complete: $VARIANT ==="
echo "Logs: $LOGDIR/overfit_${VARIANT}.log, $LOGDIR/fast_train_${VARIANT}.log"
echo "Checkpoints: runs/ckpts/mme_vla_suite/fast-${VARIANT}/"
echo "W&B: https://wandb.ai/rafaymhddn-unibonn/robomme"
