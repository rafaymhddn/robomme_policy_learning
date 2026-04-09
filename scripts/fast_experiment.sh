#!/bin/bash
# Fast architecture experiment on Blackwell (willow)
# Usage: ./fast_experiment.sh <variant> [stage] [dataset_path] [overfit_steps] [train_steps] [overfit_batch] [train_batch] [num_episodes]
# Stages: overfit, train, eval, both (default = overfit + train)
#
# Examples:
#   ./fast_experiment.sh recurrent-rmt-context
#   ./fast_experiment.sh recurrent-ttt-modul overfit
#   ./fast_experiment.sh recurrent-rmt-expert eval /app/data/robomme_preprocessed_data 200 2000 8 16 10

set -eo pipefail

VARIANT=${1:?Usage: $0 <variant> [stage] [dataset_path] [overfit_steps] [train_steps] [overfit_batch] [train_batch] [num_episodes]}
STAGE=${2:-both}
DATASET=${3:-/app/data/robomme_preprocessed_data}
OVERFIT_STEPS=${4:-200}
TRAIN_STEPS=${5:-2000}
OVERFIT_BATCH=${6:-8}
TRAIN_BATCH=${7:-16}
NUM_EPISODES=${8:-10}

cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_PROJECT=robomme
export WANDB_ENTITY="${WANDB_ENTITY:?Set WANDB_ENTITY in ~/.env}"

LOGDIR=logs
mkdir -p $LOGDIR

echo "=== Fast Experiment: $VARIANT (stage: $STAGE) ==="
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Dataset: $DATASET"
echo "Overfit steps/batch: $OVERFIT_STEPS / $OVERFIT_BATCH"
echo "Train steps/batch: $TRAIN_STEPS / $TRAIN_BATCH"

# Stage 1: Overfit test
if [ "$STAGE" = "overfit" ] || [ "$STAGE" = "both" ]; then
    echo ""
    echo "=== Stage 1: Overfit Test (${OVERFIT_STEPS} steps, batch ${OVERFIT_BATCH}) ==="
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train.py mme_vla_suite \
      --exp-name=overfit-${VARIANT} \
      --batch-size=$OVERFIT_BATCH \
      --num-train-steps=$OVERFIT_STEPS \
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

# Stage 2: Short training
if [ "$STAGE" = "train" ] || [ "$STAGE" = "both" ]; then
    echo ""
    echo "=== Stage 2: Short Training (${TRAIN_STEPS} steps, batch ${TRAIN_BATCH}) ==="
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train.py mme_vla_suite \
      --exp-name=fast-${VARIANT} \
      --batch-size=$TRAIN_BATCH \
      --num-train-steps=$TRAIN_STEPS \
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

# Stage 3: Fast eval
if [ "$STAGE" = "eval" ] || [ "$STAGE" = "both" ]; then
    echo ""
    echo "=== Stage 3: Fast Eval (${NUM_EPISODES} episodes/task) ==="
    bash scripts/fast_eval.sh "$VARIANT" "$TRAIN_STEPS" 8011 "$NUM_EPISODES" \
      2>&1 | tee $LOGDIR/fast_eval_${VARIANT}.log
fi

echo ""
echo "=== Experiment Complete: $VARIANT ==="
echo "Logs: $LOGDIR/overfit_${VARIANT}.log, $LOGDIR/fast_train_${VARIANT}.log, $LOGDIR/fast_eval_${VARIANT}.log"
echo "Checkpoints: runs/ckpts/mme_vla_suite/fast-${VARIANT}/"
echo "W&B: https://wandb.ai/${WANDB_ENTITY}/robomme"
