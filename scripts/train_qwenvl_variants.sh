#!/bin/bash
# Train symbolic VLA variants with QwenVL-predicted subgoals (new campaign)
# Usage: train_qwenvl_variants.sh --num-steps 10000

set -eo pipefail

NUM_STEPS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --num-steps)    NUM_STEPS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [ -z "$NUM_STEPS" ]; then echo "ERROR: --num-steps required"; exit 1; fi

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
)

DATASET_PATH="/app/data/robomme_preprocessed_data_qwenvl"
LOGDIR=/app/logs/train_qwenvl_campaign
mkdir -p $LOGDIR

PASSED=0
FAILED=0
FAILED_LIST=""

echo "============================================================"
echo "  QwenVL Symbolic Training Campaign"
echo "  $(date)"
echo "  Variants: ${#VARIANTS[@]}"
echo "  Steps: $NUM_STEPS"
echo "  Dataset: $DATASET_PATH"
echo "============================================================"

for variant in "${VARIANTS[@]}"; do
    echo ""
    echo "============================================================"
    echo "  [$((PASSED+FAILED+1))/${#VARIANTS[@]}] qwenvl-$variant"
    echo "  $(date)"
    echo "============================================================"

    batch=16

    # Check if we should resume
    CKPT_DIR="/app/runs/ckpts/mme_vla_suite/qwenvl-${variant}"
    LATEST_STEP=$(ls -d "${CKPT_DIR}"/[0-9]* 2>/dev/null | xargs -I{} basename {} | sort -n | tail -1)

    CMD=".venv/bin/python scripts/train.py mme_vla_suite"
    CMD="$CMD --exp-name=qwenvl-$variant"
    CMD="$CMD --batch-size=$batch"
    CMD="$CMD --num-train-steps=$NUM_STEPS"
    CMD="$CMD --log-interval=50"
    CMD="$CMD --save-interval=1000"
    CMD="$CMD --fsdp-devices=1"
    CMD="$CMD --num-workers=0"
    CMD="$CMD --dataset-path=$DATASET_PATH"
    CMD="$CMD --model.use_history"
    CMD="$CMD --model.history_config=${variant}.yaml"
    CMD="$CMD --lr-schedule.warmup-steps 1000"
    CMD="$CMD --lr-schedule.decay-steps 10000"
    CMD="$CMD --lr-schedule.decay-lr 5e-6"
    CMD="$CMD --project-name=robomme"

    if [ -n "$LATEST_STEP" ]; then
        echo "  Resuming from step $LATEST_STEP"
        CMD="$CMD --resume"
    fi

    echo "  Batch: $batch"
    echo "  Command: $CMD"

    set +e
    eval $CMD 2>&1 | tee "$LOGDIR/train_qwenvl_${variant}.log"
    EXIT_CODE=$?
    set -e

    if [ $EXIT_CODE -eq 0 ]; then
        echo "  [PASS] qwenvl-$variant"
        PASSED=$((PASSED+1))
    else
        echo "  [FAIL] qwenvl-$variant (exit $EXIT_CODE)"
        FAILED=$((FAILED+1))
        FAILED_LIST="$FAILED_LIST qwenvl-$variant"
    fi
done

echo ""
echo "============================================================"
echo "  QwenVL Training Campaign Complete"
echo "  $(date)"
echo "  Passed: $PASSED / ${#VARIANTS[@]}"
echo "  Failed: $FAILED"
if [ -n "$FAILED_LIST" ]; then
    echo "  Failed:$FAILED_LIST"
fi
echo "============================================================"
