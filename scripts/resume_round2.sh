#!/bin/bash
# Resume round 2 training for 4 stuck recurrent variants
# Uses /app/data/robomme_preprocessed_data (canonical Docker path)
set -eo pipefail

cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_PROJECT=robomme
export WANDB_ENTITY="${WANDB_ENTITY:?Set WANDB_ENTITY in ~/.env}"

DATASET_PATH="/app/data/robomme_preprocessed_data"

VARIANTS=(
    recurrent-ttt-context
    recurrent-ttt-modul
    recurrent-ttt-expert
    recurrent-rmt-expert
)

LOGDIR=/app/logs/train_campaign
mkdir -p $LOGDIR

PASSED=0
FAILED=0
FAILED_LIST=""

echo "============================================================"
echo "  Round 2 Resume: 4 stuck recurrent variants"
echo "  Target: 7000 steps"
echo "  Dataset: $DATASET_PATH"
echo "  $(date)"
echo "============================================================"

for variant in "${VARIANTS[@]}"; do
    echo ""
    echo "============================================================"
    echo "  [$((PASSED+FAILED+1))/${#VARIANTS[@]}] $variant"
    echo "  $(date)"
    echo "============================================================"

    batch=16
    [[ "$variant" == *expert* ]] && batch=8

    # Auto-detect latest checkpoint
    CKPT_DIR="/app/runs/ckpts/mme_vla_suite/fast-${variant}"
    LATEST_STEP=$(ls -d "${CKPT_DIR}"/[0-9]* 2>/dev/null | xargs -I{} basename {} | sort -n | tail -1)

    if [ -z "$LATEST_STEP" ]; then
        echo "  [SKIP] No checkpoint found for $variant"
        FAILED=$((FAILED+1))
        FAILED_LIST="$FAILED_LIST $variant(no-ckpt)"
        continue
    fi

    echo "  Resuming from step $LATEST_STEP -> 7000"

    CMD=".venv/bin/python scripts/train.py mme_vla_suite"
    CMD="$CMD --exp-name=fast-$variant"
    CMD="$CMD --batch-size=$batch"
    CMD="$CMD --num-train-steps=7000"
    CMD="$CMD --log-interval=50"
    CMD="$CMD --save-interval=1000"
    CMD="$CMD --fsdp-devices=1"
    CMD="$CMD --num-workers=2"
    CMD="$CMD --dataset-path=$DATASET_PATH"
    CMD="$CMD --model.use_history"
    CMD="$CMD --model.history_config=${variant}.yaml"
    CMD="$CMD --lr-schedule.decay-lr 5e-6"
    CMD="$CMD --project-name=robomme"
    CMD="$CMD --resume"
    CMD="$CMD --resum-ckpt-id=$LATEST_STEP"

    echo "  Batch: $batch"
    echo "  Command: $CMD"

    set +e
    eval $CMD 2>&1 | tee "$LOGDIR/train_${variant}_r2_resume.log"
    EXIT_CODE=$?
    set -e

    if [ $EXIT_CODE -eq 0 ]; then
        echo "  [PASS] $variant"
        PASSED=$((PASSED+1))
    else
        echo "  [FAIL] $variant (exit $EXIT_CODE)"
        FAILED=$((FAILED+1))
        FAILED_LIST="$FAILED_LIST $variant"
    fi
done

echo ""
echo "============================================================"
echo "  Resume Complete: $(date)"
echo "  Passed: $PASSED / ${#VARIANTS[@]}"
echo "  Failed: $FAILED"
if [ -n "$FAILED_LIST" ]; then
    echo "  Failed:$FAILED_LIST"
fi
echo "============================================================"
