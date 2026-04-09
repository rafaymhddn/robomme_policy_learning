#!/bin/bash
# Round 2 resume training for all 11 variants
# Auto-detects latest checkpoint per variant (handles max_to_keep=1 cleanup)
# Usage: train_variants.sh --mode resume --num-steps 7000

set -eo pipefail

MODE="train"
NUM_STEPS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --mode)         MODE="$2"; shift 2 ;;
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

LOGDIR=/app/logs/train_campaign
mkdir -p $LOGDIR

PASSED=0
FAILED=0
FAILED_LIST=""

echo "============================================================"
echo "  RoboMME Training Campaign"
echo "  Mode: $MODE"
echo "  $(date)"
echo "  Variants: ${#VARIANTS[@]}"
echo "  Steps: $NUM_STEPS"
echo "============================================================"

for variant in "${VARIANTS[@]}"; do
    echo ""
    echo "============================================================"
    echo "  [$((PASSED+FAILED+1))/${#VARIANTS[@]}] $variant"
    echo "  $(date)"
    echo "============================================================"

    batch=16
    [[ "$variant" == *expert* ]] && batch=8

    CMD=".venv/bin/python scripts/train.py mme_vla_suite"
    CMD="$CMD --exp-name=fast-$variant"
    CMD="$CMD --batch-size=$batch"
    CMD="$CMD --num-train-steps=$NUM_STEPS"
    CMD="$CMD --log-interval=50"
    CMD="$CMD --save-interval=1000"
    CMD="$CMD --fsdp-devices=1"
    CMD="$CMD --num-workers=0"
    CMD="$CMD --dataset-path=/app/data/robomme_preprocessed_data"
    CMD="$CMD --model.use_history"
    CMD="$CMD --model.history_config=${variant}.yaml"
    CMD="$CMD --lr-schedule.warmup-steps 1000"
    CMD="$CMD --lr-schedule.decay-steps 10000"
    CMD="$CMD --lr-schedule.decay-lr 5e-6"
    CMD="$CMD --project-name=robomme"

    if [ "$MODE" = "resume" ]; then
        # Auto-detect latest checkpoint step for this variant
        CKPT_DIR="/app/runs/ckpts/mme_vla_suite/fast-${variant}"
        LATEST_STEP=$(ls -d "${CKPT_DIR}"/[0-9]* 2>/dev/null | xargs -I{} basename {} | sort -n | tail -1)

        if [ -z "$LATEST_STEP" ]; then
            echo "  [SKIP] No checkpoint found for $variant"
            FAILED=$((FAILED+1))
            FAILED_LIST="$FAILED_LIST $variant(no-ckpt)"
            continue
        fi

        echo "  Resuming from step $LATEST_STEP"
        CMD="$CMD --resume"
        CMD="$CMD --resum-ckpt-id=$LATEST_STEP"
    fi

    echo "  Batch: $batch | Mode: $MODE"
    echo "  Command: $CMD"

    set +e
    eval $CMD 2>&1 | tee "$LOGDIR/train_${variant}_r${MODE}.log"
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
echo "  Training Campaign Complete"
echo "  $(date)"
echo "  Mode: $MODE | Steps: $NUM_STEPS"
echo "  Passed: $PASSED / ${#VARIANTS[@]}"
echo "  Failed: $FAILED"
if [ -n "$FAILED_LIST" ]; then
    echo "  Failed:$FAILED_LIST"
fi
echo "============================================================"
