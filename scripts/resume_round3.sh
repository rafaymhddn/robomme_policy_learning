#!/bin/bash
# Round 3: Resume all 11 variants from ~7K to 10K with reduced decay LR
# Canonical dataset path: /app/data/robomme_preprocessed_data
set -eo pipefail

cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_PROJECT=robomme
export WANDB_ENTITY=rafaymhddn-unibonn

DATASET_PATH="/app/data/robomme_preprocessed_data"
LOGDIR=/app/logs/train_campaign
mkdir -p $LOGDIR

# All 11 variants (no RMT)
VARIANTS=(
    "symbolic-simple-subgoal"
    "symbolic-grounded-subgoal"
    "perceptual-framesamp-context"
    "perceptual-framesamp-modul"
    "perceptual-framesamp-expert"
    "perceptual-tokendrop-context"
    "perceptual-tokendrop-modul"
    "perceptual-tokendrop-expert"
    "recurrent-ttt-context"
    "recurrent-ttt-modul"
    "recurrent-ttt-expert"
)

PASSED=0
FAILED=0
FAILED_LIST=""

echo "============================================================"
echo "  Round 3: All 11 variants → 10K (decay_lr=1e-6)"
echo "  Dataset: $DATASET_PATH"
echo "  $(date)"
echo "============================================================"

for variant in "${VARIANTS[@]}"; do
    echo ""
    echo "============================================================"
    echo "  [$((PASSED+FAILED+1))/${#VARIANTS[@]}] $variant"
    echo "  $(date)"
    echo "============================================================"

    # Batch size: 8 for expert, 16 otherwise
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

    echo "  Resuming from step $LATEST_STEP -> 10000 (batch=$batch)"

    # Base command
    CMD="CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train.py mme_vla_suite"
    CMD="$CMD --exp-name=fast-$variant"
    CMD="$CMD --batch-size=$batch"
    CMD="$CMD --num-train-steps=10000"
    CMD="$CMD --log-interval=50"
    CMD="$CMD --save-interval=1000"
    CMD="$CMD --fsdp-devices=1"
    CMD="$CMD --num-workers=0"
    CMD="$CMD --dataset-path=$DATASET_PATH"
    CMD="$CMD --model.use_history"
    CMD="$CMD --model.history_config=${variant}.yaml"
    CMD="$CMD --lr-schedule.decay-lr 1e-6"
    CMD="$CMD --lr-schedule.decay-steps 10000"
    CMD="$CMD --project-name=robomme"
    CMD="$CMD --resume"

    # Override warmup_steps so LR is past warmup and decaying during 7K→10K.
    # Default config has warmup_steps=10000 which means LR is still rising at step 7K.
    if [ "$variant" = "symbolic-grounded-subgoal" ]; then
        # MemER was fresh-trained in round 2 with warmup=700
        CMD="$CMD --lr-schedule.warmup-steps 700"
        echo "  MemER LR: warmup=700, decay_steps=10000, decay_lr=1e-6"
    else
        # All other variants: set warmup=1000 so LR peaks early and decays through 7K→10K
        CMD="$CMD --lr-schedule.warmup-steps 1000"
        echo "  LR: warmup=1000, decay_steps=10000, decay_lr=1e-6"
    fi

    echo "  Command: $CMD"

    set +e
    eval $CMD 2>&1 | tee "$LOGDIR/train_${variant}_r3.log"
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
echo "  Round 3 Complete: $(date)"
echo "  Passed: $PASSED / ${#VARIANTS[@]}"
echo "  Failed: $FAILED"
if [ -n "$FAILED_LIST" ]; then
    echo "  Failed:$FAILED_LIST"
fi
echo "============================================================"
