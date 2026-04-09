#!/bin/bash
# Round 2 v2: MemER (fresh) + 3 TTT resumes, excluding RMT
# Canonical dataset path: /app/data/robomme_preprocessed_data
set -eo pipefail

cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_PROJECT=robomme
export WANDB_ENTITY="${WANDB_ENTITY:?Set WANDB_ENTITY in ~/.env}"

DATASET_PATH="/app/data/robomme_preprocessed_data"
LOGDIR=/app/logs/train_campaign
mkdir -p $LOGDIR

PASSED=0
FAILED=0
FAILED_LIST=""
TOTAL=4

echo "============================================================"
echo "  Round 2 v2: MemER (fresh) + 3 TTT resumes (no RMT)"
echo "  Target: 7000 steps"
echo "  Dataset: $DATASET_PATH"
echo "  $(date)"
echo "============================================================"

# --- 1. MemER / symbolic-grounded-subgoal (fresh from scratch) ---
echo ""
echo "============================================================"
echo "  [1/${TOTAL}] symbolic-grounded-subgoal (MemER) — FRESH"
echo "  $(date)"
echo "============================================================"

set +e
.venv/bin/python scripts/train.py mme_vla_suite \
  --exp-name=fast-symbolic-grounded-subgoal \
  --batch-size=16 \
  --num-train-steps=7000 \
  --log-interval=50 \
  --save-interval=1000 \
  --fsdp-devices=1 \
  --num-workers=0 \
  --dataset-path=$DATASET_PATH \
  --model.use_history \
  --model.history_config=symbolic-grounded-subgoal.yaml \
  --lr-schedule.warmup-steps 700 \
  --lr-schedule.decay-steps 7000 \
  --lr-schedule.decay-lr 5e-6 \
  --project-name=robomme \
  --overwrite \
  2>&1 | tee "$LOGDIR/train_symbolic-grounded-subgoal_r2v2.log"
EXIT_CODE=$?
set -e

if [ $EXIT_CODE -eq 0 ]; then
    echo "  [PASS] symbolic-grounded-subgoal (MemER)"
    PASSED=$((PASSED+1))
else
    echo "  [FAIL] symbolic-grounded-subgoal (MemER) (exit $EXIT_CODE)"
    FAILED=$((FAILED+1))
    FAILED_LIST="$FAILED_LIST symbolic-grounded-subgoal"
fi

# --- 2-4. TTT variants (resume from latest checkpoint) ---
TTT_VARIANTS=(
    recurrent-ttt-context
    recurrent-ttt-modul
    recurrent-ttt-expert
)

IDX=2
for variant in "${TTT_VARIANTS[@]}"; do
    echo ""
    echo "============================================================"
    echo "  [${IDX}/${TOTAL}] $variant — RESUME"
    echo "  $(date)"
    echo "============================================================"

    batch=16
    [[ "$variant" == *expert* ]] && batch=8

    CKPT_DIR="/app/runs/ckpts/mme_vla_suite/fast-${variant}"
    LATEST_STEP=$(ls -d "${CKPT_DIR}"/[0-9]* 2>/dev/null | xargs -I{} basename {} | sort -n | tail -1)

    if [ -z "$LATEST_STEP" ]; then
        echo "  [SKIP] No checkpoint found for $variant"
        FAILED=$((FAILED+1))
        FAILED_LIST="$FAILED_LIST $variant(no-ckpt)"
        IDX=$((IDX+1))
        continue
    fi

    echo "  Resuming from step $LATEST_STEP → 7000 (batch=$batch)"

    set +e
    .venv/bin/python scripts/train.py mme_vla_suite \
      --exp-name=fast-${variant} \
      --batch-size=$batch \
      --num-train-steps=7000 \
      --log-interval=50 \
      --save-interval=1000 \
      --fsdp-devices=1 \
      --num-workers=0 \
      --dataset-path=$DATASET_PATH \
      --model.use_history \
      --model.history_config=${variant}.yaml \
      --lr-schedule.decay-lr 5e-6 \
      --project-name=robomme \
      --resume \
      --resum-ckpt-id=$LATEST_STEP \
      2>&1 | tee "$LOGDIR/train_${variant}_r2v2.log"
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

    IDX=$((IDX+1))
done

echo ""
echo "============================================================"
echo "  Round 2 v2 Complete: $(date)"
echo "  Passed: $PASSED / $TOTAL"
echo "  Failed: $FAILED"
if [ -n "$FAILED_LIST" ]; then
    echo "  Failed:$FAILED_LIST"
fi
echo "============================================================"
