#!/bin/bash
set -eo pipefail
cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_PROJECT=robomme
export WANDB_ENTITY="${WANDB_ENTITY:?Set WANDB_ENTITY in ~/.env}"
export WANDB_DIR=/app/logs/train_campaign
mkdir -p /app/logs/train_campaign
LOGDIR=/app/logs/train_campaign

VARIANTS=(
    recurrent-ttt-context:16
    recurrent-ttt-modul:16
    recurrent-ttt-expert:8
    recurrent-rmt-expert:8
)

echo "============================================================" | tee /app/logs/train_campaign/round2_resume_v5.log
echo "  Round 2 Resume v5" | tee -a /app/logs/train_campaign/round2_resume_v5.log
echo "  $(date)" | tee -a /app/logs/train_campaign/round2_resume_v5.log
echo "============================================================" | tee -a /app/logs/train_campaign/round2_resume_v5.log

PASSED=0
FAILED=0

for entry in "${VARIANTS[@]}"; do
    variant="${entry%%:*}"
    batch="${entry##*:}"

    CKPT_DIR="/app/runs/ckpts/mme_vla_suite/fast-${variant}"
    LATEST=$(ls -d "${CKPT_DIR}"/[0-9]* 2>/dev/null | xargs -I{} basename {} | sort -n | tail -1)

    if [ -z "$LATEST" ]; then
        echo "  [SKIP] No checkpoint for $variant" | tee -a /app/logs/train_campaign/round2_resume_v5.log
        FAILED=$((FAILED+1))
        continue
    fi

    echo "" | tee -a /app/logs/train_campaign/round2_resume_v5.log
    echo "  [$((PASSED+FAILED+1))/4] $variant (from step $LATEST)" | tee -a /app/logs/train_campaign/round2_resume_v5.log
    echo "  $(date)" | tee -a /app/logs/train_campaign/round2_resume_v5.log

    set +e
    .venv/bin/python scripts/train.py mme_vla_suite         --exp-name=fast-${variant}         --batch-size=${batch}         --num-train-steps=7000         --log-interval=50         --save-interval=1000         --fsdp-devices=1         --num-workers=2         --dataset-path=/app/data/robomme_preprocessed_data         --model.use_history         --model.history_config=${variant}.yaml         --lr-schedule.decay-lr 5e-6         --project-name=robomme         --resume         --resum-ckpt-id=${LATEST}         2>&1 | tee /app/logs/train_campaign/train_${variant}_v5.log
    EXIT_CODE=$?
    set -e

    if [ $EXIT_CODE -eq 0 ]; then
        echo "  [PASS] $variant" | tee -a /app/logs/train_campaign/round2_resume_v5.log
        PASSED=$((PASSED+1))
    else
        echo "  [FAIL] $variant (exit $EXIT_CODE)" | tee -a /app/logs/train_campaign/round2_resume_v5.log
        FAILED=$((FAILED+1))
    fi
done

echo "" | tee -a /app/logs/train_campaign/round2_resume_v5.log
echo "  Done: $PASSED passed, $FAILED failed" | tee -a /app/logs/train_campaign/round2_resume_v5.log
echo "  $(date)" | tee -a /app/logs/train_campaign/round2_resume_v5.log
echo "============================================================" | tee -a /app/logs/train_campaign/round2_resume_v5.log
