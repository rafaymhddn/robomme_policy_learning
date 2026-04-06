#!/bin/bash
# Batch eval all 11 variants at ~7K checkpoint (auto-detects latest step)
# IMPORTANT: Run BEFORE round 3 training, otherwise auto-detect will pick the 10K checkpoint.
# Usage: ./batch_eval_7k.sh [start_from_variant]
# Example: ./batch_eval_7k.sh perceptual-framesamp-modul  # resume from specific variant

set -eo pipefail

PORT=8011
NUM_EPISODES=10
TASKS="BinFill,ButtonUnmask,PickHighlight,MoveCube"
LOGDIR=/app/logs/eval_campaign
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

# Symbolic variants need oracle + subgoal_type
declare -A SUBGOAL_TYPE
SUBGOAL_TYPE["symbolic-simple-subgoal"]="simple_subgoal"
SUBGOAL_TYPE["symbolic-grounded-subgoal"]="grounded_subgoal"

# Resume support: skip variants before start_from
START_FROM=${1:-""}
SKIP=true
if [ -z "$START_FROM" ]; then
    SKIP=false
fi

cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src

echo "============================================================"
echo "  RoboMME Batch Eval @ ~7K"
echo "  $(date)"
echo "  Variants: ${#VARIANTS[@]}"
echo "  Tasks: $TASKS"
echo "  Episodes per task: $NUM_EPISODES"
echo "============================================================"

PASSED=0
FAILED=0
FAILED_LIST=""

for VARIANT in "${VARIANTS[@]}"; do
    # Handle resume
    if $SKIP; then
        if [ "$VARIANT" = "$START_FROM" ]; then
            SKIP=false
        else
            echo "[SKIP] $VARIANT (resuming from $START_FROM)"
            continue
        fi
    fi

    # Auto-detect latest checkpoint step
    CKPT_PARENT="/app/runs/ckpts/mme_vla_suite/fast-${VARIANT}"
    CKPT_STEP=$(ls -d "${CKPT_PARENT}"/[0-9]* 2>/dev/null | xargs -I{} basename {} | sort -n | tail -1)

    if [ -z "$CKPT_STEP" ]; then
        echo "[WARN] No checkpoint found for $VARIANT — skipping"
        FAILED=$((FAILED+1))
        FAILED_LIST="$FAILED_LIST $VARIANT(no-ckpt)"
        continue
    fi

    CKPT_DIR="runs/ckpts/mme_vla_suite/fast-${VARIANT}/${CKPT_STEP}"

    echo ""
    echo "============================================================"
    echo "  [$((PASSED+FAILED+1))/${#VARIANTS[@]}] $VARIANT"
    echo "  Checkpoint: step $CKPT_STEP"
    echo "  $(date)"
    echo "============================================================"

    # Ensure history_config.txt exists
    if [ ! -f "${CKPT_PARENT}/history_config.txt" ]; then
        echo "${VARIANT}.yaml" > "${CKPT_PARENT}/history_config.txt"
        echo "  Created history_config.txt: ${VARIANT}.yaml"
    fi

    # Build eval args — symbolic variants need oracle + subgoal_type
    EVAL_EXTRA=""
    if [[ -n "${SUBGOAL_TYPE[$VARIANT]}" ]]; then
        EVAL_EXTRA="--args.use-oracle --args.subgoal-type=${SUBGOAL_TYPE[$VARIANT]}"
        echo "  Symbolic variant: oracle + subgoal_type=${SUBGOAL_TYPE[$VARIANT]}"
    fi

    # Start policy server
    echo "  Starting policy server on port $PORT..."
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_policy.py \
        --seed=42 --port=$PORT \
        policy:checkpoint \
        --policy.dir=$CKPT_DIR \
        --policy.config=mme_vla_suite \
        > $LOGDIR/serve_7k_${VARIANT}.log 2>&1 &
    SERVER_PID=$!

    # Wait for server (up to 120s)
    echo "  Waiting for server..."
    SERVER_READY=false
    for i in $(seq 1 120); do
        if lsof -i:$PORT -sTCP:LISTEN > /dev/null 2>&1; then
            echo "  Server ready after ${i}s"
            SERVER_READY=true
            break
        fi
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            echo "  [ERROR] Server died. Log tail:"
            tail -20 $LOGDIR/serve_7k_${VARIANT}.log
            break
        fi
        sleep 1
    done

    if ! $SERVER_READY; then
        echo "  [FAIL] Server not ready — skipping variant"
        kill $SERVER_PID 2>/dev/null || true
        wait $SERVER_PID 2>/dev/null || true
        FAILED=$((FAILED+1))
        FAILED_LIST="$FAILED_LIST $VARIANT(server-fail)"
        continue
    fi

    # Run eval
    echo "  Running eval..."
    set +e
    micromamba run -n robomme python examples/robomme/eval.py \
        --args.model_seed=42 \
        --args.port=$PORT \
        --args.policy_name=fast-${VARIANT} \
        --args.model_ckpt_id=$CKPT_STEP \
        --args.only-tasks="$TASKS" \
        --args.num-episodes=$NUM_EPISODES \
        --args.save-dir=runs/evaluation \
        $EVAL_EXTRA \
        2>&1 | tee $LOGDIR/eval_7k_${VARIANT}.log
    EVAL_EXIT=$?
    set -e

    # Print results
    RESULTS_DIR="runs/evaluation/fast-${VARIANT}/ckpt${CKPT_STEP}/seed42"
    echo ""
    echo "  === Results: $VARIANT ==="
    if [ -f "/app/$RESULTS_DIR/progress.json" ]; then
        cat /app/$RESULTS_DIR/progress.json
    else
        echo "  No progress.json found"
    fi

    # Kill server
    echo "  Stopping server..."
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    sleep 5

    if [ $EVAL_EXIT -eq 0 ]; then
        echo "  [PASS] $VARIANT (ckpt $CKPT_STEP)"
        PASSED=$((PASSED+1))
    else
        echo "  [FAIL] $VARIANT (exit code $EVAL_EXIT)"
        FAILED=$((FAILED+1))
        FAILED_LIST="$FAILED_LIST $VARIANT(eval-fail)"
    fi
done

echo ""
echo "============================================================"
echo "  Batch Eval @7K Complete"
echo "  $(date)"
echo "  Passed: $PASSED / ${#VARIANTS[@]}"
echo "  Failed: $FAILED"
if [ -n "$FAILED_LIST" ]; then
    echo "  Failed variants:$FAILED_LIST"
fi
echo "============================================================"
