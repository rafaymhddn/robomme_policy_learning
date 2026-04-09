#!/bin/bash
# Unified batch evaluation for all RoboMME model variants.
#
# Usage:
#   ./batch_eval.sh                                    # quick eval, all 11 variants, auto ckpt
#   ./batch_eval.sh --mode=full --seed=42              # full eval (16 tasks)
#   ./batch_eval.sh --ckpt-step=6999 --num-episodes=3  # specific checkpoint
#   ./batch_eval.sh --start-from=perceptual-framesamp-modul  # resume
#   ./batch_eval.sh --variants=perceptual-framesamp-modul,recurrent-ttt-context
#   ./batch_eval.sh --dry-run --mode=full              # print commands only
#   ./batch_eval.sh --ckpt-prefix=qwenvl --eval-extra="--args.use-qwenvl" \
#                   --variants=symbolic-simple-subgoal,symbolic-grounded-subgoal

set -eo pipefail

# === Defaults ===
MODE="quick"
CKPT_STEP="auto"
SEED=42
NUM_EPISODES=""
SAVE_DIR=""
START_FROM=""
VARIANTS_OVERRIDE=""
EVAL_EXTRA=""
DRY_RUN=false
PORT=${PORT:-8011}
CKPT_PREFIX="fast"

# === Parse args ===
for arg in "$@"; do
  case $arg in
    --mode=*)        MODE="${arg#*=}" ;;
    --ckpt-step=*)   CKPT_STEP="${arg#*=}" ;;
    --seed=*)        SEED="${arg#*=}" ;;
    --num-episodes=*)NUM_EPISODES="${arg#*=}" ;;
    --save-dir=*)    SAVE_DIR="${arg#*=}" ;;
    --start-from=*)  START_FROM="${arg#*=}" ;;
    --variants=*)    VARIANTS_OVERRIDE="${arg#*=}" ;;
    --eval-extra=*)  EVAL_EXTRA="${arg#*=}" ;;
    --ckpt-prefix=*) CKPT_PREFIX="${arg#*=}" ;;
    --dry-run)       DRY_RUN=true ;;
    --port=*)        PORT="${arg#*=}" ;;
    *)               echo "Unknown arg: $arg"; exit 1 ;;
  esac
done

# === Task lists ===
TASKS_QUICK="BinFill,ButtonUnmask,PickHighlight,MoveCube"
TASKS_FULL="BinFill,StopCube,PickXtimes,SwingXtimes,ButtonUnmask,VideoUnmask,VideoUnmaskSwap,ButtonUnmaskSwap,PickHighlight,VideoRepick,VideoPlaceButton,VideoPlaceOrder,MoveCube,InsertPeg,PatternLock,RouteStick"

if [ "$MODE" = "full" ]; then
  TASKS="$TASKS_FULL"
  NUM_EPISODES="${NUM_EPISODES:-5}"
  SAVE_DIR="${SAVE_DIR:-runs/evaluation}"
else
  TASKS="$TASKS_QUICK"
  NUM_EPISODES="${NUM_EPISODES:-10}"
  SAVE_DIR="${SAVE_DIR:-runs/evaluation_quick}"
fi

# === Variant list ===
DEFAULT_VARIANTS=(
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

if [ -n "$VARIANTS_OVERRIDE" ]; then
  IFS=',' read -ra VARIANTS <<< "$VARIANTS_OVERRIDE"
else
  VARIANTS=("${DEFAULT_VARIANTS[@]}")
fi

# Symbolic variants need oracle + subgoal_type
declare -A SUBGOAL_TYPE
SUBGOAL_TYPE["symbolic-simple-subgoal"]="simple_subgoal"
SUBGOAL_TYPE["symbolic-grounded-subgoal"]="grounded_subgoal"

# === Resume support ===
SKIP=true
if [ -z "$START_FROM" ]; then
  SKIP=false
fi

# === Environment ===
cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src
LOGDIR=/app/logs/eval_campaign
mkdir -p $LOGDIR

echo "============================================================"
echo "  RoboMME Batch Eval (${MODE})"
echo "  $(date)"
echo "  Variants: ${#VARIANTS[@]} | Prefix: ${CKPT_PREFIX}"
echo "  Tasks: $(echo $TASKS | tr ',' ' ' | wc -w) | Episodes: $NUM_EPISODES | Seed: $SEED"
echo "  Checkpoint: ${CKPT_STEP} | Save: ${SAVE_DIR}"
if [ -n "$EVAL_EXTRA" ]; then
  echo "  Extra args: $EVAL_EXTRA"
fi
if $DRY_RUN; then
  echo "  *** DRY RUN — commands printed, not executed ***"
fi
echo "============================================================"

PASSED=0
FAILED=0
FAILED_LIST=""

for VARIANT in "${VARIANTS[@]}"; do
    if $SKIP; then
        if [ "$VARIANT" = "$START_FROM" ]; then
            SKIP=false
        else
            echo "[SKIP] $VARIANT (resuming from $START_FROM)"
            continue
        fi
    fi

    # Resolve checkpoint step
    CKPT_PARENT="/app/runs/ckpts/mme_vla_suite/${CKPT_PREFIX}-${VARIANT}"
    if [ "$CKPT_STEP" = "auto" ]; then
        RESOLVED_STEP=$(ls -d "${CKPT_PARENT}"/[0-9]* 2>/dev/null | xargs -I{} basename {} | sort -n | tail -1)
    else
        RESOLVED_STEP="$CKPT_STEP"
    fi

    if [ -z "$RESOLVED_STEP" ]; then
        echo "[WARN] No checkpoint found for ${CKPT_PREFIX}-$VARIANT — skipping"
        FAILED=$((FAILED+1))
        FAILED_LIST="$FAILED_LIST $VARIANT(no-ckpt)"
        continue
    fi

    CKPT_DIR="runs/ckpts/mme_vla_suite/${CKPT_PREFIX}-${VARIANT}/${RESOLVED_STEP}"

    echo ""
    echo "============================================================"
    echo "  [$((PASSED+FAILED+1))/${#VARIANTS[@]}] ${CKPT_PREFIX}-$VARIANT"
    echo "  Checkpoint: step $RESOLVED_STEP"
    echo "  $(date)"
    echo "============================================================"

    # Ensure history_config.txt exists
    if [ ! -f "${CKPT_PARENT}/history_config.txt" ]; then
        echo "${VARIANT}.yaml" > "${CKPT_PARENT}/history_config.txt"
        echo "  Created history_config.txt: ${VARIANT}.yaml"
    fi

    # Build eval args — symbolic variants need oracle + subgoal_type (unless overridden by EVAL_EXTRA)
    VARIANT_EVAL_EXTRA="$EVAL_EXTRA"
    if [[ -n "${SUBGOAL_TYPE[$VARIANT]}" ]] && [[ "$EVAL_EXTRA" != *"--args.use-"* ]]; then
        VARIANT_EVAL_EXTRA="--args.use-oracle --args.subgoal-type=${SUBGOAL_TYPE[$VARIANT]}"
        echo "  Symbolic variant: oracle + subgoal_type=${SUBGOAL_TYPE[$VARIANT]}"
    elif [[ -n "${SUBGOAL_TYPE[$VARIANT]}" ]] && [[ "$EVAL_EXTRA" == *"--args.use-"* ]]; then
        VARIANT_EVAL_EXTRA="$EVAL_EXTRA --args.subgoal-type=${SUBGOAL_TYPE[$VARIANT]}"
        echo "  Symbolic variant: custom source + subgoal_type=${SUBGOAL_TYPE[$VARIANT]}"
    fi

    if $DRY_RUN; then
        echo "  [DRY RUN] serve: CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_policy.py --seed=$SEED --port=$PORT policy:checkpoint --policy.dir=$CKPT_DIR --policy.config=mme_vla_suite"
        echo "  [DRY RUN] eval:  micromamba run -n robomme python examples/robomme/eval.py --args.model_seed=$SEED --args.port=$PORT --args.policy_name=${CKPT_PREFIX}-${VARIANT} --args.model_ckpt_id=$RESOLVED_STEP --args.only-tasks=$TASKS --args.num-episodes=$NUM_EPISODES --args.save-dir=$SAVE_DIR $VARIANT_EVAL_EXTRA"
        PASSED=$((PASSED+1))
        continue
    fi

    # Start policy server
    echo "  Starting policy server on port $PORT..."
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_policy.py \
        --seed=$SEED --port=$PORT \
        policy:checkpoint \
        --policy.dir=$CKPT_DIR \
        --policy.config=mme_vla_suite \
        > $LOGDIR/serve_${CKPT_PREFIX}_${VARIANT}_s${SEED}.log 2>&1 &
    SERVER_PID=$!

    # Wait for server (up to 180s)
    echo "  Waiting for server..."
    SERVER_READY=false
    for i in $(seq 1 180); do
        if (echo > /dev/tcp/localhost/$PORT) 2>/dev/null; then
            echo "  Server ready after ${i}s"
            SERVER_READY=true
            break
        fi
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            echo "  [ERROR] Server died. Log tail:"
            tail -20 $LOGDIR/serve_${CKPT_PREFIX}_${VARIANT}_s${SEED}.log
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
    echo "  Running eval ($MODE: $(echo $TASKS | tr ',' ' ' | wc -w) tasks x $NUM_EPISODES episodes)..."
    set +e
    micromamba run -n robomme python examples/robomme/eval.py \
        --args.model_seed=$SEED \
        --args.port=$PORT \
        --args.policy_name=${CKPT_PREFIX}-${VARIANT} \
        --args.model_ckpt_id=$RESOLVED_STEP \
        --args.only-tasks="$TASKS" \
        --args.num-episodes=$NUM_EPISODES \
        --args.save-dir=$SAVE_DIR \
        $VARIANT_EVAL_EXTRA \
        2>&1 | tee $LOGDIR/eval_${CKPT_PREFIX}_${VARIANT}_s${SEED}.log
    EVAL_EXIT=$?
    set -e

    # Print results
    RESULTS_BASE="$SAVE_DIR/${CKPT_PREFIX}-${VARIANT}/ckpt${RESOLVED_STEP}/seed${SEED}"
    echo ""
    echo "  === Results: ${CKPT_PREFIX}-$VARIANT ==="
    for rdir in "/app/$RESULTS_BASE" "/app/$RESULTS_BASE/oracle" "/app/$RESULTS_BASE/qwenvl"; do
        if [ -f "$rdir/log.json" ]; then
            cat "$rdir/log.json"
            break
        fi
    done

    # Kill server
    echo "  Stopping server..."
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    sleep 5

    if [ $EVAL_EXIT -eq 0 ]; then
        echo "  [PASS] ${CKPT_PREFIX}-$VARIANT (ckpt $RESOLVED_STEP)"
        PASSED=$((PASSED+1))
    else
        echo "  [FAIL] ${CKPT_PREFIX}-$VARIANT (exit code $EVAL_EXIT)"
        FAILED=$((FAILED+1))
        FAILED_LIST="$FAILED_LIST $VARIANT(eval-fail)"
    fi
done

echo ""
echo "============================================================"
echo "  Batch Eval Complete (${MODE})"
echo "  $(date)"
echo "  Passed: $PASSED / ${#VARIANTS[@]}"
echo "  Failed: $FAILED"
if [ -n "$FAILED_LIST" ]; then
    echo "  Failed variants:$FAILED_LIST"
fi
echo "============================================================"
