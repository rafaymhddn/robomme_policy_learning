#!/bin/bash
# Fast eval on 4 representative tasks (Blackwell/willow)
# Usage: ./fast_eval.sh <variant> [ckpt_step] [port] [num_episodes]
#
# Example:
#   ./fast_eval.sh recurrent-rmt-context 2000
#   ./fast_eval.sh recurrent-ttt-modul 500 8012 10
#   ./fast_eval.sh perceptual-framesamp-modul 79999 8011 10

set -eo pipefail

VARIANT=${1:?Usage: $0 <variant> [ckpt_step] [port] [num_episodes]}
CKPT_STEP=${2:-2000}
PORT=${3:-8011}
NUM_EPISODES=${4:-10}

# Use fast-trained checkpoint or pre-trained
CKPT_DIR="runs/ckpts/mme_vla_suite/fast-${VARIANT}/${CKPT_STEP}"
if [ ! -d "/app/$CKPT_DIR" ]; then
    # Try pre-trained checkpoint path
    CKPT_DIR="runs/ckpts/mme_vla_suite/${VARIANT}/${CKPT_STEP}"
fi

if [ ! -d "/app/$CKPT_DIR" ]; then
    echo "ERROR: Checkpoint not found at /app/$CKPT_DIR"
    echo "Available:"
    ls /app/runs/ckpts/mme_vla_suite/*${VARIANT}*/ 2>/dev/null || echo "  none"
    exit 1
fi

cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src

TASKS="BinFill,ButtonUnmask,PickHighlight,MoveCube"
LOGDIR=logs
mkdir -p $LOGDIR

echo "=== Fast Eval: $VARIANT (ckpt $CKPT_STEP, port $PORT, episodes $NUM_EPISODES) ==="
echo "Checkpoint: $CKPT_DIR"
echo "Tasks: $TASKS"

# Ensure history_config.txt exists
HISTORY_CONFIG_DIR=$(dirname $CKPT_DIR)
if [ ! -f "/app/$HISTORY_CONFIG_DIR/history_config.txt" ]; then
    echo "${VARIANT}.yaml" > "/app/$HISTORY_CONFIG_DIR/history_config.txt"
    echo "Created history_config.txt: ${VARIANT}.yaml"
fi

# Start policy server in background
echo "Starting policy server on port $PORT..."
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_policy.py \
  --seed=42 --port=$PORT \
  policy:checkpoint \
  --policy.dir=$CKPT_DIR \
  --policy.config=mme_vla_suite \
  2>&1 | tee $LOGDIR/serve_fast_${VARIANT}.log &
SERVER_PID=$!

# Wait for server to be ready (check port)
echo "Waiting for server to load model..."
for i in $(seq 1 120); do
    if lsof -i:$PORT -sTCP:LISTEN > /dev/null 2>&1; then
        echo "Server ready after ${i}s"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "ERROR: Server died. Check $LOGDIR/serve_fast_${VARIANT}.log"
        exit 1
    fi
    sleep 1
done

# Run eval on 4 tasks
echo "Running eval on: $TASKS"
micromamba run -n robomme python examples/robomme/eval.py \
  --args.model_seed=42 \
  --args.port=$PORT \
  --args.policy_name=fast-${VARIANT} \
  --args.model_ckpt_id=$CKPT_STEP \
  --args.only-tasks="$TASKS" \
  --args.num-episodes=$NUM_EPISODES \
  --args.save-dir=runs/evaluation \
  2>&1 | tee $LOGDIR/eval_fast_${VARIANT}.log

# Print results
RESULTS_DIR="runs/evaluation/fast-${VARIANT}/ckpt${CKPT_STEP}/seed42"
echo ""
echo "=== Results ==="
cat /app/$RESULTS_DIR/progress.json 2>/dev/null || echo "No progress.json found"

# Cleanup server
echo "Stopping server..."
kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null

echo ""
echo "=== Eval Complete: $VARIANT ==="
