#!/bin/bash
# Sequential RoboMME Willow driver
# Usage: ./run_willow_variants.sh [dataset_path] [overfit_steps] [train_steps] [overfit_batch] [train_batch] [num_episodes]
# Defaults: dataset=/app/data/robomme_preprocessed_data, overfit=200, train=2000, batches=8/16, eval episodes=10

set -eo pipefail

DATASET=${1:-/app/data/robomme_preprocessed_data}
OVERFIT_STEPS=${2:-200}
TRAIN_STEPS=${3:-2000}
OVERFIT_BATCH=${4:-8}
TRAIN_BATCH=${5:-16}
NUM_EPISODES=${6:-10}

cd /app
source /root/.env
export OPENPI_DATA_HOME=/app
export PYTHONPATH=/app/src
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_PROJECT=robomme
export WANDB_ENTITY="${WANDB_ENTITY:?Set WANDB_ENTITY in ~/.env}"

LOGDIR=logs
mkdir -p "$LOGDIR"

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

run_symbolic_eval() {
  local variant="$1"
  local subgoal_type="$2"
  local port="$3"
  local ckpt_step="$4"
  local server_log="$LOGDIR/serve_${variant}.log"
  local eval_log="$LOGDIR/eval_${variant}.log"

  echo "Starting symbolic eval for $variant on port $port"
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_policy.py \
    --seed=42 --port="$port" \
    policy:checkpoint \
    --policy.dir="runs/ckpts/mme_vla_suite/fast-${variant}/${ckpt_step}" \
    --policy.config=mme_vla_suite \
    2>&1 | tee "$server_log" &
  local server_pid=$!

  echo "Waiting for policy server..."
  for i in $(seq 1 120); do
    if lsof -i:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
      break
    fi
    if ! kill -0 "$server_pid" >/dev/null 2>&1; then
      echo "ERROR: symbolic server died for $variant"
      wait "$server_pid" 2>/dev/null || true
      return 1
    fi
    sleep 1
  done

  micromamba run -n robomme python examples/robomme/eval.py \
    --args.model_seed=42 \
    --args.port="$port" \
    --args.policy_name="$variant" \
    --args.model_ckpt_id="$ckpt_step" \
    --args.only-tasks="BinFill,ButtonUnmask,PickHighlight,MoveCube" \
    --args.num-episodes="$NUM_EPISODES" \
    --args.use-oracle \
    --args.subgoal-type="$subgoal_type" \
    --args.save-dir=runs/evaluation \
    2>&1 | tee "$eval_log"

  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}

for variant in "${VARIANTS[@]}"; do
  echo ""
  echo "============================================================"
  echo "Variant: $variant"
  echo "============================================================"

  if [[ "$variant" == symbolic-* ]]; then
    subgoal_type="simple_subgoal"
    if [[ "$variant" == *grounded* ]]; then
      subgoal_type="grounded_subgoal"
    fi

    if ! bash scripts/fast_experiment.sh "$variant" overfit "$DATASET" "$OVERFIT_STEPS" "$TRAIN_STEPS" "$OVERFIT_BATCH" "$TRAIN_BATCH" "$NUM_EPISODES"; then
      echo "Overfit failed for $variant; continuing with next variant"
      continue
    fi

    if ! bash scripts/fast_experiment.sh "$variant" train "$DATASET" "$OVERFIT_STEPS" "$TRAIN_STEPS" "$OVERFIT_BATCH" "$TRAIN_BATCH" "$NUM_EPISODES"; then
      echo "Training failed for $variant; continuing with next variant"
      continue
    fi

    port=$((8011 + RANDOM % 1000))
    if ! run_symbolic_eval "$variant" "$subgoal_type" "$port" "$TRAIN_STEPS"; then
      echo "Eval failed for $variant; continuing with next variant"
      continue
    fi
  else
    if ! bash scripts/fast_experiment.sh "$variant" both "$DATASET" "$OVERFIT_STEPS" "$TRAIN_STEPS" "$OVERFIT_BATCH" "$TRAIN_BATCH" "$NUM_EPISODES"; then
      echo "Variant failed: $variant"
      continue
    fi
  fi

  echo "Done: $variant"
done

echo ""
echo "All variants processed. Review logs in $LOGDIR/"
