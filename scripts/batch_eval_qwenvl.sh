#!/bin/bash
# Batch eval QwenVL symbolic variants.
# Thin wrapper around batch_eval.sh with QwenVL-specific defaults.
#
# Usage:
#   ./batch_eval_qwenvl.sh                           # quick eval, auto ckpt
#   ./batch_eval_qwenvl.sh --mode=full --seed=42     # full eval
#   ./batch_eval_qwenvl.sh --ckpt-step=1999          # specific checkpoint
#   ./batch_eval_qwenvl.sh --dry-run                 # print commands only

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

exec bash "${SCRIPT_DIR}/batch_eval.sh" \
    --ckpt-prefix=qwenvl \
    --variants=symbolic-simple-subgoal,symbolic-grounded-subgoal \
    --eval-extra="--args.use-qwenvl" \
    "$@"
