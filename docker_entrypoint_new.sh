#!/usr/bin/env bash
# Interactive shell into the mme-vla-dev container (mme_vla:cuda12.8 image).
#
# Usage:
#   ./docker_entrypoint_new.sh              # bash shell with .venv + PYTHONPATH set
#   ./docker_entrypoint_new.sh <command>    # run a single command
#   ./docker_entrypoint_new.sh --start      # create and start the container (run once)
#
# Data mount strategy:
#   The repo is bind-mounted at /app. Preprocessed data from the HDD is overlaid
#   at /app/data/robomme_preprocessed_data (read-only). All scripts should use
#   --dataset-path=/app/data/robomme_preprocessed_data (or the relative
#   data/robomme_preprocessed_data when CWD=/app).

CONTAINER_NAME="mme-vla-dev"
IMAGE_NAME="mme_vla:cuda12.8"
WORKDIR="/app"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_HOST_PATH="/home/data/robomme_policy_learning_data/robomme_preprocessed_data"
RUNS_HOST_PATH="/home/data/robomme_policy_learning_data/runs"
ENV_FILE="$HOME/.env"

STARSHIP_BIN="/usr/local/bin/starship"
STARSHIP_CONFIG="$HOME/.config/starship.toml"

# --start: create and start the container (run once after docker build)
if [ "$1" = "--start" ]; then
  if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "Container '${CONTAINER_NAME}' already exists. To recreate: docker rm -f ${CONTAINER_NAME} && $0 --start"
    exit 1
  fi
  echo "Starting container ${CONTAINER_NAME} from image ${IMAGE_NAME}..."
  if docker run -d --gpus all \
    --name "${CONTAINER_NAME}" \
    -v "${ENV_FILE}:/root/.env" \
    -v "${REPO_DIR}:/app" \
    -v "${DATA_HOST_PATH}:/app/data/robomme_preprocessed_data:ro" \
    -v "${RUNS_HOST_PATH}:/app/runs" \
    -p "${PORT:-8002}:${PORT:-8002}" \
    "${IMAGE_NAME}" sleep infinity; then
    echo "Container started. Run ./docker_entrypoint_new.sh to enter."
  else
    echo "ERROR: Failed to start container. Is the image built? Try: docker build -t ${IMAGE_NAME} ."
    exit 1
  fi
  exit 0
fi

if [ -x "${STARSHIP_BIN}" ]; then
  docker cp "${STARSHIP_BIN}" "${CONTAINER_NAME}:/usr/local/bin/starship" 2>/dev/null
fi

if [ -f "${STARSHIP_CONFIG}" ]; then
  docker exec "${CONTAINER_NAME}" mkdir -p /root/.config 2>/dev/null
  docker cp "${STARSHIP_CONFIG}" "${CONTAINER_NAME}:/root/.config/starship.toml" 2>/dev/null
fi

docker exec "${CONTAINER_NAME}" bash -c 'cat > /root/.bashrc_docker << "RCFILE"
[ -f /root/.env ] && source /root/.env
source /app/.venv/bin/activate
if command -v starship &>/dev/null; then
  eval "$(starship init bash)"
fi
RCFILE
' 2>/dev/null

COMMON_OPTS="-w ${WORKDIR} \
  --env PYTHONPATH=/app/src \
  --env OPENPI_DATA_HOME=/app \
  --env NVIDIA_VISIBLE_DEVICES=all \
  --env NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility,video \
  --env SAPIEN_RENDER_DEVICE=cuda \
  --env XDG_RUNTIME_DIR=/tmp/runtime-root \
  --env UV_LINK_MODE=copy \
  --env UV_COMPILE_BYTECODE=1 \
  --env UV_PYTHON_DOWNLOADS=automatic \
  --env STARSHIP_SHELL=bash \
  --env STARSHIP_CONFIG=/root/.config/starship.toml"

if [ $# -gt 0 ]; then
  docker exec -it $COMMON_OPTS \
    "${CONTAINER_NAME}" \
    bash --rcfile /root/.bashrc_docker -c 'exec "$@"' _ "$@"
else
  docker exec -it $COMMON_OPTS \
    "${CONTAINER_NAME}" \
    bash --rcfile /root/.bashrc_docker -i
fi
