#!/usr/bin/env bash
# robomme_policy_learning dev container
#
# Usage:
#   ./docker-run.sh              # interactive shell
#   ./docker-run.sh --start      # create container (run once)
#   ./docker-run.sh <command>    # run a command
#
# Environment variables (override defaults via export or ~/.env):
#   CONTAINER_NAME  — default: robomme-dev
#   IMAGE_NAME      — default: robomme:latest
#   DATA_HOST_PATH  — default: /home/data/robomme_policy_learning_data/robomme_preprocessed_data
#   RUNS_HOST_PATH  — default: /home/data/robomme_policy_learning_data/runs
#   H5_HOST_PATH    — default: /home/data/robomme_policy_learning_data/robomme_data_h5_extracted
#   PORT            — default: 8002
#   SHM_SIZE        — default: 16g

set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-robomme-dev}"
IMAGE_NAME="${IMAGE_NAME:-robomme:latest}"
WORKDIR="/app"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_HOST_PATH="${DATA_HOST_PATH:-/home/data/robomme_policy_learning_data/robomme_preprocessed_data}"
RUNS_HOST_PATH="${RUNS_HOST_PATH:-/home/data/robomme_policy_learning_data/runs}"
H5_HOST_PATH="${H5_HOST_PATH:-/home/data/robomme_policy_learning_data/robomme_data_h5_extracted}"
ENV_FILE="$HOME/.env"
PORT="${PORT:-8002}"
SHM_SIZE="${SHM_SIZE:-16g}"

STARSHIP_BIN="/usr/local/bin/starship"
STARSHIP_CONFIG="$HOME/.config/starship.toml"

# --start: create and start the container
if [ "${1:-}" = "--start" ]; then
  if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "Container '${CONTAINER_NAME}' already exists. To recreate: docker rm -f ${CONTAINER_NAME} && $0 --start"
    exit 1
  fi

  echo "Starting container ${CONTAINER_NAME} from image ${IMAGE_NAME}..."
  MOUNT_ARGS=("-v" "${REPO_DIR}:/app")
  [ -f "${ENV_FILE}" ] && MOUNT_ARGS+=("-v" "${ENV_FILE}:/root/.env:ro")
  [ -n "${DATA_HOST_PATH}" ] && [ -d "${DATA_HOST_PATH}" ] && MOUNT_ARGS+=("-v" "${DATA_HOST_PATH}:/app/data/robomme_preprocessed_data")
  [ -n "${RUNS_HOST_PATH}" ] && [ -d "${RUNS_HOST_PATH}" ] && MOUNT_ARGS+=("-v" "${RUNS_HOST_PATH}:/app/runs")
  [ -n "${H5_HOST_PATH}" ] && [ -d "${H5_HOST_PATH}" ] && MOUNT_ARGS+=("-v" "${H5_HOST_PATH}:/app/data/robomme_data_h5:ro")

  if docker run -d --gpus all \
    --name "${CONTAINER_NAME}" \
    --shm-size="${SHM_SIZE}" \
    "${MOUNT_ARGS[@]}" \
    -p "${PORT}:${PORT}" \
    "${IMAGE_NAME}" sleep infinity; then
    echo "Container started. Run $0 to enter."
  else
    echo "ERROR: Failed to start container. Try: docker build -t ${IMAGE_NAME} ."
    exit 1
  fi
  exit 0
fi

# Copy Starship prompt if available
[ -x "${STARSHIP_BIN}" ] && docker cp "${STARSHIP_BIN}" "${CONTAINER_NAME}:/usr/local/bin/starship" 2>/dev/null || true
[ -f "${STARSHIP_CONFIG}" ] && {
  docker exec "${CONTAINER_NAME}" mkdir -p /root/.config 2>/dev/null || true
  docker cp "${STARSHIP_CONFIG}" "${CONTAINER_NAME}:/root/.config/starship.toml" 2>/dev/null || true
}

# Shell init
docker exec "${CONTAINER_NAME}" bash -c 'cat > /root/.bashrc_docker << "RCFILE"
[ -f /root/.env ] && source /root/.env
[ -d /app/.venv ] && source /app/.venv/bin/activate
command -v starship &>/dev/null && eval "$(starship init bash)"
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
  --env UV_PYTHON_DOWNLOADS=automatic"

if [ $# -gt 0 ]; then
  docker exec -it $COMMON_OPTS "${CONTAINER_NAME}" \
    bash --rcfile /root/.bashrc_docker -c 'exec "$@"' _ "$@"
else
  docker exec -it $COMMON_OPTS "${CONTAINER_NAME}" \
    bash --rcfile /root/.bashrc_docker -i
fi
