FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    ffmpeg \
    git \
    libegl1 \
    tmux \
    libgl1 \
    libglib2.0-0 \
    libvulkan1 \
    vulkan-tools \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /uvx /bin/

WORKDIR /app

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=automatic \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONPATH=/app/src \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility,video \
    SAPIEN_RENDER_DEVICE=cuda \
    XDG_RUNTIME_DIR=/tmp/runtime-root

RUN mkdir -p "${XDG_RUNTIME_DIR}" /app/runs /app/data /app/logs

# Copy project metadata and lockfile first for layer caching.
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY packages ./packages
COPY third_party ./third_party

# Install dependencies into /opt/venv (survives host-mount of /app).
# Note: --no-dev excluded, pytest is imported at module level by upstream code.
RUN uv sync --frozen --no-install-project --python 3.11

# Copy remaining source code (changes more often, after dep install layer).
COPY src ./src
COPY docs ./docs
COPY scripts ./scripts
COPY examples ./examples

# Install micromamba and set up a dedicated robomme env for evaluation.
# This is only for evaluation, not for training.
# You can comment out this section if you don't need to evaluate the policies.
RUN curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba -O > /usr/local/bin/micromamba \
    && chmod +x /usr/local/bin/micromamba \
    && micromamba create -y -n robomme python=3.11 \
    && micromamba run -n robomme pip install -r examples/robomme/requirements.txt \
    && micromamba run -n robomme pip install -e third_party/robomme_benchmark \
    && micromamba run -n robomme pip install -e packages/openpi-client

CMD ["sleep", "infinity"]

