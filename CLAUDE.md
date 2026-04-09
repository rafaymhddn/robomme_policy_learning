# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the MME-VLA (Memory-Augmented Vision-Language-Action) Policy Learning repository, built on top of [OpenPi](https://github.com/Physical-Intelligence/openpi). It implements a family of memory-augmented VLA models for the RoboMME benchmark, supporting symbolic, perceptual, and recurrent memory mechanisms.

The project uses a dual-environment setup:
- **VLA training/inference**: Python 3.11 with `uv` package manager (JAX/Flax backend)
- **RoboMME simulator & VLM subgoal predictor**: Python 3.11 with `micromamba` (env name: `robomme`, PyTorch backend)

## Common Commands

### Environment Setup
```bash
# Install VLA training environment
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

# Install RoboMME simulator environment (separate)
git submodule update --init
micromamba create -n robomme python=3.11 -y
micromamba activate robomme
pip install -r examples/robomme/requirements.txt
pip install -e third_party/robomme_benchmark
pip install -e packages/openpi-client
```

### Training

The training entry point is `scripts/train.py`, invoked via `uv run scripts/train.py <config_name> [options]`. Two predefined configs exist: `pi05_baseline` and `mme_vla_suite` (defined in `src/mme_vla_suite/training/config.py`).

```bash
# Train pi0.5 baseline (no history, frozen vision encoder)
uv run scripts/train.py pi05_baseline \
  --exp-name=my_baseline --batch-size=64 --fsdp-devices=4 \
  --dataset-path=data/robomme_preprocessed_data

# Train MME-VLA variant (e.g., perceptual-framesamp-modul)
uv run scripts/train.py mme_vla_suite \
  --exp-name=perceptual-framesamp-modul_run1 --batch-size=64 --fsdp-devices=4 \
  --dataset-path=data/robomme_preprocessed_data \
  --model.use_history --model.history_config="perceptual-framesamp-modul.yaml"

# Resume training from last checkpoint
uv run scripts/train.py mme_vla_suite --exp-name=<name> --resume ...

# Overwrite existing checkpoint dir
uv run scripts/train.py mme_vla_suite --exp-name=<name> --overwrite ...
```

Key training CLI args (full list via `uv run scripts/train.py --help`):
- `--exp-name`: Experiment name, determines checkpoint directory
- `--batch-size`: Default 64 (mme_vla_suite) or 128 (pi05_baseline)
- `--num-train-steps`: Default 80,000 for pi05_baseline
- `--fsdp-devices`: Number of GPUs for FSDP sharding
- `--save-interval`: Checkpoint save interval (default 10,000)
- `--model.use_history`: Enable history/memory (MME-VLA only)
- `--model.history_config`: YAML filename from `src/mme_vla_suite/models/config/robomme/`
- `--wandb-enabled`: Enable W&B logging (default True)

Shell script wrappers are also available: `scripts/finetune_pi05_baseline.sh`, `scripts/finetune_mme_vla_suite.sh`.

For multi-GPU training with correct memory settings:
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
  uv run scripts/train.py mme_vla_suite \
  --exp-name=<name> --batch-size=64 --num-workers=4 --fsdp-devices=4 \
  --dataset-path=data/robomme_preprocessed_data \
  --model.use_history --model.history_config="<variant>.yaml"
```

### Evaluation

Evaluation uses a WebSocket-based client-server split across two processes (typically on separate GPUs):

```bash
# Integrated evaluation (auto-manages tmux sessions)
# Set MODEL_TYPE, SEED, CKPT_ID in the script first
bash scripts/eval.sh

# Manual: Terminal 0 - start policy server
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py \
  --seed=7 --port=8001 policy:checkpoint \
  --policy.dir=runs/ckpts/<config>/<model_type>/<ckpt_id> \
  --policy.config=<config>

# Manual: Terminal 1 - run RoboMME evaluation (micromamba activate robomme)
CUDA_VISIBLE_DEVICES=1 python examples/robomme/eval.py \
  --args.model_seed=7 --args.port=8001 \
  --args.policy_name=<model_type> --args.model_ckpt_id=79999
```

Key eval.py args (`examples/robomme/eval.py`):
- `--args.obs_horizon=16`: Streaming observation horizon
- `--args.max_steps=1300`: Max steps per episode
- `--args.num_episodes=50`: Number of eval episodes
- Subgoal predictor flags: `--args.use_oracle`, `--args.use_qwenvl`, `--args.use_memer`, `--args.use_gemini`
- `--args.subgoal_type`: `"simple_subgoal"` or `"grounded_subgoal"`
- Task filtering: `--args.only_tasks`, `--args.exclude_tasks`, `--args.re_eval_tasks`

If evaluation is interrupted, rerunning `scripts/eval.sh` auto-resumes from the generated `progress.json`.

### Data Preparation
```bash
# Generate preprocessed data from raw h5 files (2-3 hours)
uv run scripts/build_robomme_dataset.py --dataset_type robomme_pkl \
  --raw_data_path=data/robomme_data_h5 \
  --preprocessed_data_path=data/robomme_preprocessed_data

# Compute normalization statistics (required before training, ~3 min)
uv run scripts/compute_norm_stats.py --config-name mme_vla_suite \
  --repo-id robomme --dataset-path="data/robomme_preprocessed_data"
uv run scripts/compute_norm_stats.py --config-name pi05_baseline \
  --repo-id robomme --dataset-path="data/robomme_preprocessed_data"
```

### Development & Testing
```bash
# Lint (ruff: line-length 120, py311, excludes docker/, third_party/, transformers_replace/)
uv run ruff check src/ scripts/ packages/

# Format
uv run ruff format src/ scripts/ packages/

# Run all tests
uv run pytest

# Run a single test file or test
uv run pytest src/path/to/test_file.py
uv run pytest src/path/to/test_file.py::test_function_name
```

## Architecture

### Memory-Augmented VLA Architecture

The core integration system is in `src/mme_vla_suite/models/integration/history_pi0.py` (`HistoryPi0` class extending the Pi0.5 backbone). Three memory families:

1. **Symbolic Memory**: VLM-predicted subgoals as memory tokens
   - Configs: `symbolic-simple-subgoal.yaml`, `symbolic-grounded-subgoal.yaml`
   - Subgoal sources: Oracle, QwenVL, Gemini, MemER

2. **Perceptual Memory**: Visual history via frame sampling or token dropping
   - Configs: `perceptual-{framesamp,tokendrop}-{context,modul,expert}.yaml`
   - Integration types: `context` (concatenation), `modul` (modulation), `expert` (mixture-of-experts)

3. **Recurrent Memory**: TTT or RMT mechanisms
   - Configs: `recurrent-{ttt,rmt}-{context,modul,expert}.yaml`
   - Implementations: `src/mme_vla_suite/models/representation/ttt.py`, `rmt.py`

### History Config System

YAML configs in `src/mme_vla_suite/models/config/robomme/` follow naming: `<representation>-<memory_type>-<integration>.yaml`. Key parameters:
- `budget`: Total token budget (512)
- `streaming_obs_horizon`: Frames before memory operations (16)
- `integration_type`: `context`, `modulation`, or `expert`
- `representation_type`: `symbolic`, `perceptual`, or `recurrent`
- `memory_token_dim`: 2048 (symbolic) or 1024 (perceptual/recurrent)

### Weight Loading Chain

Training configs use a weight loader chain (see `src/openpi/training/weight_loaders.py` and `src/mme_vla_suite/training/config.py`):
- `CheckpointWeightLoader`: Loads from trained Pi0.5 checkpoints
- `PaliGemmaWeightLoader`: Loads official PaliGemma weights from GCS
- `MMEVLAWeightLoader`: Custom loader that merges base checkpoint with LoRA/memory-specific weights, filling missing keys from reference params

### Data Flow

1. **Raw Data**: h5 files → `data/robomme_data_h5/`
2. **Preprocessing**: `scripts/build_dataset.py` → pickle files + cached SigLIP features
3. **Training**: Custom dataloader in `src/mme_vla_suite/training/dataset.py` (chosen over LeRobot format to reduce CPU memory on HPC clusters)
4. **Checkpoints**: Saved to `runs/ckpts/<config>/<model_type>/`

### Key Directories

- `src/mme_vla_suite/`: MME-VLA code (follows OpenPi structure)
  - `models/integration/`: History integration with Pi0.5 backbone
  - `models/config/robomme/`: YAML configs for all memory variants
  - `models/representation/`: Memory mechanism implementations (TTT, RMT)
  - `policies/`: Policy wrappers with memory handling
  - `training/`: Training loop, dataloader, config (`config.py` has all predefined configs)
  - `shared/`: Shared utilities — `mem_buffer.py` (MemoryBuffer/MemoryBufferRecurrent), `posemb_3d.py` (3D sinusoidal positional embeddings), `data_utils.py` (token pooling), `siglip_tokenizer.py`
- `src/openpi/`: Upstream OpenPi code — minimize modifications here; treat changes as patches to upstream
- `examples/robomme/`: RoboMME simulator evaluation scripts
- `packages/openpi-client/`: WebSocket client for policy inference
- `scripts/`: Training, evaluation, data processing scripts

## Important Conventions

- **Environment Variables** (see `.env.example`):
  - `WANDB_API_KEY`, `WANDB_ENTITY`: Required for W&B logging (set in `~/.env`)
  - `OPENPI_DATA_HOME`: Points to data directory (set automatically by `docker-run.sh`)
  - `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`: Allows JAX to use more GPU memory (fixes OOM)
  - `CUDA_VISIBLE_DEVICES`: Required for multi-GPU separation between server/client
  - `GOOGLE_API_KEY`: Required when using Gemini for subgoal prediction

- **Config Naming**: `<representation_type>-<memory_type>-<integration_type>` (e.g., `perceptual-framesamp-modul`)

- **MODEL_TYPE values for evaluation**: `pi05_baseline`, `MemER`, `symbolic_simpleSG_oracle`, `symbolic_simpleSG_gemini`, `symbolic_simpleSG_qwenvl`, `symbolic_groundedSG_oracle`, `symbolic_groundedSG_gemini`, `symbolic_groundedSG_qwenvl`, `perceptual-framesamp-{context,modul,expert}`, `perceptual-tokendrop-{context,modul,expert}`, `recurrent-{rmt,ttt}-{context,modul,expert}`

- **Evaluation Results**: Saved to `runs/evaluation/<model_type>/ckpt<id>/seed<seed>/`. Aggregate with: `uv run scripts/compute_results.py`

## Docker Environment

All training and evaluation runs inside a Docker container managed by `docker-run.sh`.

```bash
# First-time: start the container (host-mounts repo into /app)
./docker-run.sh --start

# Enter an interactive shell (auto-activates /opt/venv, sources ~/.env)
./docker-run.sh

# Run a single command
./docker-run.sh scripts/batch_eval.sh --mode=quick --dry-run

# After Dockerfile changes: rebuild image
docker build -t robomme:latest .
```

**Container details**:
- Name: `robomme-dev`, Image: `robomme:latest`
- Code path: `/app` (host-mounted from repo directory)
- Data: `$DATA_HOST_PATH` → `/app/data/robomme_preprocessed_data`
- H5 raw data (read-only): `$H5_HOST_PATH` → `/app/data/robomme_data_h5`
- Runs: `$RUNS_HOST_PATH` → `/app/runs`
- Shared memory: `--shm-size=16g` (required for PyTorch dataloader workers)
- Credentials: `~/.env` → `/root/.env` (see `.env.example` for required vars)
- W&B: entity `$WANDB_ENTITY`, project `robomme`
- Python packages installed to `/opt/venv` (survives host-mount of `/app`)
- Both `/opt/venv` (uv/JAX) and `micromamba robomme` env are available inside the container
- **Post-start setup**: After recreating the container, run these one-time fixes:
  ```bash
  # Create nvcc stub for deepspeed compatibility
  docker exec robomme-dev bash -c 'mkdir -p /usr/local/cuda/bin && cat > /usr/local/cuda/bin/nvcc << "EOF"
  #!/bin/bash
  echo "nvcc: NVIDIA (R) Cuda compiler driver"
  echo "Cuda compilation tools, release 12.8, V12.8.61"
  EOF
  chmod +x /usr/local/cuda/bin/nvcc'
  # Install wandb in robomme env (not in base image)
  docker exec robomme-dev micromamba run -n robomme pip install wandb -q
  ```

---

## Troubleshooting

- **Vulkan fails**: See ManiSkill [docs](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html#vulkan). Fallback to CPU rendering: `os.environ['SAPIEN_RENDER_DEVICE'] = 'cpu'` and `os.environ['MUJOCO_GL'] = 'osmesa'`
- **Eval stops mid-run**: WebSocket can break on long-horizon tasks (e.g., VideoPlaceButton). Rerun `scripts/eval.sh` to auto-resume from `progress.json`
- **Re-evaluating with more episodes**: `eval.py` exits immediately if `log.json` exists in the save dir (the `while not os.path.exists(log.json)` guard). To run more episodes on a previously-completed checkpoint, use a different `--args.save-dir` (e.g., `runs/evaluation_quick`). Do NOT reuse the same dir — it will silently no-op.
- **CUDA OOM during training**: Set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`
- **Norm stats are a prerequisite**: `compute_norm_stats.py` must run once per config before first training. Training fails without them.
- **Eval uses tmux**: `scripts/eval.sh` auto-creates tmux sessions. Check for existing sessions before re-running to avoid conflicts.
- **Symbolic memory evaluation**: Requires extra eval args specifying the subgoal source. See the mapping table in `scripts/eval.sh` for the correct combination of `--args.use-oracle/qwenvl/gemini/memer` and `--args.subgoal-type`.
- **`pi05_baseline` config name**: This config name is distinct from `mme_vla_suite` and must match in `compute_norm_stats.py`, `serve_policy.py --policy.config`, and checkpoint paths.
- **Ruff import style**: `force-single-line = true` — every import must be on its own line.
- **numpy pinned**: `numpy < 2.0` is pinned in `pyproject.toml`; don't upgrade.

## Batch Evaluation

```bash
# Quick eval (4 tasks, 10 episodes) — all 11 variants
./docker-run.sh scripts/batch_eval.sh --mode=quick

# Full eval (16 tasks, 5 episodes) with specific seed
./docker-run.sh scripts/batch_eval.sh --mode=full --seed=42

# QwenVL symbolic variants
./docker-run.sh scripts/batch_eval_qwenvl.sh --mode=full --seed=42

# Dry run — print commands without executing
./docker-run.sh scripts/batch_eval.sh --dry-run --mode=full
```

See `scripts/batch_eval.sh --help` for all flags: `--ckpt-step`, `--variants`, `--start-from`, `--ckpt-prefix`, etc.

## Downloads

- **Training Data**: `git clone git@hf.co:Yinpei/robomme_data_h5 data/robomme_data_h5`
- **Pretrained Pi0.5**: `uv run scripts/download_pi05_base.py`
- **Vision Encoder**: `git clone git@hf.co:Yinpei/pi05_vision_encoder $OPENPI_DATA_HOME`
- **Fine-tuned Models**: `git clone git@hf.co:Yinpei/mme_vla_suite runs/ckpts/mme_vla_suite`
- **Unzip checkpoints**: `uv run scripts/unzip_ckpt.py runs/ckpts`
