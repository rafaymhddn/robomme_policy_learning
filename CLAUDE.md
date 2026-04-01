# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the MME-VLA (Memory-Augmented Vision-Language-Action) Policy Learning repository, built on top of [OpenPi](https://github.com/Physical-Intelligence/openpi). It implements a family of memory-augmented VLA models for the RoboMME benchmark, supporting symbolic, perceptual, and recurrent memory mechanisms.

The project uses a dual-environment setup:
- **VLA training/inference**: Python 3.11 with `uv` package manager
- **RoboMME simulator & VLM subgoal predictor**: Python 3.11 with `micromamba` (env name: `robomme`)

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

### Data Preparation
```bash
# Generate preprocessed data from raw h5 files (2-3 hours)
uv run scripts/build_robomme_dataset.py --dataset_type robomme_pkl \
  --raw_data_path=data/robomme_data_h5 \
  --preprocessed_data_path=data/robomme_preprocessed_data

# Compute normalization statistics (required before training)
uv run scripts/compute_norm_stats.py --config-name mme_vla_suite \
  --repo-id robomme --dataset-path="data/robomme_preprocessed_data"
uv run scripts/compute_norm_stats.py --config-name pi05_baseline \
  --repo-id robomme --dataset-path="data/robomme_preprocessed_data"

# Generate VLM subgoal predictor training data (optional)
uv run scripts/build_robomme_dataset.py --dataset_type vlm_subgoal_qwenvl \
  --raw_data_path=<h5_dir> --preprocessed_data_path=<target_dir>
```

### Training
```bash
# Train π₀.₅ baseline (no history, frozen vision encoder)
bash scripts/finetune_pi05_baseline.sh

# Train MME-VLA policies (set MME_VLA_TYPE variant)
bash scripts/finetune_mme_vla_suite.sh

# Train VLM subgoal predictor (in robomme env)
micromamba activate robomme
bash scripts/finetune_vlm_subgoal_predictor.sh
```

### Evaluation
```bash
# Integrated evaluation (auto-manages tmux sessions)
# Set MODEL_TYPE, SEED, CKPT_ID in the script first
bash scripts/eval.sh

# Manual evaluation (two terminals)
# Terminal 0 - start policy server
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py \
  --seed=7 --port=8001 policy:checkpoint \
  --policy.dir=runs/ckpts/<config>/<model_type>/<ckpt_id> \
  --policy.config=<config>

# Terminal 1 - run RoboMME evaluation
micromamba activate robomme
CUDA_VISIBLE_DEVICES=1 python examples/robomme/eval.py \
  --args.model_seed=7 --args.port=8001 \
  --args.policy_name=<model_type> --args.model_ckpt_id=79999
```

### Development & Testing
```bash
# Run linting (ruff configured with line-length 120, target py311)
uv run ruff check src/ scripts/ packages/

# Run tests
uv run pytest src/ scripts/ packages/

# Format code
uv run ruff format src/ scripts/ packages/
```

## Architecture

### Memory-Augmented VLA Architecture

The core innovation is the history integration system in `src/mme_vla_suite/models/integration/history_pi0.py`. This extends the π₀.₅ backbone with three memory types:

1. **Symbolic Memory**: Uses VLM-predicted subgoals (simple or grounded) as symbolic memory tokens
   - Config: `symbolic-simple-subgoal.yaml`, `symbolic-grounded-subgoal.yaml`
   - Subgoal sources: Oracle (ground truth), QwenVL, Gemini, MemER

2. **Perceptual Memory**: Processes visual history directly through frame sampling or token dropping
   - Config: `perceptual-framesamp-{context,modul,expert}.yaml`
   - Config: `perceptual-tokendrop-{context,modul,expert}.yaml`
   - Integration types: `context` (concatenation), `modul` (modulation), `expert` (mixture-of-experts)

3. **Recurrent Memory**: Uses recurrent memory mechanisms (TTT or RMT)
   - Config: `recurrent-ttt-{context,modul,expert}.yaml`
   - Config: `recurrent-rmt-{context,modul,expert}.yaml`
   - Files: `src/mme_vla_suite/models/representation/ttt.py`, `rmt.py`

### History Config System

All MME-VLA variants are configured via YAML files in `src/mme_vla_suite/models/config/robomme/`. Key parameters:
- `budget`: Total token budget (512)
- `streaming_obs_horizon`: Frames to accumulate before memory operations (16)
- `integration_type`: How memory integrates with policy (`context`, `modul`, `expert`)
- `representation_type`: Memory type (`symbolic`, `perceptual`, `recurrent`)
- `memory_token_dim`: Dimension of memory tokens (2048)

### Client-Server Evaluation Architecture

Evaluation uses a WebSocket-based client-server split:
- **Server** (`scripts/serve_policy.py`): Runs VLA policy, serves actions via WebSocket
- **Client** (`examples/robomme/eval.py`): Runs RoboMME simulator, calls VLM subgoal predictors if needed

This separation allows using different GPUs for policy and environment/VLM.

### Data Flow

1. **Raw Data**: h5 files from RoboMME benchmark → `data/robomme_data_h5/`
2. **Preprocessing**: `scripts/build_dataset.py` → pickle files + cached siglip features
3. **Training**: Custom dataloader in `src/mme_vla_suite/training/dataset.py`
4. **Checkpoints**: Saved to `runs/ckpts/<config>/<model_type>/`

### Key Directories

- `src/mme_vla_suite/`: MME-VLA specific code (follows openpi structure)
  - `models/integration/`: History integration with π₀.₅ backbone
  - `models/config/`: YAML configs for all memory variants
  - `models/representation/`: Memory mechanism implementations
  - `policies/`: Policy wrappers with memory handling
  - `training/`: Training loop, dataloader, config
- `src/openpi/`: Original OpenPi code (minor modifications)
- `examples/robomme/`: RoboMME simulator evaluation scripts
- `packages/openpi-client/`: WebSocket client for policy inference
- `scripts/`: Training, evaluation, data processing scripts

## Important Conventions

- **Environment Variables**:
  - `OPENPI_DATA_HOME`: Set in `~/.bashrc`, points to data directory
  - `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`: For training with large models
  - `CUDA_VISIBLE_DEVICES`: Use for multi-GPU setups
  - `GOOGLE_API_KEY`: Required when using Gemini for subgoal prediction

- **Memory Config Naming**: `<representation_type>-<memory_type>-<integration_type>`
  - Example: `perceptual-framesamp-modul`

- **Evaluation Results**: Saved to `runs/evaluation/<model_type>/ckpt<id>/seed<seed>/`
  - Aggregate results with: `uv run scripts/compute_results.py`

- **GPU Memory**: Training uses FSDP with `--fsdp-devices=N` for multi-GPU

## Submodule Management

The RoboMME benchmark is a git submodule:
```bash
git submodule update --init      # Initialize
git submodule update --remote    # Update to latest
```

## Downloads

- **Training Data**: `git clone git@hf.co:Yinpei/robomme_data_h5 data/robomme_data_h5`
- **Pretrained π₀.₅**: `uv run scripts/download_pi05_base.py`
- **Vision Encoder**: `git clone git@hf.co:Yinpei/pi05_vision_encoder $OPENPI_DATA_HOME`
- **Fine-tuned Models**: `git clone git@hf.co:Yinpei/mme_vla_suite runs/ckpts/mme_vla_suite`
