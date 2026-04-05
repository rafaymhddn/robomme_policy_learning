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
- `src/openpi/`: Original OpenPi code (minimal modifications)
- `examples/robomme/`: RoboMME simulator evaluation scripts
- `packages/openpi-client/`: WebSocket client for policy inference
- `scripts/`: Training, evaluation, data processing scripts

## Important Conventions

- **Environment Variables**:
  - `OPENPI_DATA_HOME`: Set in `~/.bashrc`, points to data directory
  - `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`: Allows JAX to use more GPU memory (fixes OOM)
  - `CUDA_VISIBLE_DEVICES`: Required for multi-GPU separation between server/client
  - `GOOGLE_API_KEY`: Required when using Gemini for subgoal prediction

- **Config Naming**: `<representation_type>-<memory_type>-<integration_type>` (e.g., `perceptual-framesamp-modul`)

- **MODEL_TYPE values for evaluation**: `pi05_baseline`, `MemER`, `symbolic_simpleSG_oracle`, `symbolic_simpleSG_gemini`, `symbolic_simpleSG_qwenvl`, `symbolic_groundedSG_oracle`, `symbolic_groundedSG_gemini`, `symbolic_groundedSG_qwenvl`, `perceptual-framesamp-{context,modul,expert}`, `perceptual-tokendrop-{context,modul,expert}`, `recurrent-{rmt,ttt}-{context,modul,expert}`

- **Evaluation Results**: Saved to `runs/evaluation/<model_type>/ckpt<id>/seed<seed>/`. Aggregate with: `uv run scripts/compute_results.py`

## Troubleshooting

- **Vulkan fails**: See ManiSkill [docs](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html#vulkan). Fallback to CPU rendering: `os.environ['SAPIEN_RENDER_DEVICE'] = 'cpu'` and `os.environ['MUJOCO_GL'] = 'osmesa'`
- **Eval stops mid-run**: WebSocket can break on long-horizon tasks (e.g., VideoPlaceButton). Rerun `scripts/eval.sh` to auto-resume from `progress.json`
- **CUDA OOM during training**: Set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`

## Downloads

- **Training Data**: `git clone git@hf.co:Yinpei/robomme_data_h5 data/robomme_data_h5`
- **Pretrained Pi0.5**: `uv run scripts/download_pi05_base.py`
- **Vision Encoder**: `git clone git@hf.co:Yinpei/pi05_vision_encoder $OPENPI_DATA_HOME`
- **Fine-tuned Models**: `git clone git@hf.co:Yinpei/mme_vla_suite runs/ckpts/mme_vla_suite`
- **Unzip checkpoints**: `uv run scripts/unzip_ckpt.py runs/ckpts`
