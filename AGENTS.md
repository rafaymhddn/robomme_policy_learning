# AGENTS.md

## Environments

Two separate Python environments; do not mix them:
- **VLA training/inference**: `uv run` (uses `.venv`, Python 3.11, JAX/Flax)
- **RoboMME simulator & VLM subgoal predictor**: `micromamba activate robomme` (Python 3.11)

The `uv` environment cannot run the simulator. The `robomme` env cannot run training. Evaluation needs both (server in `uv`, client in `robomme`).

## Commands

```bash
# Lint (must pass before committing)
uv run ruff check src/ scripts/ packages/

# Format
uv run ruff format src/ scripts/ packages/

# Tests
uv run pytest src/ scripts/ packages/

# Training (FSDP multi-GPU)
CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
  uv run scripts/train.py mme_vla_suite \
  --exp-name=<name> --batch-size=64 --num-workers=4 --fsdp-devices=4 \
  --dataset-path=data/robomme_preprocessed_data \
  --model.use_history --model.history_config="<variant>.yaml"

# Compute norm stats (required before first training run)
uv run scripts/compute_norm_stats.py --config-name <mme_vla_suite|pi05_baseline> \
  --repo-id robomme --dataset-path="data/robomme_preprocessed_data"

# Aggregate eval results
uv run scripts/compute_results.py --model_dir <variant> --ckpt_list ... --seed_list ...
```

## Architecture

- `src/mme_vla_suite/` — the project's core code (extends OpenPi)
  - `models/integration/history_pi0.py` — main model, extends pi0.5 backbone with memory
  - `models/config/robomme/*.yaml` — 14 variant configs (see below)
  - `models/representation/` — memory mechanisms (perceptual, recurrent TTT/RMT)
  - `policies/` — policy wrappers handling memory state across timesteps
  - `training/dataset.py` — custom dataloader for RoboMME pickle data
- `src/openpi/` — upstream OpenPi (minor modifications; don't treat as read-only but minimize changes)
- `packages/openpi-client/` — WebSocket client (uv workspace member)
- `third_party/robomme_benchmark/` — git submodule (`git submodule update --init`)
- `scripts/` — entry points for training, eval, data prep
- `examples/robomme/` — evaluation client scripts (run in `robomme` env)

## Memory Variant Naming

Config YAML files follow `<representation>-<method>-<integration>.yaml`:

| Representation | Methods | Integrations |
|---|---|---|
| `perceptual` | `framesamp`, `tokendrop` | `context`, `modul`, `expert` |
| `recurrent` | `ttt`, `rmt` | `context`, `modul`, `expert` |
| `symbolic` | `simple-subgoal`, `grounded-subgoal` | (none — uses subgoal predictors) |

Set variant via `--model.history_config="<variant>.yaml"` in training, or `MODEL_TYPE` in `scripts/eval.sh`.

## Key Gotchas

- **Norm stats are a prerequisite**: `compute_norm_stats.py` must run once per config (`mme_vla_suite`, `pi05_baseline`) before training. Training will fail without them.
- **`GIT_LFS_SKIP_SMUDGE=1`** is required for `uv sync` and `uv pip install -e .` to avoid pulling LFS assets during setup.
- **Evaluation uses tmux**: `scripts/eval.sh` auto-creates tmux sessions. Check for existing sessions before re-running.
- **Symbolic memory models need extra eval args**: `--args.use-oracle` / `--args.use-qwenvl` / `--args.use-gemini` / `--args.use-memer` plus `--args.subgoal-type=simple_subgoal|grounded_subgoal`. See the mapping table in `scripts/eval.sh`.
- **`pi05_baseline` uses a different config name** (`pi05_baseline`) from MME-VLA variants (`mme_vla_suite`). This affects `compute_norm_stats.py`, `serve_policy.py`, and checkpoint paths.
- **Ruff ignores**: `third_party/`, `docker/`, and `src/openpi/models_pytorch/transformers_replace/`.
- **Ruff isort**: `force-single-line = true` — every import on its own line.
- **numpy < 2.0** is pinned in `pyproject.toml`.
- **`OPENPI_DATA_HOME`** env var must be set (auto-set by `docker-run.sh`).
- **`WANDB_ENTITY`** must be set in `~/.env` (no hardcoded default). See `.env.example`.

## Docker

- Image: `robomme:latest`, Container: `robomme-dev`
- Lifecycle: `./docker-run.sh --start` (create), `./docker-run.sh` (shell), `./docker-run.sh <cmd>` (run)
- All training/eval inside Docker. Credentials bind-mounted from `~/.env`.
- Host-mount mode by default (code at `/app` from repo dir).

## Data Flow

Raw h5 → `scripts/build_dataset.py` (2-3h) → preprocessed data + cached SigLIP features → `compute_norm_stats.py` → training → checkpoints in `runs/ckpts/<config>/<variant>/<step>/`

## QwenVL Campaign

See `docs/qwenvl_campaign.md` for the QwenVL subgoal predictor training campaign status and instructions.
