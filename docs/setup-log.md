# Setup Log — Basecamp-Standard Cleanup

**Date**: 2026-04-09
**Machine**: willow (RTX PRO 6000 Blackwell, 98GB VRAM)
**Branch**: `cleanup/basecamp-standard` (from `willow`)

## Phase 0: Reconnaissance

- **Framework**: JAX 0.5.3 / Flax 0.10.2 (training), PyTorch 2.9.1+cu128 (eval)
- **Package Manager**: uv (lockfile), micromamba (eval env)
- **Python**: 3.11
- **Entry Points**: `scripts/train.py`, `scripts/serve_policy.py`, `examples/robomme/eval.py`
- **28 trained variant checkpoints** found in `runs/ckpts/mme_vla_suite/`
- **Dataset**: Preprocessed data at `data/robomme_preprocessed_data/` (symlinked to HDD)

## Phase 1: Storage Layout

- Data: `/home/data/robomme_policy_learning_data/robomme_preprocessed_data` → `/app/data/robomme_preprocessed_data`
- Runs: `/home/data/robomme_policy_learning_data/runs` → `/app/runs`
- H5 raw: `/home/data/robomme_policy_learning_data/robomme_data_h5_extracted` → `/app/data/robomme_data_h5` (read-only)
- `.gitignore` extended with ML artifacts (runs/, data/, wandb/, logs/, etc.)
- `.dockerignore` added

## Phase 2: Docker Setup

- **Image**: `robomme:latest` (NVIDIA CUDA 12.8.0 base)
- **Venv**: `/opt/venv` — survives host-mount of `/app`
- **Entrypoint**: `docker-run.sh` (parameterized, host-mount default)
- **Micromamba**: `robomme` env for evaluation (PyTorch + SAPIEN)
- Consolidated 3 redundant entrypoint scripts into single `docker-run.sh`

## Phase 3: Environment Verification

- [x] GPU detected: NVIDIA RTX PRO 6000 Blackwell (98GB)
- [x] JAX 0.5.3 with CUDA backend — `CudaDevice(id=0)`
- [x] Flax 0.10.2
- [x] PyTorch 2.9.1+cu128 (in robomme env)
- [x] `/opt/venv` auto-activated via `VIRTUAL_ENV` and `PATH`
- [x] Host-mounted source code visible at `/app/src/`

## Phase 4: Progressive Validation

### 4a: Data & Weights
- [x] 28 variant checkpoint dirs found
- [x] Preprocessed data accessible via mount
- [x] Norm stats present in `runs/assets/`

### 4b: Inference Test
- [x] Policy server started successfully for `fast-perceptual-framesamp-modul` (step 9999)
- [x] Checkpoint loaded in 16.7s (6.4 GiB at 393 MiB/s)
- [x] WebSocket server listening on port 8099
- [x] History config: perceptual, frame_sampling, modulation

### 4c: Eval Test (1 episode, CPU rendering)
- [x] Task: MoveCube, 1 episode, max_steps=50
- [x] CPU rendering: `SAPIEN_RENDER_DEVICE=cpu`, `MUJOCO_GL=osmesa`
- [x] `progress.json` and `log.json` written correctly
- [x] Video recorded (`MoveCube_ep0_timeout_*.mp4`)
- [x] Episode completed (timeout — expected with 50-step limit)

### 4d: Training Smoke Test (5 steps)
- [x] Config: `mme_vla_suite`, variant `perceptual-framesamp-modul`
- [x] batch_size=8, fsdp_devices=1
- [x] Completed 5 training steps
- [x] Checkpoint saved at step 4 (12 GiB at 86.9 MiB/s)
- [x] No OOM, no NaN

## Phase 5: Cleanup Summary

| Change | Files |
|--------|-------|
| `.dockerignore` added | 1 new |
| `.env.example` added | 1 new |
| `.gitignore` extended (ML entries) | 1 modified |
| Docker: 3 entrypoints → `docker-run.sh` | 3 deleted, 1 new |
| Docker: `/opt/venv` (survives host mount) | Dockerfile modified |
| WANDB_ENTITY hardcode removed | 12 files fixed |
| 8 batch_eval scripts → 2 (unified + wrapper) | 8 deleted, 2 new |
| QwenVL campaign → `docs/qwenvl_campaign.md` | Moved from CLAUDE.md |
| CLAUDE.md / AGENTS.md updated | 2 modified |
| `.bak` files and stale logs removed | 3 deleted |

## Phase 6: Publish

- [x] Code pushed to GitHub (`myfork` remote: `rafaymhddn/robomme_policy_learning`)
- [x] Code pushed to GitHub (`lmgpu` remote: `rafaymhddn/robomme-lmgpu`)
- [x] Docker image pushed to Docker Hub (`rafaymhddn/robomme:latest`)
- [x] W&B configured (entity from `$WANDB_ENTITY` in `~/.env`)

## Decisions & Gotchas

- **`/opt/venv` instead of `/app/.venv`**: Critical for host-mount mode. With `-v repo:/app`, the host directory overlays the image's `/app/.venv`. Installing to `/opt/venv` keeps packages intact.
- **pytest included in image**: Upstream code (`src/openpi/models_pytorch/gemma_pytorch.py`) imports pytest at module level. Must include dev deps in image.
- **`uv run` works in container**: It discovers `/opt/venv` via `UV_PROJECT_ENVIRONMENT` env var.
- **train.py runs twice**: The `tentative_run` pattern at bottom of `train.py` runs training once tentatively, sleeps 20s, then runs again. Second run needs `--resume` or `--overwrite`.
- **NFS lock files**: Stale `.nfs*` lock files in checkpoint dirs on HDD can block `--overwrite`. Use a fresh `--exp-name` or manually clean.
