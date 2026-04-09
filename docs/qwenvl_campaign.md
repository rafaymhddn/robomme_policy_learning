# QwenVL Subgoal Predictor Campaign

A separate training campaign to train symbolic VLA variants with QwenVL-predicted subgoals (instead of oracle). See `reports/round3_analysis.md` for full analysis and plan at `.claude/plans/linked-stirring-castle.md`.

## Campaign Phases
1. **Build QwenVL training data** — DONE (28,011 JSONL samples per subgoal type)
   - Output: `data/robomme_preprocessed_data/qwenvl/{simple,grounded}_subgoal_train.jsonl`
   - Built from h5 files via `scripts/build_dataset.py --dataset_type vlm_subgoal_qwenvl`
2. **Fine-tune QwenVL** — PAUSED (simple_subgoal started, ~876 steps, ~64h ETA)
   - Script: `scripts/finetune_vlm_subgoal_predictor.sh` (modified for single GPU, batch=16, W&B logging)
   - W&B project: `robomme_vlm`
   - Run both simple_subgoal and grounded_subgoal (change DATASET_PATH and OUTPUT_DIR)
3. **Generate QwenVL predictions for training data** — TODO
   - Need to create `scripts/generate_qwenvl_training_subgoals.py`
   - Run QwenVL inference on all training frames, save predictions
   - Build new dataset dir at `data/robomme_preprocessed_data/data_qwenvl/`
4. **Train VLA symbolic variants** — TODO
   - Script: `scripts/train_qwenvl_variants.sh` (created, ready)
   - Trains `qwenvl-symbolic-simple-subgoal` and `qwenvl-symbolic-grounded-subgoal`
   - Dataset: `data/robomme_preprocessed_data_qwenvl/` (symlinked dir, to be created)
5. **Evaluation** — TODO
   - Scripts: `scripts/batch_eval_qwenvl.sh` (unified, supports `--mode=quick|full`)
   - Quick eval at 2K, 7K, 10K; Full eval at 10K with seeds 42, 43, 44

## QwenVL Fine-tuning Command
```bash
# Inside Docker container:
# 1. Set DATASET_PATH and OUTPUT_DIR in the script
# 2. Run:
cd /app && source /root/.env && CUDA_HOME=/usr/local/cuda WANDB_PROJECT=robomme_vlm \
  micromamba run -n robomme bash scripts/finetune_vlm_subgoal_predictor.sh
```

## Key Gotchas
- **nvcc stub required** — deepspeed import checks for `/usr/local/cuda/bin/nvcc`; create the stub after container recreation
- **wandb not in base image** — install with `micromamba run -n robomme pip install wandb`
- **H5 data location** — actual h5 files are at the path configured in `docker-run.sh` as `H5_HOST_PATH` (the ones in the repo are Git LFS pointers)
- **Shared memory** — container needs `--shm-size=16g` for PyTorch dataloader workers
