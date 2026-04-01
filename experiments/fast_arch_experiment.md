# Fast Architecture Experiment — Blackwell Single GPU

**Date**: 2026-04-01  
**Machine**: Willow (NVIDIA RTX PRO 6000 Blackwell, 98GB VRAM)  
**W&B**: https://wandb.ai/rafaymhddn-unibonn/robomme  

## Goal

Compare all 4 missing RoboMME variants before committing to ~14-day full training on 8×A100.
Loop: overfit test (200 steps) → short training (2000 steps) → quick eval (3 tasks).

## Variants Tested

The 4 variants missing from the HuggingFace release:
- `recurrent-rmt-context` — RMT with context integration
- `recurrent-rmt-modul` — RMT with modulation integration
- `recurrent-rmt-expert` — RMT with expert integration (memory as separate expert tokens)
- `recurrent-ttt-modul` — TTT with modulation integration

## Stage 1: Overfit Tests (200 steps, batch=8, FSDP=1)

All 4 variants converge — no architecture bugs.

| Variant | Loss @step 0 | Loss @step 190 | Δ Loss | Grad norm @0 |
|---------|-------------|----------------|--------|--------------|
| rmt-context | 0.519 | **0.101** | −80% | 73.9 |
| rmt-modul | 0.093 | **0.036** | −61% | 1.3 |
| rmt-expert | 1.028 | **0.053** | −95% | 78.8 |
| ttt-modul | 0.092 | **0.035** | −62% | 2.0 |

### Observations

**Modulation variants** (`rmt-modul`, `ttt-modul`) start with very low initial loss (~0.09).
The pi0.5 base model already provides strong representations through the modulation pathway.
Gradient norms are small (1–2) and stable from the start.

**Expert variant** (`rmt-expert`) has the highest initial loss (1.03) but strongest relative drop (95%).
This suggests large unused capacity that the model quickly learns to exploit.
The expert integration concatenates `[mem_tokens, prefix_tokens, suffix_tokens]` in one joint attention,
creating a 3× heavier attention computation than modulation.

**Context variant** (`rmt-context`) shows standard descent pattern (0.52 → 0.10).
Highest final overfit loss of the four — likely needs more training steps to fully converge.

## Stage 2: Short Training (2000 steps)

**Batch sizes:**
- `rmt-expert`: batch=8 (OOM at batch=16 — tried to allocate 59.5GB, exceeds 98GB budget)
- All others: batch=16

| Variant | Batch | Status | W&B Run |
|---------|-------|--------|---------|
| rmt-expert | 8 | Running | `nwl4ymdj` |
| ttt-modul | 16 | Queued | — |
| rmt-modul | 16 | Queued | — |
| rmt-context | 16 | Queued | — |

Estimated ~3h per variant (batch=16 at ~4s/step; batch=8 slightly faster per step but ~6h total for expert).
Sequential runs on single GPU — W&B dashboard shows all curves side by side.

## W&B Logging (improved for this experiment)

`scripts/train.py` was updated with:
- **4 sample images** per camera (was 1), all cameras concatenated horizontally
- **Grouped sections**: `train/`, `model/`, `memory/`
- **Learning rate**: exact value from schedule at each log step
- **Steps/sec** throughput metric
- **Memory stats**: `x_v_norm`, `mem_v_norm`, `mem_in_norm`, `mem_out_norm` — mean across history logged each interval, per-position table logged each save_interval

## Stage 3: Quick Eval (planned)

After 2000-step training, eval each checkpoint on 3 representative tasks:
- `MoveCube` — Reference suite (simple pick-and-place)
- `BinFill` — Counting suite (multi-step)
- `PickXtimes` — Temporal suite (repeated action)

Command:
```bash
bash scripts/fast_eval.sh <variant> 2000
```

## Architecture Notes for Full Training

| Variant | Batch (full) | Memory per GPU (FSDP=8) | Speed (est.) | Duration (80K steps) |
|---------|-------------|------------------------|--------------|----------------------|
| rmt-context | 64 | ~81GB | ~12.5s/step | ~11.6 days |
| rmt-modul | 64 | ~81GB | ~12.5s/step | ~11.6 days |
| rmt-expert | **32** | ~81GB | ~15s/step | ~14 days |
| ttt-modul | 64 | ~81GB | ~12.5s/step | ~11.6 days |

`rmt-expert` will need reduced batch size (32 instead of 64) even for 8×A100 FSDP training.
