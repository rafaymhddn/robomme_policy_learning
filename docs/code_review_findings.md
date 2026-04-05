# Code Review Findings — MME-VLA Suite

Comprehensive review of training, data pipeline, W&B integration, evaluation, and model code.

---

## Code Structure Skeleton

```
src/mme_vla_suite/
│
├── models/
│   ├── config/
│   │   ├── robomme/                          # 14 YAML variant configs
│   │   │   ├── perceptual-framesamp-{context,modul,expert}.yaml
│   │   │   ├── perceptual-tokendrop-{context,modul,expert}.yaml
│   │   │   ├── recurrent-ttt-{context,modul,expert}.yaml
│   │   │   ├── recurrent-rmt-{context,modul,expert}.yaml
│   │   │   └── symbolic-{simple,grounded}-subgoal.yaml
│   │   └── utils.py                          # get_history_config() loader
│   │
│   ├── representation/                       # AXIS 1: Memory Encoding
│   │   ├── mem_encoder.py                    # FeatureEncoder — shared projection (img/pos/state -> hidden)
│   │   ├── percep_mem.py                     # PerceptualMemory — stateless, frame_sampling or token_dropping
│   │   ├── recur_mem.py                      # RecurrentMemory — stateful, wraps TTT or RMT
│   │   ├── ttt.py                            # TTTLayerLinear — test-time training (gradient-based weight update)
│   │   ├── rmt.py                            # RMTLayer — recurrent memory transformer (cross-attention slots)
│   │   └── utils.py                          # kernel_init, shared helpers
│   │
│   └── integration/                          # AXIS 2: How Memory Enters Backbone
│       ├── history_pi0.py                    # HistoryPi0 — main model class
│       │                                     #   context:    memory tokens prepended to prefix
│       │                                     #   modulation: memory cross-attends + conditional RMSNorm
│       │                                     #   expert:     separate gemma_150m memory expert, K/V concat
│       ├── history_gemma.py                  # Modified Gemma blocks with memory support
│       ├── history_observation.py            # HistAugObservation dataclass
│       └── utils.py                          # Attention_with_MemoryExpert implementation
│
├── policies/                                 # Runtime Inference
│   ├── policy.py                             # MME_VLA_Policy — dispatches per representation_type
│   ├── policy_config.py                      # Factory: create_trained_policy()
│   └── robomme_policy.py                     # Dataset-specific input/output transforms
│
├── shared/                                   # Utilities
│   ├── mem_buffer.py                         # MemoryBuffer / MemoryBufferRecurrent
│   ├── siglip_tokenizer.py                   # SigLIP vision encoder wrapper
│   ├── data_utils.py                         # Padding, frame sampling, token dropping helpers
│   └── posemb_3d.py                          # 3D positional embeddings
│
├── training/                                 # Training Pipeline
│   ├── config.py                             # TrainConfig, weight loader chains, tokenizer setup
│   ├── dataset.py                            # RoboMMEDataset — per-sample file loading, history features
│   └── dataloader.py                         # create_data_loader() wrapper
│
├── serving/
│   └── websocket_policy_server.py            # WebSocket server for eval
│
└── dataset_builder/                          # Preprocessing
    ├── build_robomme_dataset.py              # h5 -> preprocessed files + cached SigLIP features
    ├── robomme_h5_utils.py                   # HDF5 reading utilities
    ├── vlm_subgoal_dataset_base.py           # Base class for VLM data
    ├── build_vlm_subgoal_dataset_memer.py    # MemER subgoal data
    └── build_vlm_subgoal_dataset_qwenvl.py   # QwenVL subgoal data

scripts/
├── train.py                                  # Main training entry point
├── serve_policy.py                           # Policy server launcher
├── eval.sh                                   # Integrated eval (tmux server + client)
├── compute_results.py                        # Aggregate eval results
├── build_robomme_dataset.py                  # Dataset preprocessing entry
├── compute_norm_stats.py                     # Normalization statistics
└── finetune_*.sh                             # Shell wrappers for training variants

examples/robomme/
└── eval.py                                   # RoboMME simulator evaluation client
```

---

## How Variants Are Composed

```
                    +----------------------------------------------+
                    |              YAML Config File                 |
                    |  representation_type x integration_type       |
                    +----------------------+-----------------------+
                                           |
                    +----------------------v-----------------------+
                    |         HistoryPi0Config.create()             |
                    |  Reads YAML -> instantiates components        |
                    +----------------------+-----------------------+
                                           |
          +--------------------------------+----------------------------+
          v                                v                            v
   +--------------+         +--------------------+         +----------------+
   |  Repr Axis   |         | Integration Axis   |         |   Backbone     |
   |              |         |                    |         |                |
   | perceptual   |         |  context           |         |  PaliGemma     |
   |  - framesamp |         |  (prefix concat)   |         |  (gemma_2b)    |
   |  - tokendrop |         |                    |         |                |
   | recurrent    |         |  modulation        |         |  Action Expert |
   |  - ttt       |         |  (cross-attn +     |         |  (gemma_300m)  |
   |  - rmt       |         |   cond RMSNorm)    |         |                |
   | symbolic     |         |                    |         |  Memory Expert |
   |  - simple    |         |  expert            |         |  (gemma_150m)  |
   |  - grounded  |         |  (parallel K/V)    |         |  [expert only] |
   +--------------+         +--------------------+         +----------------+
          |                            |
          |   All representations      |
          |   output same interface:   |
          |   (tokens, mask, stats)    |
          +----------------------------+
```

---

## Priority 1: Critical Bugs

### 1.1 Debug code in production
- `history_pi0.py:636` — commented-out `pdb.set_trace()`
- `history_pi0.py:100-102, 283-291` — print statements instead of logging
- `history_pi0.py:69` — commented-out debug print

### 1.2 Hardcoded attention dimensions
- `history_gemma.py:56-61` — `MemoryAttention` hardcodes `num_heads=4, head_dim=256, width=1024` instead of deriving from config
- `history_gemma.py:320,323` — hardcoded memory length `4` in zero init

### 1.3 Typo in parameter name
- `mem_encoder.py:19` — `ouput_dim_for_recur` should be `output_dim_for_recur` (propagates to lines 24, 37, 62)

### 1.4 Type annotation errors
- `history_observation.py:101-102` — `symbolic_tokenized_prompt` annotated as `"*b l d5"` but shape is `"*b l"` (no d5 dimension for int token IDs)

---

## Priority 2: Training Performance

### 2.1 No data prefetching (GPU sits idle)
- `scripts/train.py:509` — `batch = next(data_iter)` blocks synchronously
- **Fix**: Wrap with prefetch iterator or implement double-buffering
- **Impact**: Estimated 20-30% throughput improvement

### 2.2 ThreadPoolExecutor created per sample
- `dataset.py:107-111` — Creates a new ThreadPoolExecutor (up to 48 threads) inside `_gather_history_feat()`, called from `__getitem__()`
- With `num_workers=4`, this means 4 x 48 = 192 threads competing for I/O
- **Fix**: Create a single pool at dataset init time, reuse across calls

### 2.3 Sequential file I/O in hot path
- `dataset.py:38-39` — Every sample loads a separate file with blocking I/O
- **Fix**: Consider memory-mapped format, batch preloading, or HDF5 with chunked reads

### 2.4 No gradient accumulation support
- `scripts/train.py:219-292` — Single-batch gradient step only
- **Fix**: Add `gradient_accumulation_steps` config field, scale loss accordingly

### 2.5 Unused helper function (duplicate code)
- `scripts/train.py:340-354` — `log_memory_stats()` defined but never called
- Lines 481-501 — same logic duplicated inline
- **Fix**: Call the helper function

---

## Priority 3: W&B Integration Improvements

### 3.1 Missing metrics
- No per-task loss breakdown
- No per-layer gradient norms (only global + LLM)
- No data loading time / throughput tracking
- No gradient/parameter distribution histograms
- No GPU memory utilization logging

### 3.2 Hardcoded W&B entity
- `scripts/train.py:85` — Entity hardcoded as `"rafaymhddn-unibonn"`
- **Fix**: Make configurable via `TrainConfig.wandb_entity` or `WANDB_ENTITY` env var

### 3.3 No run tags/groups
- `scripts/train.py:81-86` — `wandb.init()` has no `tags`, `group`, or `notes`
- **Fix**: Add tags for model variant, representation type, integration type

### 3.4 Eval results not logged to W&B
- `examples/robomme/eval.py` — Results saved to local JSON only
- **Fix**: Add `wandb.init()` in eval, log success rates per task

### 3.5 Config not saved to checkpoint dir
- Config logged to W&B but not written as `config.json` alongside checkpoints
- **Fix**: Write config JSON next to checkpoint files for reproducibility

---

## Priority 4: Numerical Stability

### 4.1 Inconsistent epsilon values
- `utils.py:83` — `apply_layer_norm` uses `eps=1e-8`
- `utils.py:93-94` — `rms_normalize` uses `eps=1e-6`
- **Fix**: Use consistent value (1e-6 is standard for LayerNorm)

### 4.2 Unstable RMT residual
- `rmt.py:177` — `new_mem_state = self.post_norm(out + mem_state)`
- Comment at line 176 notes: `# this is unstable`
- Consider residual scaling or gradient clipping

---

## Priority 5: Code Quality

### 5.1 Inconsistent return types between representations
- `PerceptualMemory.__call__()` returns `(hidden_states, None, None)`
- `RecurrentMemory.__call__()` returns `((final_output, final_mask), memory_state_new, stats)`
- Makes calling code fragile with unpacking differences

### 5.2 Duplicated integration_type branching
- `history_pi0.py` has 3 near-identical if/elif/else blocks for integration_type:
  - Lines 582-632 (compute_loss)
  - Lines 660-696 (sample_actions prefix)
  - Lines 729-755 (sample_actions step)
- **Fix**: Extract into helper methods

### 5.3 Missing bounds checking
- `recur_mem.py:93` — `output[:, -self.budget:]` assumes output has >= budget tokens
- `weight_loaders.py:96` — Silent dtype conversion without shape validation
- No file corruption handling in weight loading

### 5.4 Unclosed file handles
- `dataset.py:28` — `json.load(open(...))` without context manager
- `dataset.py:125` — same pattern
- **Fix**: Use `with open(...) as f`

### 5.5 Resource leak in mem_buffer
- `mem_buffer.py:52` — `_history_feats` dict can grow unbounded during dataset building
- **Fix**: Add max size with LRU eviction

---

## Priority 6: Eval Pipeline Robustness

### 6.1 Broad exception catching
- `eval.py:324-332` — `except Exception as e` swallows all errors
- **Fix**: Catch specific exceptions, log error types separately

### 6.2 No retry logic for API errors
- `eval.py:111-112` — Subgoal predictor API errors silently break episodes
- **Fix**: Add retry with exponential backoff

### 6.3 No server health check
- `eval.sh:99` — Sleeps 30s for server, no actual health check
- **Fix**: Poll health endpoint until ready

### 6.4 No inference latency tracking in eval
- Policy returns `infer_time_ms` but eval script ignores it
- **Fix**: Aggregate and log percentiles (p50, p95, p99)

---

## Quick Win Checklist

- [ ] Remove debug prints from `history_pi0.py` (5 min)
- [ ] Fix `ouput_dim_for_recur` typo in `mem_encoder.py` (5 min)
- [ ] Fix type annotations in `history_observation.py` (5 min)
- [ ] Close file handles in `dataset.py` (5 min)
- [ ] Make W&B entity configurable (10 min)
- [ ] Add W&B run tags/groups (10 min)
- [ ] Call `log_memory_stats()` instead of duplicating code (10 min)
- [ ] Save `config.json` to checkpoint dir (10 min)
- [ ] Move ThreadPoolExecutor to dataset `__init__` (15 min)
- [ ] Use consistent epsilon across normalization layers (15 min)
