# MME-VLA Training Campaign Progress

## Training Config

| Parameter | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| Steps | 0 → 2K | 2K → 7K | 7K → 10K |
| Peak LR | 5e-5 | 5e-5 | 5e-5 |
| Decay LR | 5e-6 | 5e-6 | **1e-6** |
| Batch (context/modul/symbolic) | 16 | 16 | 16 |
| Batch (expert) | 8 | 8 | 8 |
| FSDP devices | 1 | 1 | 1 |
| Save interval | 500/1000 | 1000 | 1000 |

**Note:** `symbolic-grounded-subgoal` (MemER) was retrained from scratch in Round 2 with `warmup_steps=700, decay_steps=7000`. In Round 3 it uses `warmup_steps=700, decay_steps=10000, decay_lr=1e-6`.

## Variant Status

| # | Variant | Round 1 (2K) | Round 2 (7K) | Eval @7K | Round 3 (10K) | Eval @10K |
|---|---|---|---|---|---|---|
| 1 | symbolic-simple-subgoal | done | done | | | |
| 2 | symbolic-grounded-subgoal | done | done (fresh) | | | |
| 3 | perceptual-framesamp-context | done | done | | | |
| 4 | perceptual-framesamp-modul | done | done | | | |
| 5 | perceptual-framesamp-expert | done | done | | | |
| 6 | perceptual-tokendrop-context | done | done | | | |
| 7 | perceptual-tokendrop-modul | done | done | | | |
| 8 | perceptual-tokendrop-expert | done | done | | | |
| 9 | recurrent-ttt-context | done | done | | | |
| 10 | recurrent-ttt-modul | done | done | | | |
| 11 | recurrent-ttt-expert | done | done | | | |

## Eval Results @ 7K

| Variant | BinFill | ButtonUnmask | PickHighlight | MoveCube | Avg |
|---|---|---|---|---|---|
| symbolic-simple-subgoal | | | | | |
| symbolic-grounded-subgoal | | | | | |
| perceptual-framesamp-context | | | | | |
| perceptual-framesamp-modul | | | | | |
| perceptual-framesamp-expert | | | | | |
| perceptual-tokendrop-context | | | | | |
| perceptual-tokendrop-modul | | | | | |
| perceptual-tokendrop-expert | | | | | |
| recurrent-ttt-context | | | | | |
| recurrent-ttt-modul | | | | | |
| recurrent-ttt-expert | | | | | |

## Eval Results @ 10K

| Variant | BinFill | ButtonUnmask | PickHighlight | MoveCube | Avg |
|---|---|---|---|---|---|
| symbolic-simple-subgoal | | | | | |
| symbolic-grounded-subgoal | | | | | |
| perceptual-framesamp-context | | | | | |
| perceptual-framesamp-modul | | | | | |
| perceptual-framesamp-expert | | | | | |
| perceptual-tokendrop-context | | | | | |
| perceptual-tokendrop-modul | | | | | |
| perceptual-tokendrop-expert | | | | | |
| recurrent-ttt-context | | | | | |
| recurrent-ttt-modul | | | | | |
| recurrent-ttt-expert | | | | | |

## Observations

_(Record findings, surprises, and decisions here as evals complete.)_
