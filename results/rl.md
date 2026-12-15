# RL results: GRPO graded by the GPU checker

The main result of this project. Qwen3-VL-2B learns to outline lung nodules by reinforcement learning graded by
the GPU checker: for every CT crop the model writes 8 polygon answers, the CUDA checker grades each one against all
the expert outlines, and GRPO updates the policy from the graded group. Nothing else scores the answers: one checker
call per batch checks and scores every answer on the GPU, against expert caches that stay on the device
(`src/objdel/rl/reward.py`). Only the scores leave the GPU.

A short supervised warm-up came first. It teaches only the output format (image in, polygon JSON out) and gives RL
its start checkpoint. The accuracy below comes from RL.

Times are US Eastern. `runs/` is git-ignored; the paths name the local records.

## The grader

| Property | Value | Record |
|---|---|---|
| What it checks | polygon legality (rings, holes), IoU against every expert, parts (b0) and holes (b1) | [checker.md](checker.md) |
| Exactness | 0 mismatches between the GPU build and the CPU reference on 195,809 cases | [checker.md](checker.md) |
| Speed | 7.74 M polygons per second (16 vertices, batch 1,024, RTX 5090), 141x the first CUDA build | performance run of 2026-11-06 (`runs/p1/`) |
| Reward terms | format, legality, IoU, topology; an illegal answer earns no geometric credit | `src/objdel/rl/reward.py` |

## RL run 1: centred crops (2026-11-07 to 11-08)

- One rented RTX 5090. 770 steps (3 epochs), about 27.5 s per step.
- Start: the format warm-up checkpoint. Training rows: crops centred on the nodule.
- Held-out check (128 off-centre validation crops, 8 answers each, seed 11): IoU 0.511 at step 0, 0.659 at step 770.
  The paired gain is +0.148 (95 % CI +0.115 to +0.178); 112 of the 128 crops improved. Legal answers: 94.5 % to 98.8 %.
  Record: `runs/rl/eval/ckpt/heldout.json`, `runs/rl/eval/final/heldout.json`.
- Whole splits (shifted views, 8 answers per crop): test (2,200 crops) IoU 0.645, F-score 0.816, 99.4 % legal;
  validation (1,084 crops) IoU 0.618. Record: `runs/r5/eval_a1/`.
- What limited it: the training crops were centred (median offset 0.018 of the crop side), but 70 % of the validation
  and test nodules sit more than 0.2 off centre. On off-centre validation crops the run missed the nodule in 21.4 % of answers.

## RL run 2: shifted crops, the adopted model (2026-11-10)

- Spec `specs/b1_rows.yaml`. One rented RTX 5090. It continued from run 1's weights on 24,960 training rows
  built from shifted crops (HF rows `lidc-train-b1-780`). 780 steps in 2 h 17 min (about 10.5 s per step, with the
  shared-prefix forward).
- The model is `hf-user/objdel-sft`, revision `b1-rows` (also `main`). Headline numbers:
  [reference/headline.json](../reference/headline.json).

Both runs scored on the same frozen views, 8 answers per crop, seed 11, graded by the GPU checker:

| View (crops) | Metric | RL run 1 | RL run 2 (adopted) |
|---|---|---|---|
| Test, shifted (2,200) | IoU | 0.645 | **0.735** (patient-level 95 % CI 0.719 to 0.751) |
| | Boundary F-score | 0.816 | **0.902** |
| | Precision / recall | 0.695 / 0.748 | **0.762 / 0.848** |
| | Legal answers | 99.4 % | **99.8 %** |
| Validation, shifted (1,084) | IoU | 0.617 | **0.718** |
| Validation, edge (1,084) | IoU | 0.540 | **0.692** |
| | Missed nodule | 21.4 % | **7.2 %** |

Records: `runs/rl-full-780b/eval_b1_*` (run 2) and `runs/rl-full-780b/eval_a3_*` (run 1, scored again on the same
views); test for run 1: `runs/r5/eval_a1/eval_test`.

By offset on validation: centred crops -0.005 (95 % CI -0.024 to +0.010), middle +0.065, far +0.198. The run's own gate
asked for the centred lower bound above -0.02, so it failed that one rule narrowly and passed the other six
(`runs/rl-full-780b/gate_b1.json`). The model was adopted on review of the full results (2026-11-10).

## RLVE run

A later run trained with RLVE (`src/objdel/rl/env.py`, `train_rl --rlve-share`): generated CT-like problems with
adaptive difficulty, mixed with the LIDC rows and graded by the same GPU checker. It reached the same test scores as
RL run 2. It ran on a separate machine; its run records are not part of this repo.

## Weights

| Model | Where |
|---|---|
| RL run 2 (adopted) | HF `hf-user/objdel-sft`, revisions `b1-rows` and `main` |
| RL run 1 | retired; its eval records stay in `runs/` |

The gallery in the README (`assets/rl_gallery.png`) shows both runs on the same off-centre validation crops, drawn
from the saved answers in `runs/rl-full-780b/eval_a3_val_edge` and `eval_b1_val_edge`.
