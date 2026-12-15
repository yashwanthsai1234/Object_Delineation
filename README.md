<div align="center">

# ObjectDelineation

**Vision-language models that draw outlines you can trust.**

A small VLM outlines objects as exact polygons. It learns by reinforcement learning with verifiable rewards (RLVR):
a GPU-native geometry checker grades every outline exactly. An RLVE mode adds generated problems whose difficulty adapts
to the model.

![License: MIT](https://img.shields.io/badge/license-MIT-blue)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C)
![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900)

<img src="assets/hero.svg" alt="Image to VLM to polygon outline; the GPU checker grades it and reinforcement learning updates the model" width="900">

</div>

## The problem

Segmentation models paint pixels. Vision-language models describe what they see. Neither gives you an outline
you can verify: a shape with the right number of parts and holes, valid geometry, and a measurable error against
what experts actually drew. In medical imaging, where experts often disagree, that gap decides whether a model
can be trusted.

## What we built

- **A model that writes geometry.** Qwen3-VL-2B returns polygons (parts, rings and holes) as structured output,
  not masks or prose.
- **A grader that proves it.** A custom CUDA engine validates every polygon exactly and scores it against the full
  set of expert answers, including topology: how many parts, how many holes.
- **RL graded by the checker (RLVR).** GRPO reinforcement learning in which the GPU checker grades every answer and
  its grade is the reward. Answers are checked and scored on the GPU; only the scores leave it. Generation, training
  and grading share one GPU. A short supervised warm-up only teaches the output format; the accuracy comes from RL.
- **RLVE environments.** Training can also draw problems from a generator: synthetic CT-like crops whose true outline
  is known exactly, at 10 difficulty levels (off-centre, smaller, fainter, noisier, distractors, holes, two parts).
  The difficulty window rises as the model solves the hardest level, following
  [RLVE](https://arxiv.org/abs/2511.07317). This mode is new and has not been run on a GPU yet.

## Results

Lung nodule outlining on LIDC-IDRI CT scans, scored on images the model never saw. Both columns are RLVR runs on the
fixed LIDC training rows, graded by the GPU checker; the second continues from the first on shifted crops:

| | RL run 1 (centred crops) | RL run 2 (shifted crops, adopted) |
|---|---|---|
| Overlap with experts (IoU, test, 2,200 images) | 0.645 | **0.735** |
| Off-centre nodules (IoU, edge validation view) | 0.540 | **0.692** |
| Valid outlines (test) | 99.4 % | **99.8 %** |

- **Test set (2,200 images):** IoU 0.735, boundary F-score 0.902, 99.8 % valid outlines.
- **Exact by construction:** 0 mismatches between the GPU engine and the reference checker on 195,809 cases.
- **Fast:** 7.7 M polygons checked per second on one RTX 5090, 141x the first GPU build.
- **Cheap:** RL run 2 trained 780 steps in 2 h 17 min on one GPU; the whole rental cost about $2.40.
- **Details:** both runs, the grader and the records are in [results/rl.md](results/rl.md).

<img src="assets/rl_gallery.png" alt="Off-centre validation CT crops: expert outlines in green, the model's outline in red, RL run 1 above and the adopted RL run 2 below" width="900">

## How it works

<img src="assets/pipeline.svg" alt="Data, a short format warm-up, then the RL loop graded by the GPU checker, fed by dataset rows and RLVE-generated problems" width="900">

1. **Data.** Expert annotations become certified polygon targets, with patient-level train, validation and test splits.
2. **Warm up.** A short supervised pass teaches the output format only: image in, polygon JSON out.
3. **Reinforce.** The model writes 8 outlines per image. The GPU checker grades each one against every expert outline,
   and GRPO updates the model from the differences within the group. With `--rlve-share`, part of the prompts are
   generated problems instead of dataset rows, and their difficulty follows the model (`src/objdel/rl/env.py`).
4. **Evaluate.** Every claim is reported with patient-level confidence intervals on held-out data.

## Quick start

```bash
make setup     # Python 3.12 environment, builds the checker
make test      # test suite
```

```python
import numpy as np
from objdel.data.targets.build import build_target, min_areas
from objdel.verify.reward.cache import ExpertCache
from objdel.verify.reward.score import score_completion

y, x = np.ogrid[:100, :100]
experts = np.stack([(y - 50) ** 2 + (x - 50) ** 2 <= r * r for r in (20, 22, 24)])  # three expert outlines

outline = build_target({"nodule": experts[1]}, ("nodule",), None, min_areas({"nodule": experts})).text
score = score_completion(outline, False, ("nodule",), {"nodule": ExpertCache.build(experts)}, 100, 100)
print(score["legal"], score["iou_tc"], score["topo_any"])  # 1.0 1.0 1.0
```

## Repository layout

```text
cuda/            the geometry engine: one C++ source for the CPU build and the nvcc build
src/objdel/      the library, in layers; each imports only the layers below it
  cli/           the `objdel <group> <command>` commands: data, train, eval, hub, box
  infra/         rented GPU boxes, preflight, the data bundle, the private model repo, secrets
  rl/  sft/      RL training (GRPO graded by the checker; RLVE in env.py) | the format warm-up and selection
  policy/        models, prompts, rows, caches, the sampler, evaluation
  data/          datasets, splits, the item store, targets, training windows
  verify/        reward, metrics, gates, the verifier API (no PyTorch)
  geom/          output grammar, canonical form, rings, topology, the engine wrapper (no PyTorch)
  core/          the typed run spec and provenance
specs/           run specs: what a GPU run does, checked before any rental
tools/           off the train path: checker bench and eval, profiling, data and model checks, studies
ops/             what runs on or rents a GPU box: the Vast scripts and watchdog, the Docker images, the box check
results/         the frozen records of the published numbers
tests/           the test suite, oracles and goldens
reference/       records the code reads: frozen view hashes, validation halves, training exclusions, headline numbers
assets/          the images in this README
```

## Built with

PyTorch, Hugging Face Transformers and TRL, vLLM, and CUDA C++ with a single source for CPU and GPU builds.

## Citation

If you use this work, cite it as described in [CITATION.cff](CITATION.cff).

## License and data

The code is released under the [MIT License](LICENSE). Datasets are not included: LIDC-IDRI (TCIA, CC BY 3.0) and
RIGA are downloaded separately under their own licenses. The only dataset pixels here are the small LIDC-IDRI CT crops
in the gallery image (`assets/rl_gallery.png`), shown under CC BY 3.0: Armato et al., "The Lung Image Database
Consortium (LIDC) and Image Database Resource Initiative (IDRI)", Medical Physics 38(2), 2011; data from The Cancer
Imaging Archive (TCIA).
