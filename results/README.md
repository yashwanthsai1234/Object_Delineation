# Results

The frozen records of what produced the published numbers.

| File | What it records |
|---|---|
| [rl.md](rl.md) | **The main result:** RL graded by the GPU checker (RLVR), both runs and the adopted model |
| [checker.md](checker.md), `checker/` | The checker (the RL grader) on a GPU box, compared with the CPU build (`tools.checker.eval` writes both) |

- Frozen sections are never edited. A correction is a dated note below them.
- `checker/`: written once, kept as it was.

The commands are `objdel <group> <command>` (src/objdel/cli), the tools are under [tools/](../tools/), the run specs
under [specs/](../specs/). Headline numbers are in [reference/headline.json](../reference/headline.json);
`make headline` rebuilds that file from a final eval result.
