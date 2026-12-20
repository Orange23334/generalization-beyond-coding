# ReLoop

ReLoop turns an optimization problem stated in natural language into Gurobi code: it extracts the
parameters, writes the model through a chain of structured steps, and verifies the executed model at
two levels (execution errors; behavioral tests that perturb constraints and objective terms), with
targeted repair. In the paper it is the purpose-built agent of the row **IndustryOR**.

- Upstream: https://github.com/junbolian/ReLoop at commit `176a79072312db335aaab5169301d98d118a2380`,
  under the "ReLoop Research and Education License, Version 1.0" (Copyright (c) 2025 Junbo Jacob Lian and
  contributors). That license asks that its copyright notice and license text accompany every copy or
  substantial portion of the software. The patch in this folder contains lines of ReLoop, so the full
  license text is included as `LICENSE.ReLoop` and must stay with the patch.
- This folder: `recipe.yaml`, `patches/` (one patch), `run.sh` with `select_problems.py`, `score.py`,
  `requirements.lock`, `NOTES.md`, `LICENSE.ReLoop`.

```
python -m compare sota check reloop                               # static check of the recipe
python -m compare sota setup reloop                               # clone at the pinned commit, apply and verify the patches, print the environment commands
python -m compare sota run   reloop industryor --name <run name> [--ids <ids.json>] [--dry-run]
python -m compare sota score reloop industryor --run <run name>
```

`run` takes the instances of `benchmarks/<benchmark>/paper_sample.json` unless `--ids` names another
list, and writes the run folder `$COMPARE_WORK/runs/<benchmark>/<run name>/`; `score` writes
`scores.jsonl` and `scores.aggregate.json` into it. `--dry-run` prints every command and variable and
starts nothing.

Not included: the IndustryOR problems (they come with the upstream clone, `data/IndustryOR_fixedV2.jsonl`;
the original dataset is licensed CC BY-NC 4.0) and the Gurobi solver, which is proprietary software
installed as the Python package `gurobipy`.
