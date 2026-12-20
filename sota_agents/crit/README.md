# CRIT (MortarBench)

CRIT is the confidence-filtering agent that the MortarBench paper introduces with the benchmark.
It is the purpose-built agent of the paper's MortarBench row (90 instances, exact match).
Upstream: https://github.com/mtoles/MortarBench at commit `4e6c9a227f296dd5c1505f424789cd35bbe98058`;
the upstream project states no license.

This folder holds the recipe (`recipe.yaml`), the run script (`run.sh`, with the dataset loader
`mortarbench_load_released.py` and three pre-run checks), the scorer (`score.py`, which scores through
`benchmarks/mortarbench/evaluator.py`, which the repository does not include; see `benchmarks/mortarbench/README.md`), the environment lock (`requirements.lock`) and `NOTES.md`.

    python -m compare sota setup crit
    python -m compare sota run   crit mortarbench --name <run name> [--ids <ids.json>]
    python -m compare sota score crit mortarbench --run <run name>

`setup` clones upstream at the pinned commit, applies the patch series, verifies it and prints the
commands that create the Python 3.12 environment (`--create-env` runs them). `run` starts `run.sh`
as a host process behind the usage meter and the egress proxy; without `--ids` it takes the 90
released instances (`benchmarks/mortarbench/paper_sample.json`), and `--dry-run` prints every command
and variable without starting anything. A run name is used once. `score` makes no model call and
writes one record per instance.

The patch files for this agent are not included in the repository because the upstream project
states no license; `NOTES.md` describes each change. `setup` and `run` expect the three files in
`patches/` of this folder (`setup` also takes `--patches-dir <folder>`). The benchmark data is not
included either.
