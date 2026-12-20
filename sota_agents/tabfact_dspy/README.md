# CoT + MIPROv2 (DSPy)

A single chain-of-thought call per claim, written as a DSPy program, whose instruction is tuned by
DSPy's MIPROv2 optimizer on a hybrid training set (TabFact, PubHealthTab, SciTab). In the paper it
is the purpose-built agent of the row **SciTab**.

- Upstream: https://github.com/xiaodu0123/tabfact-prompt-optimization at commit
  `df4beb245b57846b85d451ef00d63872d352bf5c`, MIT license.
- This folder: `recipe.yaml`; `patches/` (four patches); `run.sh` with its helpers
  (`prepare_scitab.py`, `scitab_clean.py`, `eval_config.py`, `check_overlap.py`, `check_paper_split.py`,
  `split_overlap.py`, `effort_audit.py`); `build_program.sh` and `build_config.py` (the optimizer build, a
  model step); `program/` (the optimized instruction the paper evaluates); `scitab_overlap_ids.json`
  (the 80 SciTab instances that are in the optimizer's data); `score.py`; `requirements.lock`; `NOTES.md`.

```
python -m compare sota check tabfact_dspy                               # static check of the recipe
python -m compare sota setup tabfact_dspy                               # clone at the pinned commit, apply and verify the patches, print the environment commands
python -m compare sota run   tabfact_dspy scitab --name <run name> [--ids <ids.json>] [--dry-run]
python -m compare sota score tabfact_dspy scitab --run <run name>
```

`run` takes the instances of `benchmarks/<benchmark>/paper_sample.json` unless `--ids` names another
list, and writes the run folder `$COMPARE_WORK/runs/<benchmark>/<run name>/`; `score` writes
`scores.jsonl` and `scores.aggregate.json` into it. `--dry-run` prints every command and variable and
starts nothing. The run needs `SIDECAR_IMAGE` (the egress-control sidecar, `compare/metering/README.md`).

Not included: SciTab's data file, which goes to `data/scitab/scitab_test.json` in the clone (NOTES.md), and
the instruction upstream fitted to GPT-4o, which upstream does not release. `scitab_clean.py` contains code
adapted from the upstream project (token list, whitespace rule, table formatter) under its MIT license.
