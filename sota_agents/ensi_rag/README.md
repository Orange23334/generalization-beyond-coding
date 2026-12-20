# EnSI-RAG

EnSI-RAG indexes documents as entity-centered records linked to their source passages. On OOLONG it
parses the context into instances, has a smaller model label every instance, computes label, user and
date statistics in code, and answers from those records. In the paper it is the purpose-built agent of
the row **OOLONG**.

- Upstream: https://github.com/RamonMeng/EnSI-RAG at commit `021ffa60883a078eac05ebf775ce61cd89b8bceb`,
  package `ensi-rag-oolong-eval/`. The repository states no license for this package.
- This folder: `recipe.yaml`; `run.sh` with `run_strict.sh` (the per-query loop inside the container),
  `make_config.py`, `check_slice.py`, `assert_resolved.py`, `selcheck.py`; `prepare_slice.sh` (builds the
  offline data slice); `score.py`; `requirements.lock`; `NOTES.md`. The agent runs unpatched.

```
python -m compare sota check ensi_rag                               # static check of the recipe
python -m compare sota setup ensi_rag                               # clone at the pinned commit (no patch), print the environment commands
python -m compare sota run   ensi_rag oolong --name <run name> [--ids <ids.json>] [--dry-run]
python -m compare sota score ensi_rag oolong --run <run name>
```

`run` takes the instances of `benchmarks/<benchmark>/paper_sample.json` unless `--ids` names another
list, and writes the run folder `$COMPARE_WORK/runs/<benchmark>/<run name>/`; `score` writes
`scores.jsonl` and `scores.aggregate.json` into it. `--dry-run` prints every command and variable and
starts nothing. The run needs `SIDECAR_IMAGE` (the egress-control sidecar, `compare/metering/README.md`)
and the offline slice that `prepare_slice.sh` builds (NOTES.md).

Not included: any file of the upstream project. Because upstream states no license, the run's
configuration is not shipped as a file; `make_config.py` derives it at run time from the example
configuration in the clone and lists every value it changes. The OOLONG data is not included either;
`prepare_slice.sh` builds the slice the run reads.
