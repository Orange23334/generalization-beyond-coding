# DataSTORM (InsightBench)

DataSTORM is the purpose-built agent of the InsightBench row of the paper: a deep-research agent that
explores a database with a tree search over SQL and reports insights.

- Upstream: https://github.com/stanford-oval/DataSTORM, commit `29ba2031290e40a388ce548582d4e43bbac05d72`,
  Apache-2.0 (its NOTICE is reproduced at the top of each patch file).
- `recipe.yaml` is the recipe the comparison system reads; `patches/` holds five patches, applied in order.
- `prepare.sh` (host: checks, instance card, mount list) and `run.sh` run `datastorm_run.py`, one instance
  per subprocess; `insightbench_pg_load.py` loads the tables into PostgreSQL.
- `score.py` grades the records with the evaluator in `benchmarks/insightbench`.
- `requirements.lock` is the package list of the Python 3.11 environment; `NOTES.md` explains patches,
  operating point, services and checks.

    python -m compare sota setup datastorm
    python -m compare sota run   datastorm insightbench --name <run name> [--ids <ids.json>]
    python -m compare sota score datastorm insightbench --run <run name> --metered

`run` takes the ids from `benchmarks/insightbench/paper_sample.json` (the paper's 25 datasets) unless
`--ids` names another list; `run --dry-run` prints every command and variable without starting anything.
The runner calls `prepare.sh` on the host and starts `run.sh` inside the egress-control sidecar with the
mounts `prepare.sh` wrote. A run needs `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `SERPER_API_KEY`,
`SIDECAR_IMAGE` (`compare/metering/README.md`) and the services of `NOTES.md`. The scorer calls the
benchmark's judge model, hence `--metered`; the judge is served by `OPENAI_BASE_URL` at scoring time.

Not included: the PostgreSQL cluster and its data (built with `insightbench_pg_load.py` from the benchmark's
files), the benchmark data and gold insights, and DataSTORM's code, which `setup` clones.
