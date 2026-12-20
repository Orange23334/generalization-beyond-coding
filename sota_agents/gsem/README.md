# GSEM (MedAgentsBench)

GSEM retrieves clinical experiences from a graph memory and injects them into a physician agent's
prompt. It is the purpose-built agent of the paper's MedAgentsBench row (432 instances, accuracy).
Upstream: https://github.com/unname797/gsem at commit `9feffd2ff59010d48e579fc819224647aef6f390`;
the upstream project states no license.

This folder holds the recipe (`recipe.yaml`), the host-side preparation (`prepare.sh`), the run
script (`run.sh`, which starts `gsem_run.py` in static mode), the scorer (`score.py`, which scores
through `benchmarks/medagentsbench/evaluator.py`), the environment lock and `NOTES.md`.

    python -m compare sota setup gsem
    python -m compare sota run   gsem medagentsbench --name <run name> [--ids <ids.json>]
    python -m compare sota score gsem medagentsbench --run <run name>

`setup` needs the six patch files placed in `patches/` first (see below). `run` takes the ids from
`benchmarks/medagentsbench/paper_sample.json` (the paper's 432 instances) unless `--ids` names
another list; `run --dry-run` prints every command and variable without starting anything. The
runner calls `prepare.sh` on the host, starts `run.sh` inside the egress-control sidecar with the
mounts `prepare.sh` wrote, and stops the embedding relay afterwards. It needs `SIDECAR_IMAGE`
(`compare/metering/README.md`), the shared embedding service and a one-time re-embedding of the
memory (`NOTES.md`). The scorer makes no model call.

The patch files for this agent are not included in the repository because the upstream project
states no license; `NOTES.md` describes each change. The memory and the benchmark data are not
included either.
