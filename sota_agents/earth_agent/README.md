# Earth-Agent (EarthBench)

Earth-Agent is the purpose-built agent of the EarthBench row of the paper: a ReAct agent over 104
Earth-observation tools served through MCP.

- Upstream: https://github.com/opendatalab/Earth-Agent, commit `ca1dfaef750654331308a434966d307f1728fd90`,
  MIT License (Copyright (c) 2026 OpenDataLab).
- `recipe.yaml` is the recipe the comparison system reads; `patches/` holds three patches, applied in order.
- `prepare.sh` (host: gold-stripped inputs, mount list) and `run.sh` (inside the sidecar) run
  `earthagent_run.py` with `earthagent_backbone_shim.py`, then the extraction step `earthbench_polish.py`.
- `score.py` (with `answer_normalise.py`) scores the records with the evaluator in `benchmarks/earthbench`.
- `environment.yml` is the conda environment; `image/Dockerfile` an optional run image; `NOTES.md` explains
  patches, operating point, data and checks.

    python -m compare sota setup earth_agent
    python -m compare sota run   earth_agent earthbench --name <run name> [--ids <ids.json>]
    python -m compare sota score earth_agent earthbench --run <run name>

`run` takes the ids from `benchmarks/earthbench/paper_sample.json` (the 54 instances of the paper's row)
unless `--ids` names another list; `run --dry-run` prints every command and variable without starting
anything. The runner calls `prepare.sh` on the host and starts `run.sh` inside the egress-control sidecar
with the mounts `prepare.sh` wrote; it needs `SIDECAR_IMAGE` (`compare/metering/README.md`). `score` scores
the ids the run was prepared for and makes no model call (the answer-extraction call is part of the run).

Not included: the EarthBench rasters and answer keys (fetched with the benchmark), and Earth-Agent's code,
which `setup` clones.
