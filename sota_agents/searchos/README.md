# SearchOS

SearchOS is a multi-agent web information-seeking system that fills entity-by-attribute tables with cited values.
In the paper it is the purpose-built agent of the GISA row (`gisa`).

Upstream: https://github.com/antins-labs/SearchOS at commit `31d9e4248f0256347f208a67346a0e7931553e81`, MIT.

This folder holds `recipe.yaml`, `patches/` (four patches against that commit), `requirements.lock`,
`searchos_sf_profiles.py` (the per-role model configuration), `sandbox_image/Dockerfile` (the sandbox image with
Chromium), `prepare.sh` (host side: sanitised questions, gold masks, mounts), `run.sh` (inside the
sandbox), `score.py` (the benchmark's official scorer applied to the agent's answers) and `NOTES.md`.

    python -m compare sota check searchos
    python -m compare sota setup searchos
    python -m compare sota run   searchos gisa [--ids <ids.json>] [--name <run name>] [--dry-run]
    python -m compare sota score searchos gisa --run <run name or folder>

Without `--ids`, `run` takes the 50 questions of the paper (`benchmarks/gisa/paper_sample.json`, whose
`instance_index` list holds the instance indices). A run needs `OPENAI_BASE_URL`, `OPENAI_API_KEY`,
`SERPER_API_KEY`, `SIDECAR_IMAGE` (`compare/metering/README.md`) and the sandbox image of
`sandbox_image/Dockerfile`; it has open web access, as the coding agent's tasks do. A Tavily or Jina key in the
caller's environment is not passed on: the recipe lists neither under `secrets`.

Not included: GISA's gold answers (they come from the benchmark's emitted tasks; the copy inside the SearchOS
clone is masked during a run).
