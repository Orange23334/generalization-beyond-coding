# CacheRAG (CRAG, knowledge-graph questions)

CacheRAG plans knowledge-graph API calls with a cache of earlier plans. It is the purpose-built
agent of the paper's CRAG (KG) row (578 instances, truthfulness).
Upstream: https://github.com/ysunbp/CacheRAG-code at commit `db58ba5f5cfdde70ea64080f0a5fc3020d48449e`;
the upstream project states no license.

This folder holds the recipe (`recipe.yaml`), the run script (`run.sh`, which starts upstream's
driver through `cacherag_run.py`), the scorer (`score.py`, which grades through
`benchmarks/crag/evaluator.py` with the benchmark's judge; the two scorer files it loads are not
included, see `benchmarks/crag/README.md`), the environment lock and `NOTES.md`.

    python -m compare sota setup cacherag
    python -m compare sota run   cacherag crag --name <run name>
    python -m compare sota score cacherag crag --run <run name> --metered --python <clone>/.venv/bin/python

`setup` needs the three patch files placed in `patches/` first (see below). `run` takes the ids from
`benchmarks/crag/paper_sample.json`, which names all 578 instances; the recipe accepts no other list
(`instance_selection: all`), so `run --limit` and `probe` refuse, and `CRAG_LIMIT` (`NOTES.md`) is
the smoke test. `run --dry-run` prints every command and variable without starting anything. The
scorer calls the benchmark's judge model, hence `--metered`; it needs the `openai` and `tokenizers`
packages, which the agent's environment has.

The run is order-dependent: it covers the whole set, sequentially, and is not resumed. It needs a
GPU for the router model and the CRAG mock API server (`NOTES.md` lists what to prepare).

The patch files for this agent are not included in the repository because the upstream project
states no license; `NOTES.md` describes each change. Data, mock API image and router weights are not included.
