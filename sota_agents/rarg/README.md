# RARG (BRIGHT)

RARG is the purpose-built agent of the BRIGHT row of the paper: a retrieval agent that searches the raw
corpus with ripgrep in an order given by a dense retriever.

- Upstream: https://github.com/LeqsNaN/RARG, commit `58ba60e93b868db928c0297e44713da4368a09c5`, MIT License
  (Copyright (c) 2026 Dongfu Jiang).
- `recipe.yaml` is the recipe the comparison system reads; `patches/` holds two patches, applied in order.
- `prepare.sh` (host: id mapping, gold-free query files, provenance record, mount list) and `run.sh` run
  `rarg_run.sh`, the repository's own wrapper script, once per BRIGHT domain.
- `build_indices.sh` with `bright_index_sanity.py` builds and checks the retrieval index.
- `score.py` scores the ranked lists with the evaluator in `benchmarks/bright`.
- `requirements.lock`: the Python 3.12 packages; `image/Dockerfile`: a run image with the GPU; `NOTES.md`: details.

    python -m compare sota setup rarg
    python -m compare sota run   rarg bright --name <run name> [--ids <ids.json>]
    python -m compare sota score rarg bright --run <run name>

`run` takes the ids from `benchmarks/bright/paper_sample.json` (the paper's 106 queries) unless `--ids`
names another list; `run --dry-run` prints every command and variable without starting anything. The runner
calls `prepare.sh` on the host and starts `run.sh` inside the egress-control sidecar, in the image
`rarg-run:gpu-env` (`image/Dockerfile`), with the mounts `prepare.sh` wrote; it needs `SIDECAR_IMAGE`
(`compare/metering/README.md`) and a GPU. The scorer makes no model call; its interpreter needs the
packages of the benchmark's evaluator (`pytrec_eval`; `benchmarks/bright/README.md`), and `score --python`
names another interpreter.

Not included: the retrieval index and the exported corpus (built with `build_indices.sh`), the embedding
model, the ripgrep binary, the benchmark's gold, and RARG's code, which `setup` clones.
