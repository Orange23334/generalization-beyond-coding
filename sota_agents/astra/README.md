# ASTRA

ASTRA (arXiv:2604.08999) rebuilds each table as a tree with an LLM and answers a question twice, by tree navigation
and by code executed over the tree; a selector then picks one of the two answers. It is the purpose-built agent of the
row **SSTQA (zh)** (`sstqa_zh`) in the paper.

Upstream: https://github.com/zjukg/ASTRA, commit `b12d12a5e9fe011d46c2943adde75d96b3982d61`, license: none stated.

This folder holds `recipe.yaml` (the deployment in machine-readable form), `prepare.sh` (host-side preparation:
dataset copy without labels, mounts of the sandbox), `run.sh` (the run, with `preflight_inside.py` and the selector
`sstqa_zh_select.py`), `score.py` (with the judge-column script `sstqa_zh_score.py`), `requirements.lock` (Python
3.11) and `NOTES.md` (patches, operating point, data to prepare, checks).

    python -m compare sota setup astra
    python -m compare sota run   astra sstqa_zh --name <run name> [--ids <ids.json>]
    python -m compare sota score astra sstqa_zh --run <run name> --metered

`setup` clones upstream at the pinned commit, applies the patch series, verifies it and prints the commands that
create the Python environment (`--create-env` runs them). `run` calls `prepare.sh` on the host and then `run.sh`
inside the sidecar sandbox, behind the usage meter and the egress proxy; without `--ids` it takes the paper's 191
instances (`benchmarks/sstqa_zh/paper_sample.json`), and `--dry-run` prints every command and variable without
starting anything. `score` calls the judge model, so it is run with `--metered`, which counts the judge calls like
the agent's.

The patch files for this agent are not included in the repository because the upstream project states no license;
`NOTES.md` describes each change. `setup` and `run` expect the three files in `patches/` of this folder (`setup`
also takes `--patches-dir <folder>`). The benchmark data, the reference answers, the embedding model and the
benchmark folder's judge-prompt module (needed for scoring) are not included either; `NOTES.md` says where each
comes from.
