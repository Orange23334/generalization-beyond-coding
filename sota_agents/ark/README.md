# ARK

ARK (arXiv:2601.13969) explores a knowledge graph with two tools, BM25 search over node descriptions and neighborhood
expansion; three agents run in parallel and nodes are ranked by how many agents selected them. It is the purpose-built
agent of the row **STaRK-PrimeKG** (`stark`) in the paper.

Upstream: https://github.com/mims-harvard/ark, commit `8d3191b9de1ebf05a69ff88821edd08fc050760b`. License: MIT
according to the README; the repository has no LICENSE file.

This folder holds `recipe.yaml` (the deployment in machine-readable form), `patches/` (four patches against the pinned
commit), `prepare.sh` with `prepare_inputs.py` (host-side preparation: ids, question file without answers, mounts of
the sandbox), `run.sh` with `preflight_inside.py` (the run), `score.py` (Hit@1 and the other metrics through the
benchmark's evaluator), `requirements.lock` (Python 3.14) and `NOTES.md`.

    python -m compare sota setup ark
    python -m compare sota run   ark stark --name <run name> [--ids <ids.json>]
    python -m compare sota score ark stark --run <run name> --python <interpreter with torch and torchmetrics>

`setup` clones upstream at the pinned commit, applies the four patches, verifies them and prints the commands that
create the Python environment (`--create-env` runs them). `run` calls `prepare.sh` on the host and then `run.sh`
inside the sidecar sandbox, behind the usage meter and the egress proxy; it needs the graph, the question folder and
the BM25 index of `NOTES.md` in the clone. Without `--ids` it takes the paper's 700 instances
(`benchmarks/stark/paper_sample.json`); `--dry-run` prints every command and variable without starting anything.
`score` makes no model call; the benchmark's evaluator needs `torch` and `torchmetrics`, hence `--python`.

Not included: ARK's code (it is cloned from upstream at the pinned commit), the STaRK data and the BM25 index built
from it, and `torchmetrics`, which the benchmark's evaluator needs for scoring.
