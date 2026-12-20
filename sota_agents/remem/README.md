# REMem-I

REMem (arXiv:2602.13530) extracts time-scoped facts from the given context with an LLM, indexes them for lexical and
embedding search, and, in its iterative variant REMem-I, answers with an agentic retriever of at most five steps. It
is the purpose-built agent of the row **Test of Time** (`test_of_time`) in the paper.

Upstream: https://github.com/intuit-ai-research/REMem, commit `d87840be922c9815a3c97ec24d9c25e4af5c295a`, license
Apache-2.0.

This folder holds `recipe.yaml` (the deployment in machine-readable form), `patches/` (six patches against the pinned
commit), `prepare.sh` (host-side preparation: empty cache tree, relay to the embedding service, mounts of the
sandbox), `run.sh` (the run), `relay.py` and `check_effort_on_wire.py` (helpers of the two scripts), `score.py` (exact
match through the benchmark's evaluator), `requirements.lock` (Python 3.12) and `NOTES.md`.

    python -m compare sota setup remem
    python -m compare sota run   remem test_of_time --name <run name> [--ids <ids.json>]
    python -m compare sota score remem test_of_time --run <run name>

`setup` clones upstream at the pinned commit, applies the six patches, verifies them and prints the commands that
create the Python environment (`--create-env` runs them; REMem itself is then installed from the clone, see the
header of `requirements.lock`). `run` calls `prepare.sh` on the host, `run.sh` inside the sidecar sandbox behind the
usage meter and the egress proxy, and `prepare.sh --stop` afterwards; it needs the embedding service of `NOTES.md`
to be up. Without `--ids` it takes the paper's 280 instances (`benchmarks/test_of_time/paper_sample.json`);
`--dry-run` prints every command and variable without starting anything. A run name is used once: a run starts
from an empty cache tree. `score` makes no model call.

Not included: REMem's code (it is cloned from upstream at the pinned commit), the benchmark data, which ships with the
upstream repository, and the NV-Embed-v2 model served by the embedding service.
