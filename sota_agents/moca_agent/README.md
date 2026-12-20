# MoCA-Agent (MoCA*)

MoCA-Agent answers numerical questions over financial tables and text: it decomposes a question into
atomic claims, lets four trader roles buy or sell them, and synthesizes a Python program from the
cleared claims, which it executes and verifies. In the paper it is the purpose-built agent of the rows
**MultiHiertt** and **FinanceMath**, printed as MoCA* because the released code lacks the baseline proposer.

- Upstream: https://github.com/UBC-NLP/MoCA-Agent at commit `f8004486749f7061e4f426320f71283e66a649a2`, MIT license.
- This folder: `recipe.yaml` (what the comparison system reads), `patches/` (two patches against the pinned
  commit, applied for both benchmarks), `run.sh` with its helpers (`prepare_multihiertt.py`, `rehydrate_multihiertt.py`,
  `check_ids_financemath.py`, `effort_guard.py`, `effort_audit.py`), `score.py`, `requirements.lock`, `NOTES.md`.

```
python -m compare sota check moca_agent                               # static check of the recipe
python -m compare sota setup moca_agent                               # clone at the pinned commit, apply and verify the patches, print the environment commands
python -m compare sota run   moca_agent <multihiertt|financemath> --name <run name> [--ids <ids.json>] [--dry-run]
python -m compare sota score moca_agent <multihiertt|financemath> --run <run name>
```

`run` takes the instances of `benchmarks/<benchmark>/paper_sample.json` unless `--ids` names another
list, and writes the run folder `$COMPARE_WORK/runs/<benchmark>/<run name>/`; `score` writes
`scores.jsonl` and `scores.aggregate.json` into it. `--dry-run` prints every command and variable and
starts nothing. MultiHiertt needs `SIDECAR_IMAGE` (the egress-control sidecar, `compare/metering/README.md`);
FinanceMath runs as a host process and accepts the whole split or a prefix of it.

Not included: the benchmark data. `setup` leaves the clone without data; NOTES.md says which file to
place under the clone's `data/raw/` (MultiHiertt's development split and FinanceMath's validation split).
The patch files are modified copies of lines of an MIT-licensed project and keep that license.
