# compare/sota: one runner for all purpose-built (SOTA) agents

Each purpose-built agent of the paper is a recipe, a folder `sota_agents/<id>/`. This package holds the
generic commands that read a recipe and do the same four things for every agent: check it, set up its
clone, run it behind the usage meter and the egress proxy, and score the run. The contract the recipes
follow is `sota_agents/README.md`; the metering layer is described in `compare/metering/README.md`.

    python -m compare sota <command> ...

Requirements: Python 3.10 or newer with PyYAML, `git` and `bash`. Docker is needed only by recipes
whose `sandbox` is `sidecar` or `own`.

| file | what it does |
|---|---|
| `recipe.py`, `schema/recipe.schema.json` | load a `recipe.yaml`, validate it against the contract, resolve per-benchmark keys |
| `check.py` | the static check |
| `setup.py` | clone at the pinned commit, apply and verify the patch series |
| `run.py` | prepare, start the metered and proxied environment and the sandbox, run |
| `score.py` | start the recipe's scorer and check the shape of `scores.jsonl` |
| `__main__.py` | the command line; `main(argv)` is what `python -m compare sota` calls |
| `check_alignment.py`, `schema/alignment.schema.json`, `schema/comparator_spec.schema.json` | optional declaration of what is held equal between the two agents |

## Commands

| command | what it does |
|---|---|
| `list` | one line per recipe: agent, benchmarks, sandbox, patches, whether it conforms |
| `show <id>` | one recipe in full, with the settings resolved per benchmark |
| `check [<id> ...]` | static check: schema, files, script arguments, shell syntax, Python syntax, benchmarks, patches, network. Starts nothing. Exit 1 when a recipe has an error |
| `setup <id>` | clone the upstream repository at the pinned commit into `$COMPARE_AGENTS_DIR/<id>` (or use the clone that is there), apply the patch series, verify it, print the commands that create the Python environment. A recipe whose series depends on the benchmark gets one clone per benchmark, `$COMPARE_AGENTS_DIR/<id>.<benchmark>` (`--benchmark <slug>` sets up one) |
| `probe <id> <benchmark>` | `run` on the first instance of the ids file, to measure what one instance costs |
| `run <id> <benchmark>` | the run |
| `score <id> <benchmark> --run <folder>` | the recipe's scorer on a run folder |

Every command takes `--help`. Options that matter:

- `setup --check-only [--source <dir>]` applies the series to a temporary export of the pinned commit
  and deletes it; the clone is not changed. `--source` is a clone that contains the pinned commit or a
  tree exported from it (`git archive`). `setup --create-env` runs the environment commands instead of
  printing them.
- `run --ids <file>` names the instances (default `benchmarks/<benchmark>/paper_sample.json`),
  `--limit N` takes the first N, `--name` names the run. `--dry-run` prints every command and every
  variable the runner sets, with credentials as names only, the value `METER_STRIP_KEYS` will have
  for the usage meter, and for a `run.sh` that enters a sandbox itself the bind and bridge
  addresses; it starts nothing; `--dry-run --json`
  prints the same as JSON. `--env NAME=VALUE` passes a recipe-specific setting to `prepare.sh` and
  `run.sh`; `--secret NAME` forwards a credential variable the recipe does not list.
- `score --metered` runs the scorer behind the usage meter, for scorers that call a judge model.
  Arguments after `--` go to the recipe's `score.py`.

## What `setup` verifies

The patch series is checked by reconstruction: the files the series touches are taken as they are at
the pinned commit, the series is applied to them in recipe order in a temporary folder, and the result
must be byte-identical to the working tree of the clone. `setup` first proves the whole series on a
temporary export, so a patch that fails in the middle cannot leave a clone half patched. An existing
clone is never moved or cleaned: one at another commit, or with tracked files that are not "pinned
commit plus series", is refused with the list of files. Untracked files (data, indexes, an
environment) do not matter. `run` repeats the verification before it starts anything.

These checks read source files only. git is run without the user's configuration and with content
filters switched off, so a file tracked with Git LFS appears as its pointer text and nothing is
fetched or written in the clone. The only network call of this package is the `git clone` that
`setup` makes when no clone exists (and the package manager with `--create-env`).

## What `run` does

1. It loads the recipe and refuses one that does not conform to the contract.
2. It reads the ids file and writes the ids it will pass on to `<run folder>/sota_ids.json`.
3. It calls the recipe's `prepare.sh` on the host, when the recipe names one.
4. It starts `compare/metering/probe.sh` in the mode the recipe declares (host process, sidecar
   entered by the runner with the recipe's mounts and image, or host side with the meter and the proxy
   also on the Docker bridge) with the recipe's extra hosts and deny list, and `run.sh` as its command.
5. It performs the recipe's `after_run` actions, also when the run failed.
6. It appends what it did to `<run folder>/sota_run.json` (commands, variables without credential
   values, exit statuses).

The usage meter never inherits `METER_STRIP_KEYS` from the caller: the runner removes it from the
environment of every step and sets it for `probe.sh` only to what the recipe declares under
`meter_strip_keys`. Without that key the meter forwards every request unchanged.

The run folder is `$COMPARE_WORK/runs/<benchmark>/<run name>/`. A recipe that takes one instance per
sandbox gets a folder `<run name>.<id>` per instance and a folder `<run name>/` with a link to each.
The exit status of `run` is the exit status of `run.sh`; 2 is a usage error or a recipe that does not
conform, 3 a refusal before anything was started.

A run receives only the credential variables its recipe lists under `secrets`. `run`, with or
without `--dry-run`, refuses an id list that the recipe's `instance_selection` excludes (`prefix`:
not 0..k-1 in order; `all`: not the whole set), `--env METER_STRIP_KEYS=...`, and for a recipe whose
`run.sh` enters a sandbox itself a `PROXY_SANDBOX_BIND` other than `DOCKER_BRIDGE_IP` or a
`PROXY_SANDBOX_CIDR` that does not contain it. Before a real run the runner also refuses when `OPENAI_BASE_URL` or `OPENAI_API_KEY` is missing, when a sidecar recipe has no
`SIDECAR_IMAGE`, when the clone is absent or not verified, and when an order-dependent recipe would
start in a folder that already holds a run.

## Worked example: ReLoop on IndustryOR

ReLoop runs as a host process and its patch is part of the repository. Work root and endpoint:

    export COMPARE_WORK=$PWD/work
    export OPENAI_BASE_URL=<an OpenAI-compatible endpoint>   OPENAI_API_KEY=<its key>

Check the recipe, then set up the clone. `setup` clones, applies the one patch, verifies it and
prints the commands for the environment:

    python -m compare sota check reloop
    python -m compare sota setup reloop
    python -m compare sota setup reloop --create-env        # or run the printed commands yourself

`sota_agents/reloop/NOTES.md` lists what else the run needs; `run.sh` itself checks for the
materialized instances of the benchmark under `$COMPARE_WORK/instances/industryor/_cmp/variables`.

Look at what a run will do before starting it:

    python -m compare sota run reloop industryor --dry-run --name demo

    agent       reloop (ReLoop), upstream https://github.com/junbolian/ReLoop.git at 176a79072312
    benchmark   industryor (web_mode none)
    instances   100 id(s) from benchmarks/industryor/paper_sample.json; selection any
    sandbox     host
    network     allowed: the model endpoint (meter only), 0 tool host(s) of the benchmark; ...
    meter       METER_STRIP_KEYS=(cleared: the meter forwards every request unchanged)
    run folder  $COMPARE_WORK/runs/industryor/demo
    step 1/1  run  [host process behind the usage meter and the egress proxy]
      $ bash compare/metering/probe.sh industryor demo '' 'COMPARE_WORK=... AGENT_DIR=... bash
          sota_agents/reloop/run.sh --benchmark industryor --ids .../demo/sota_ids.json --out .../demo'
      set by the runner:
        AGENT_DIR=$COMPARE_WORK/agents/reloop
        ...
      read from the caller's environment:
        OPENAI_API_KEY=(set, value not shown)
    dry run: nothing was started

(The listing is abridged, and paths are shown relative to the repository.)

Measure one instance, then project the cost of the full set with the command `probe` prints:

    python -m compare sota probe reloop industryor --name probe1
    python3 compare/metering/cost_gate.py --logs $COMPARE_WORK/runs/industryor/probe1 --instances 1 \
            --full-set 100 --model "$BACKBONE_MODEL" --benchmark industryor --system reloop

Run the paper's instances and score them:

    python -m compare sota run   reloop industryor --name full
    python -m compare sota score reloop industryor --run full

`score` writes `$COMPARE_WORK/runs/industryor/full/scores.jsonl`, one line per instance with `id`,
`score`, `correct` and `answer`, and the aggregate beside it. The same folder holds `usage.jsonl`
(every model call), `egress.jsonl` (every connection attempt) and `probe.out` (the console of the
run); `compare/metering/README.md` says how to read them and how to run the post-run gates.

A recipe with a sidecar differs in two places only: it needs `SIDECAR_IMAGE` (see
`compare/metering/README.md`), and its dry run shows a `prepare` step and the mount list.

## Tests

    python3 -m unittest discover -s tests/sota -p "test_*.py" -v

The tests need no key, no Docker and no network. They validate the 17 recipes against the schema,
exercise the patch-series check on a small git repository made in a temporary folder, plan runs of
every sandbox mode with `--dry-run`, and run one toy recipe end to end through `probe.sh` with a
`run.sh` that calls no model.
