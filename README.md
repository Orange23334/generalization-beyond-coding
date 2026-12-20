# Generalization Beyond Coding: code of the comparison

This repository holds the code behind the paper "Generalization Beyond Coding: An Empirical Comparison of
Coding Agents and Purpose-Built Agents". The paper compares a general-purpose coding agent (Codex on
`gpt-5.6-sol`) with the comparable state-of-the-art (SOTA) purpose-built agent of each of 20 non-coding
benchmarks, with the same backbone model, the same instances and the same scorer on both sides. The repository
contains the procedure that builds a leaderboard per benchmark and proposes the SOTA agent, one comparison
system that runs a coding agent and a SOTA agent on the same benchmark instances, the definitions of the 20
benchmarks and the recipes of the 17 agents, the paired statistics that produce the results table, and the
codebook and aggregation of the trace analysis. Everything that is generated (datasets, tasks, runs) goes to a
work folder outside the tracked files, and every location, endpoint and model name is a variable.

## The method and where it is implemented

The paper's method (Section 3 and Figure 1) has four steps.

| Step | What it does | Paper | Code |
|---|---|---|---|
| 1. Identify the comparable SOTA agent | Build a leaderboard of published results for each benchmark, each score checked against a quotation, and propose the highest comparable purpose-built agent; a person selects it | Section 3.1, Appendix A | [`monitor/`](monitor/audit/README.md): the staged audit, the review page and the released snapshot of its records. The selection is recorded in `benchmarks/<slug>/run_policy.json` |
| 2. Run both agents on the same task | Turn the benchmark into an executable task with the benchmark's own scorer; run Codex and the SOTA agent's released code on the same backbone and instances; compare the paired scores | Section 3.2, Appendices C and D | [`benchmarks/`](compare/harness/README.md) (one folder per benchmark), [`compare/`](compare/harness/README.md) (tasks, coding-agent runs, SOTA-agent runs, metering, statistics), [`sota_agents/`](sota_agents/README.md) (one recipe per agent), [`results/`](results/README.md) |
| 3. Explain the differences from the traces | LLM annotators follow a written codebook to label failures and one-sided wins in both agents' traces; a person confirms the labels | Section 3.3, Appendices E and I | [`explain/`](explain/README.md): codebook, annotator briefs, aggregation and figures |
| 4. Test the explanations | Ablations give Codex the SOTA agent's data, tools or steps and run the comparison again | Section 4, Appendix I | the same comparison system on a changed task; there is no separate program |

[`docs/overview.md`](docs/overview.md) describes each step in more detail: what the paper says, which programs
carry it out, what they read and write, and which decisions a person makes.

## Layout

| Folder | What it holds | README |
|---|---|---|
| `monitor/audit/` | the staged audit that builds a leaderboard per benchmark and proposes SOTA agents | [`monitor/audit/README.md`](monitor/audit/README.md) |
| `monitor/web/` | the review page of the audit (template, build script, server) | [`monitor/web/README.md`](monitor/web/README.md) |
| `monitor/data/` | the released snapshot of the audit records that the page is built from | [`monitor/data/README.md`](monitor/data/README.md) |
| `compare/` | the comparison system and its command line `python -m compare`; `paths.py` and `env.sh` decide every location | this file, [`docs/overview.md`](docs/overview.md) |
| `compare/harness/` | materialize instances, emit Harbor tasks, the free gates, the staged run of a coding agent, scoring | [`compare/harness/README.md`](compare/harness/README.md) |
| `compare/coding_agents/` | one adapter per coding agent: `codex/`, `claude_code/` | [`compare/coding_agents/README.md`](compare/coding_agents/README.md) |
| `compare/sota/` | the generic runner of SOTA-agent recipes: check, setup, probe, run, score | [`compare/sota/README.md`](compare/sota/README.md) |
| `compare/metering/` | usage meter, egress proxy, sandbox, post-run gates, cost projection | [`compare/metering/README.md`](compare/metering/README.md) |
| `compare/services/embedding/` | an embedding service for the agents that retrieve with open-weight embedding models | [`compare/services/embedding/README.md`](compare/services/embedding/README.md) |
| `compare/stats/` | paired statistics, verdicts, the results table and the cost tables | [`results/README.md`](results/README.md) |
| `compare/third_party/harbor/` | two patches against the Harbor task runner | [`compare/third_party/harbor/README.md`](compare/third_party/harbor/README.md) |
| `benchmarks/<slug>/` | one folder per benchmark: dataset adapter, generator, evaluator, run policy, the instance ids of the paper's row | `benchmarks/<slug>/README.md` |
| `sota_agents/<id>/` | one recipe per purpose-built agent: pinned upstream commit, patches, run and score scripts | [`sota_agents/README.md`](sota_agents/README.md) (the contract), `sota_agents/<id>/README.md` |
| `explain/` | the trace analysis: codebook, briefs, aggregation, figures | [`explain/README.md`](explain/README.md) |
| `results/` | the benchmark settings of the statistics and the paper's results table | [`results/README.md`](results/README.md) |
| `tests/` | offline tests; `tests/run_offline.sh` runs them all | [`docs/reproduce.md`](docs/reproduce.md) |
| `docs/` | overview, reproduction, extension | [`docs/reproduce.md`](docs/reproduce.md), [`docs/extending.md`](docs/extending.md) |

## Quick start

The commands run from the repository root with Python 3.10 or newer; `python -m` puts the root on the import
path, so no installation is needed. The statistics and the tests need numpy, PyYAML and jsonschema
(`pip install -r requirements.txt` installs the core dependencies; the audit also needs `litellm` and `pypdf`).

### Without a model, Docker or a download

```bash
python -m compare --help                                   # the commands, in the order of the method
python -m compare sota list                                # the 17 recipes, one line each
python -m compare sota check reloop                        # static check of one recipe (no argument: all 17)
python -m compare sota run reloop industryor --dry-run --name demo   # every command and variable of a run; starts nothing
tests/run_offline.sh                                       # every offline test, a minute or two
```

`results/rows.csv` is the paper's results table; `report` prints it as the paper does, and `stats` computes such
a table from a records file of your own runs (`docs/reproduce.md`, section (d)):

```bash
python -m compare report --rows results/rows.csv --format md          # or --format tex
mkdir -p work
python -m compare stats  --records <records.csv> --out work/rows.csv  # one row per benchmark of your records
```

The benchmark monitor is built and served from the released snapshot:

```bash
python3 monitor/web/build.py                               # writes monitor/web/build/monitor.html (about 70 MB)
python3 monitor/web/serve.py --port 8777                   # then open http://127.0.0.1:8777/
```

### With a model endpoint, Docker and Harbor

These commands call a model and cost money. Copy `.env.example` to `.env`, fill in what you use, and load it:

```bash
cp .env.example .env            # set OPENAI_BASE_URL and OPENAI_API_KEY; BACKBONE_MODEL, SMALL_MODEL, COMPARE_WORK have defaults
set -a; . ./.env; set +a
```

`OPENAI_BASE_URL` and `OPENAI_API_KEY` name any OpenAI-compatible endpoint. `BACKBONE_MODEL` (default
`gpt-5.6-sol`) is the model both agents run on, and `SMALL_MODEL` (default `gpt-5.6-luna`) the model of the
auxiliary steps that the paper routes to a small model. `COMPARE_WORK` (default `./work`) receives everything
that is generated. `HARBOR` names the patched Harbor executable when it is not `harbor` on the `PATH`
(`compare/third_party/harbor/README.md` says how to apply the patches). Search keys (`TAVILY_API_KEY`,
`SERPER_API_KEY`, `JINA_API_KEY`), `HF_TOKEN` and `ANTHROPIC_API_KEY` are needed only by the benchmarks and agents
that use them (`ANTHROPIC_API_KEY` also by the `check` and `analyze` stages of `run`, which are skipped without it);
`.env.example` lists every variable with one line on what reads it.

**The coding agent on one benchmark** (IndustryOR; the instance ids and options of the paper's row are in
`benchmarks/industryor/paper_sample.json`):

```bash
python -m compare materialize industryor --ids benchmarks/industryor/paper_sample.json   # downloads the data
python -m compare emit industryor --prompt-form v1                                         # Harbor tasks under $COMPARE_WORK/tasks
python -m compare check web-policy --benchmark industryor                                  # free; no Docker
python -m compare run --tasks $COMPARE_WORK/tasks/industryor --agent codex --only manifest,delivery,oracle,nop,preflight
python -m compare run --tasks $COMPARE_WORK/tasks/industryor --agent codex                 # every stage: the free ones, the paid run, the checks after it
python -m compare score $COMPARE_WORK/jobs/<job>                                           # the benchmark's headline metric
```

The free stages build the images and check that staged files arrive, that a correct answer scores 1.0, that an
empty answer scores 0.0, and that the model endpoint is reachable from inside the egress sidecar. For an endpoint
other than api.openai.com, Codex also needs a provider file: copy `compare/coding_agents/codex/provider.example.toml`
and add `--ak config=<absolute path of the copy>` to the run.

**The SOTA agent on the same benchmark** (ReLoop; it runs as a host process, and its other requirements are in
`sota_agents/reloop/NOTES.md`):

```bash
python -m compare sota setup reloop --create-env           # clone at the pinned commit, apply and verify the patch, create the environment
python -m compare sota probe reloop industryor --name probe1
python -m compare sota run   reloop industryor --name full  # the ids of benchmarks/industryor/paper_sample.json
python -m compare sota score reloop industryor --run full   # scores.jsonl in $COMPARE_WORK/runs/industryor/full/
```

[`docs/reproduce.md`](docs/reproduce.md) covers the settings of every row, the scoring rules and what a new run
cannot reproduce exactly.

## What the repository contains and what it does not

The repository contains code, the benchmark definitions with the instance ids of every row, the agent recipes,
the released snapshot of the audit records, the per-benchmark settings of the statistics and the paper's results
table. It does not contain:

- benchmark data and reference answers: each dataset adapter downloads its dataset from the source that the
  benchmark's README names, under the license stated there;
- emitted tasks, Harbor jobs, runs of the agents and traces: they are generated under `$COMPARE_WORK`;
- the clones of the purpose-built agents: `python -m compare sota setup` creates them at the pinned commit;
- the patch files for ASTRA, CRIT, CacheRAG and GSEM, because these upstream projects state no license; the
  `NOTES.md` of each recipe describes every change, and `setup` expects the files in the recipe's `patches/`;
- scorer files of five benchmarks, because the projects they are copied from state no license (ASTRA for the
  SSTQA judge prompt, MortarBench, MatSciBench, FinanceMath) or a non-commercial one (CRAG); the MortarBench and
  MatSciBench generators are left out with them. Each benchmark's README names the files and the commit to fetch
  them from;
- the caches of the audit (paper full texts, citation lists, model answers).

The per-instance results of the paper are not part of the repository.

## Benchmarks and agents

The 20 rows of the paper's results table. The agent's license is the one its upstream repository states;
`patches` is the size of the recipe's patch series against the pinned commit.

| Benchmark (folder) | Name in the paper | Purpose-built agent (recipe) | Agent's upstream license | Agent patches |
|---|---|---|---|---|
| [`sstqa_zh`](benchmarks/sstqa_zh/) | SSTQA (zh) | ASTRA ([`astra`](sota_agents/astra/)) | none stated | 3, not included |
| [`test_of_time`](benchmarks/test_of_time/) | Test of Time | REMem-I ([`remem`](sota_agents/remem/)) | Apache-2.0 | 6, included |
| [`mortarbench`](benchmarks/mortarbench/) | MortarBench | CRIT ([`crit`](sota_agents/crit/)) | none stated | 3, not included |
| [`stark`](benchmarks/stark/) | STaRK-PrimeKG | ARK ([`ark`](sota_agents/ark/)) | MIT | 4, included |
| [`elaipbench`](benchmarks/elaipbench/) | ELAIPBench | AgentSPEX ([`agentspex`](sota_agents/agentspex/)) | Apache-2.0 | 1, included |
| [`frontierscience_research`](benchmarks/frontierscience_research/) | FrontierScience | FrontierAgent ([`frontieragent`](sota_agents/frontieragent/)) | Apache-2.0 | 8, included |
| [`biomni_eval1`](benchmarks/biomni_eval1/) | Biomni-Eval1 | S1-NexusAgent ([`s1_nexusagent`](sota_agents/s1_nexusagent/)) | Apache-2.0 | 10, included |
| [`crag`](benchmarks/crag/) | CRAG (KG) | CacheRAG ([`cacherag`](sota_agents/cacherag/)) | none stated | 3, not included |
| [`industryor`](benchmarks/industryor/) | IndustryOR | ReLoop ([`reloop`](sota_agents/reloop/)) | LicenseRef-ReLoop-Research-and-Education-1.0 | 1, included |
| [`chembench`](benchmarks/chembench/) | ChemBench | S1-NexusAgent ([`s1_nexusagent`](sota_agents/s1_nexusagent/)) | Apache-2.0 | 10, included |
| [`multihiertt`](benchmarks/multihiertt/) | MultiHiertt | MoCA* ([`moca_agent`](sota_agents/moca_agent/)) | MIT | 2, included |
| [`scitab`](benchmarks/scitab/) | SciTab | CoT+MIPROv2 ([`tabfact_dspy`](sota_agents/tabfact_dspy/)) | MIT | 4, included |
| [`matscibench`](benchmarks/matscibench/) | MatSciBench | S1-NexusAgent ([`s1_nexusagent`](sota_agents/s1_nexusagent/)) | Apache-2.0 | 10, included |
| [`financemath`](benchmarks/financemath/) | FinanceMath | MoCA* ([`moca_agent`](sota_agents/moca_agent/)) | MIT | 2, included |
| [`gisa`](benchmarks/gisa/) | GISA | SearchOS ([`searchos`](sota_agents/searchos/)) | MIT | 4, included |
| [`oolong`](benchmarks/oolong/) | OOLONG | EnSI-RAG ([`ensi_rag`](sota_agents/ensi_rag/)) | none stated | none |
| [`insightbench`](benchmarks/insightbench/) | InsightBench | DataSTORM ([`datastorm`](sota_agents/datastorm/)) | Apache-2.0 | 5, included |
| [`bright`](benchmarks/bright/) | BRIGHT | RARG ([`rarg`](sota_agents/rarg/)) | MIT | 2, included |
| [`medagentsbench`](benchmarks/medagentsbench/) | MedAgentsBench | GSEM ([`gsem`](sota_agents/gsem/)) | none stated | 6, not included |
| [`earthbench`](benchmarks/earthbench/) | EarthBench | Earth-Agent ([`earth_agent`](sota_agents/earth_agent/)) | MIT | 3, included |

MoCA* is the released MoCA-Agent, which lacks one unreleased component. EnSI-RAG runs without patches; because its
upstream project states no license, its run configuration is derived from the clone at run time instead of being
shipped. The entries of the table come from `results/benchmarks.csv`, `benchmarks/<slug>/run_policy.json` and
`sota_agents/<id>/recipe.yaml`.

## License

The code is released under the MIT License ([LICENSE](LICENSE)). The data in `monitor/data/` and `results/`
is released under CC BY 4.0 ([DATA_LICENSE](DATA_LICENSE)); quotations from papers and other material
reproduced in `monitor/data/` remain under the terms of their sources. Files that come from other projects
keep their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [licenses/](licenses/).

## How to cite

```bibtex
@article{sang2026generalization,
  title   = {Generalization Beyond Coding: An Empirical Comparison of Coding Agents and Purpose-Built Agents},
  author  = {Sang, Jiacheng and Liu, Shicheng and Ellis, Marquita and Lam, Monica S.},
  journal = {arXiv preprint},
  year    = {2026}
}
```
