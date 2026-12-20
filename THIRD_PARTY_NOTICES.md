# Third-party notices

The code written for this repository is licensed under the MIT License (`LICENSE`), and its data
files under CC BY 4.0 (`DATA_LICENSE`). Every file or part of a file listed below that comes from
another project keeps that project's license.

This repository contains material from other projects in four forms:

- **patch files** (`*.patch`) against a pinned commit of an upstream repository. Besides our
  changes, a patch reproduces lines of the upstream file as context and as removed lines. Each patch
  file starts with a note that names the project, the address, the commit and the license; the
  diff below the note applies with `git apply`.
- **copies** of upstream source files, verbatim or modified, mostly the scorers of the benchmarks
  (`benchmarks/<slug>/_official_*.py`). Each copy starts with an origin header (project, address,
  commit, license, whether it is modified). Several evaluators check the SHA-256 of these files, so
  they are kept byte for byte below the header.
- **adapted code** inside a file of ours: a function, a prompt string or a constant taken or
  re-expressed from an upstream file. The docstring or a comment of that file names the origin.
- **configuration derived from upstream**: a modified copy of an upstream configuration file, and
  the package lists (`requirements.lock`, `environment.yml`) of the environments the experiments
  used. A package list names packages and versions; it contains no code of those packages.

The license texts that must travel with these copies are in `licenses/` (see
`licenses/README.md`). Apache-2.0 appears there once, as `licenses/Apache-2.0.txt`; it applies to
every Apache-2.0 project below. Where a project's license file gives no copyright line, the entry
says "copyright line not available".

The repository redistributes no benchmark data (section 5).

## 1. Task runner

### Harbor

- Address: https://github.com/harbor-framework/harbor
- Pinned commit: `66af0501016cb69dd1bb186010d7b02632c7f63b` (Harbor 0.20.0); the wheel patch also
  applies to the harbor 0.21.0 package.
- License: Apache-2.0 (`licenses/Apache-2.0.txt`); copyright line not available.
- Files in this repository:
  - `compare/third_party/harbor/0001-codex-stdin-prompt.patch` (patch of
    `src/harbor/agents/installed/codex.py`): an oversized Codex prompt is sent through standard
    input instead of the command line.
  - `compare/third_party/harbor/0002-claude-code-prompt-via-file.patch` (patch of
    `src/harbor/agents/installed/claude_code.py` and its unit tests): the Claude Code prompt is
    uploaded as a file and piped to `claude --print`.
  - `compare/third_party/harbor/0002-claude-code-prompt-via-file.wheel.patch`: the same change for
    an installed harbor package, without the tests.
  - `compare/metering/harbor_gost_nosniff.yaml`: modified copy of
    `src/harbor/environments/docker/harbor-docker-egress-control-sidecar/gost.yaml`; the three
    `sniffing` keys are removed.

## 2. Purpose-built agents

Each recipe folder `sota_agents/<id>/` names its upstream repository, commit and license in
`recipe.yaml` and `README.md`. The recipes below include patch files or other upstream material.
The recipes of ASTRA, CacheRAG, GSEM and EnSI-RAG include no upstream material; in the CRIT recipe,
`score.py` and `check_document.py` re-implement parts of MortarBench's `eval.py` (section 6).

### AgentSPEX (recipe `agentspex`, benchmark ELAIPBench)

- Address: https://github.com/ScaleML/AgentSPEX
- Pinned commit: `b36677cee53eb5f2557f13bdf25dfb906b862fd1`
- License: Apache-2.0 (`licenses/Apache-2.0.txt`); copyright line not available.
- Files in this repository:
  - `sota_agents/agentspex/patches/0001-slim-sandbox-profile.patch` (patch): a minimal sandbox
    profile for the tool server.
  - `sota_agents/agentspex/elaipbench_agent_medium.template.yaml`: modified copy of
    `src/benchmarks/elaipbench/elaipbench_agent.yaml`; the model name becomes a placeholder, the
    temperature line is removed and the reasoning effort is set to medium.
  - `benchmarks/elaipbench/_official_parser.py`: verbatim copy of
    `src/benchmarks/elaipbench/evaluate.py` (origin header added).
  - `benchmarks/elaipbench/evaluator.py`: contains `parse_answer`, `_parse_single_answer` and
    `_parse_multi_answer` of that file verbatim; the rest of the file is ours.
  - `benchmarks/elaipbench/dataset_adapter.py`: quotes the two prompt strings of
    `src/benchmarks/elaipbench/prompts.py`, unmodified.

### ARK (recipe `ark`, benchmark STaRK-PrimeKG)

- Address: https://github.com/mims-harvard/ark
- Pinned commit: `8d3191b9de1ebf05a69ff88821edd08fc050760b`
- License: MIT as stated in the README ("ARK is released under the MIT License."); the repository
  has no LICENSE file. Copyright line not available. `licenses/MIT-ARK.txt`.
- Files in this repository:
  - `sota_agents/ark/patches/0001-gateway-model-name.patch`,
    `0002-effort-medium-always-sent-timeout.patch`, `0003-select-instances-by-harbor-index.patch`,
    `0004-declare-tool-choice-for-gateway-model.patch` (patches): an OpenAI-compatible model name is
    accepted, the reasoning effort (default medium) and the request timeout come from the
    environment, instances are selected by index, and `tool_choice` is passed through.
  - `sota_agents/ark/score.py`: `combined()` re-expresses the vote of `eval.py::load_metrics_df`.

### DataSTORM (recipe `datastorm`, benchmark InsightBench)

- Address: https://github.com/stanford-oval/DataSTORM
- Pinned commit: `29ba2031290e40a388ce548582d4e43bbac05d72`
- License: Apache-2.0 (`licenses/Apache-2.0.txt`), with a NOTICE file reproduced in
  `licenses/NOTICE-DataSTORM.txt` (Copyright 2026 Stanford Open Virtual Assistant Lab).
- Files in this repository:
  - `sota_agents/datastorm/patches/0001-env-switches-endpoint-model-cache.patch` to
    `0005-get-llm-omits-temperature-for-gpt5.patch` (5 patches; each carries the NOTICE text in
    its header): database, endpoint and model switches, the reasoning effort, literal parsing of
    action arguments, a lazily created Docker client, and no temperature for gpt-5-family models.
  - `sota_agents/datastorm/datastorm_run.py`: copies the three prompt strings of the rewrite step
    and re-implements the search flags, the insight extraction and the rewrite step of
    `eval/insight_bench_ablation/run_datastorm_ablation.py` (modified).
  - `benchmarks/insightbench/dataset_adapter.py` downloads the DataSTORM archive at the pinned
    commit at run time and reads only its published scores; nothing of it is stored here.

### Earth-Agent (recipe `earth_agent`, benchmark EarthBench)

- Address: https://github.com/opendatalab/Earth-Agent
- Pinned commit: `ca1dfaef750654331308a434966d307f1728fd90`
- License: MIT, Copyright (c) 2026 OpenDataLab (`licenses/MIT-Earth-Agent.txt`).
- Files in this repository:
  - `sota_agents/earth_agent/patches/0001-gdal-create-str-path.patch`,
    `0002-perception-model-results-path.patch`, `0003-sm3det-dispatch-from-the-shipped-table.patch`
    (patches): GDAL paths as strings, the expert-model table found relative to the repository,
    SM3Det calls served from that table.
  - `sota_agents/earth_agent/earthagent_run.py`: the system prompt of
    `scripts/langchain_gpt5_autoplan.py` copied, its query construction re-implemented (modified).
  - `sota_agents/earth_agent/earthbench_polish.py`: prompt, system message, regular expressions
    and fallback of `process/polish_answer.py` copied; endpoint and model are configurable
    (modified).
  - `sota_agents/earth_agent/environment.yml`: environment derived from upstream's
    `requirements.txt` (package list).
  - `benchmarks/earthbench/_official_end_to_end.py`: verbatim copy of
    `evaluate/end_to_end_single.py` (origin header added).
  - `benchmarks/earthbench/dataset_adapter.py`: the system preamble of
    `scripts/langchain_gpt5_autoplan.py` without its first ATTENTION item, and its
    autonomous-planning test.

### FrontierAgent (recipe `frontieragent`, benchmark FrontierScience-Research)

- Address: https://github.com/ApodexAI/FrontierAgent
- Pinned commit: `9e533db6f6c34d16037ee5ec964c479d0eb51cde`
- License: Apache-2.0 (`licenses/Apache-2.0.txt`); copyright line not available.
- Files in this repository:
  - `sota_agents/frontieragent/patches/0001-omit-rejected-sampling-params.patch` to
    `0008-reader-must-not-launder-a-denied-host.patch` (8 patches): sampling parameters the
    endpoint refuses are omitted, egress goes through the run's proxy, reasoning effort for the
    summariser and the judge, a judge preflight, and a page reader that does not fetch a host the
    proxy denies. Patch 0004 adds `workflows/agent_team/profiles/gateway_responses.yaml`, a
    modified copy of upstream's `workflows/agent_team/profiles/benchmark.yaml`.
  - `sota_agents/frontieragent/requirements.lock` (package list).

### MoCA-Agent (recipe `moca_agent`, benchmarks MultiHiertt and FinanceMath)

- Address: https://github.com/UBC-NLP/MoCA-Agent
- Pinned commit: `f8004486749f7061e4f426320f71283e66a649a2`
- License: MIT, Copyright (c) 2026 The MoCA-Fin Authors (`licenses/MIT-MoCA-Agent.txt`, which also
  carries upstream's note that the repository redistributes no benchmark data).
- Files in this repository:
  - `sota_agents/moca_agent/patches/0001-omit-temperature.patch`,
    `0002-reasoning-effort-medium.patch` (patches).
  - `benchmarks/multihiertt/_official_moca_config.py`, `benchmarks/multihiertt/_official_moca_executor.py`:
    verbatim copies of `mocafin/config.py` and `mocafin/executor.py` (origin header added).

### RARG (recipe `rarg`, benchmark BRIGHT)

- Address: https://github.com/LeqsNaN/RARG
- Pinned commit: `58ba60e93b868db928c0297e44713da4368a09c5`
- License: MIT, Copyright (c) 2026 Dongfu Jiang (`licenses/MIT-RARG.txt`).
- Files in this repository: `sota_agents/rarg/patches/0001-responses-api-adapter.patch`,
  `sota_agents/rarg/patches/0002-activate-local-ripgrep.patch` (patches): model calls through the
  Responses API; the bundled ripgrep binary on the PATH.

### ReLoop (recipe `reloop`, benchmark IndustryOR)

- Address: https://github.com/junbolian/ReLoop
- Pinned commit: `176a79072312db335aaab5169301d98d118a2380`
- License: ReLoop Research and Education License, Version 1.0, Copyright (c) 2025 Junbo Jacob Lian
  and contributors. The license asks that its copyright notice and its full text accompany every
  copy or substantial portion: `licenses/ReLoop-Research-and-Education-License-1.0.txt` and
  `sota_agents/reloop/LICENSE.ReLoop` (identical texts). ReLoop's README names MIT; the LICENSE
  file is the text reproduced here.
- Files in this repository:
  - `sota_agents/reloop/patches/0001-treat-gpt5-as-a-reasoning-model-and-pin-the-effort.patch`
    (patch).
  - `benchmarks/industryor/evaluator.py`: `pass_check` adapted from `run_ablation.py` (default
    tolerance argument, no type annotations); the file's header carries the license text.

### REMem (recipe `remem`, benchmark Test of Time)

- Address: https://github.com/intuit-ai-research/REMem
- Pinned commit: `d87840be922c9815a3c97ec24d9c25e4af5c295a`
- License: Apache-2.0 (`licenses/Apache-2.0.txt`); copyright line not available.
- Files in this repository:
  - `sota_agents/remem/patches/0001-embedding-base-url-from-env.patch` to
    `0006-bm25-topk-clamp-and-no-exit.patch` (6 patches): endpoint and model from the environment,
    unsupported parameters dropped, the index keyed by the dataset row, the reasoning effort, a
    clamped BM25 top-k.
  - `benchmarks/test_of_time/evaluator.py`: `_official_em` re-expresses the exact-match rule of
    `examples/tot_semantic_overall_eval.py`, lines 116-126 (modified).

### S1-NexusAgent (recipe `s1_nexusagent`, benchmarks Biomni-Eval1, ChemBench, MatSciBench)

- Address: https://github.com/CASIA-LM/S1-NexusAgent
- Pinned commit: `be56be5e22b2ca1f4e28011bd81a8e55796b4b73`
- License: Apache-2.0, Copyright 2026 S1-NexusAgent Contributors (`licenses/Apache-2.0.txt`).
- Files in this repository: `sota_agents/s1_nexusagent/patches/0001-backbone-shim.patch` to
  `0010-executor-supervisor-timeout-600s.patch` (10 patches): the backbone through the Responses
  API, optional report upload, the executor's reply cut at the first execute tag, the reasoning
  effort, search settings, sandbox timeouts and kernel recovery, tool-call content flattening, and
  a longer executor timeout. `sota_agents/s1_nexusagent/sandbox_site/` is our own code.

### SearchOS (recipe `searchos`, benchmark GISA)

- Address: https://github.com/antins-labs/SearchOS
- Pinned commit: `31d9e4248f0256347f208a67346a0e7931553e81`
- License: MIT, Copyright (c) 2026 SearchOS contributors (`licenses/MIT-SearchOS.txt`).
- Files in this repository: `sota_agents/searchos/patches/0001-provider-websearch.patch` to
  `0004-token-usage-from-responses-api.patch` (4 patches): a provider web-search backend (a new
  file of ours), the evaluation temperature from the profile, a Responses API content shim, and
  token usage from the Responses API.

### tabfact-prompt-optimization, "CoT+MIPROv2" (recipe `tabfact_dspy`, benchmark SciTab)

- Address: https://github.com/xiaodu0123/tabfact-prompt-optimization
- Pinned commit: `df4beb245b57846b85d451ef00d63872d352bf5c`
- License: MIT, Copyright (c) 2026 Xiaotang Du (`licenses/MIT-tabfact-prompt-optimization.txt`).
- Files in this repository:
  - `sota_agents/tabfact_dspy/patches/0001-lm-escape-hatch.patch`, `0002-scitab-data-path.patch`,
    `0004-reasoning-effort-medium.patch`, `0005-effort-empty-means-medium.patch` (patches).
  - `sota_agents/tabfact_dspy/scitab_clean.py`: the token list and `clean_text` of
    `scripts/process_data/process_mmsci.py` and `table_formater` of `scripts/utils.py`, adapted
    (modified).

## 3. Benchmark scorers and prompts

Scorers of AgentSPEX, Earth-Agent, MoCA-Agent, ReLoop and REMem are listed with those projects in
section 2.

### Biomni (Biomni-Eval1)

- Address: https://github.com/snap-stanford/Biomni
- Pinned commit: `400c1f366b96a35ca253e13c9b06c5076af41d65`
- License: Apache-2.0 (`licenses/Apache-2.0.txt`); copyright line not available.
- Files: `benchmarks/biomni_eval1/_official_biomni_eval.py`, verbatim copy of
  `biomni/eval/biomni_eval1.py` (origin header added).

### ChemBench

- Address: https://github.com/lamalab-org/chembench (PyPI release chembench 0.3.0)
- Pinned commit: `45f8bad062fe552810c52be3a328d5da8597ed30` (recorded by the adapter)
- License: MIT, Copyright (c) 2024 ChemBench maintainers (`licenses/MIT-ChemBench.txt`).
- Files: `benchmarks/chembench/_official_chembench_metrics.py`, verbatim copy of
  `src/chembench/metrics.py` of the 0.3.0 source distribution (origin header added).

### EoM (FrontierScience-Research)

- Address: https://github.com/zhentingqi/EoM
- Pinned commit: `d608a2874340d08b5564cb16d558ffcefa5996a3`
- License: MIT as stated in the README and in `pyproject.toml`; the repository has no LICENSE file.
  Copyright line not available. `licenses/MIT-EoM.txt`.
- Files: `benchmarks/frontierscience_research/evaluator.py`: `RUBRIC_JUDGE_PROMPT` copied unchanged
  from `hayekmas/adapters/researchworld/prompts.py`; `_parse_judge_response` adapted from
  `hayekmas/adapters/researchworld/env.py` (modified).

### GISA

- Address: https://github.com/RUC-NLPIR/GISA
- Pinned commit: `12f615017fd4e8ac0ba853fdac1fe60d5b1296cb`
- License: Apache-2.0 (`licenses/Apache-2.0.txt`); the appendix of its LICENSE file reads
  "Copyright [2026] [Yutao Zhu]".
- Files: `benchmarks/gisa/_official_gisa_eval.py`, verbatim copy of `eval_script/run_evaluation.py`
  (origin header added); `benchmarks/gisa/generator.py` quotes the answer-format block of
  `eval_script/prompts.py::BASE_MODEL_PROMPT`, unmodified.

### InsightBench

- Address: https://github.com/ServiceNow/insight-bench
- Pinned commit: `33c27c1282cb7ed73267d36fb84e27b6ea8aac2b`
- License: MIT, Copyright (c) 2024 ServiceNow (`licenses/MIT-InsightBench.txt`).
- Files: `benchmarks/insightbench/_official_eval_utils.py`, `_official_metrics.py`,
  `_official_metrics_utils.py`, `_official_prompts.py`: verbatim copies of
  `insightbench/utils/eval_utils.py`, `insightbench/metrics.py`, `insightbench/utils/metrics_utils.py`
  and `insightbench/prompts/__init__.py` (origin headers added). `benchmarks/insightbench/evaluator.py`
  re-expresses the aggregation of `metrics.py::compute_g_eval_o2m` over a precomputed matrix.

### MedAgentsBench

- Address: https://github.com/gersteinlab/MedicalAgentsBench
- Pinned commit: `79dfe97784f0e8e127703d6317ad5c0974e05f97`
- License: MIT, Copyright (c) 2025 Gerstein Lab (`licenses/MIT-MedAgentsBench.txt`).
- Files: `benchmarks/medagentsbench/_official_grader.py`, verbatim copy of `output/utils.py`
  (origin header added).

### MultiHiertt

- Address: https://github.com/psunlpgroup/MultiHiertt
- Pinned commit: `45bd9ccdf3142ea059bd5e69c0afb83437fa539c`
- License: MIT, Copyright (c) 2022 Penn State NLP Group (`licenses/MIT-MultiHiertt.txt`).
- Files: `benchmarks/multihiertt/_official_mh_evaluate.py`, `_official_mh_utils.py`,
  `_official_mh_program_generation_utils.py`, `_official_mh_span_selection_utils.py`: verbatim
  copies of `evaluate.py`, `utils/utils.py`, `utils/program_generation_utils.py` and
  `utils/span_selection_utils.py` (origin headers added). A comment in the upstream
  `utils/span_selection_utils.py` states that its DROP evaluation functions were copied from
  https://github.com/allenai/allennlp-reading-comprehension (`allennlp_rc/eval/drop_eval.py`), an
  archived repository for which GitHub reports no license.

### OOLONG

- Address: https://github.com/abertsch72/oolong
- Pinned commit: `0bb7eabe839218fee7fe8d007f41cfc2fd3ae24c`
- License: MIT, Copyright (c) 2025 Amanda Bertsch (`licenses/MIT-OOLONG.txt`).
- Files: `benchmarks/oolong/evaluator.py`, adapted from `src/eval/eval_helpers.py` and
  `src/eval/eval_script_batched.py` (modified: arranged into this repository's evaluator interface).

### STaRK

- Address: https://github.com/snap-stanford/stark
- Pinned commit: `b246b9490b1dc216892ce78303140014506932c1` (PyPI stark-qa 1.1.0)
- License: MIT, Copyright (c) 2024 Shirley Wu (`licenses/MIT-STaRK.txt`).
- Files: `benchmarks/stark/_stark_qa_evaluator.py`, verbatim copy of `stark_qa/evaluator.py`
  (origin header added); `benchmarks/stark/dataset_adapter.py`: `_doc_info`, `_clean_dict` and
  `_GENE_PROTEIN_TEXT_EXPLAIN` re-express `stark_qa/skb/prime.py::get_doc_info` and
  `stark_qa/tools/process_text.py::clean_dict` (modified). `benchmarks/stark/dataset_adapter.py` and
  `benchmarks/stark/evaluator.py` also restate the candidate ranges and the metric list of the
  official leaderboard (Hugging Face Space snap-stanford/stark-leaderboard, `app.py`).

### ST-Raptor (SSTQA)

- Address: https://github.com/weAIDB/ST-Raptor (now served as OpenDataBox/ST-Raptor)
- Pinned commit: none; the scoring rule and the prompt were taken from the default branch.
- License: MIT, Copyright (c) 2025 ST-Raptor Project Authors (`licenses/MIT-ST-Raptor.txt`).
- Files: `benchmarks/sstqa_zh/_official_sstqa_eval.py` re-expresses `ai_evaluate.py::is_equal` and
  `evaluate` (modified; the rule is unchanged); `benchmarks/sstqa_zh/dataset_adapter.py` quotes
  `utils/prompt_template.py::evaluation_prompt_en`, unmodified.

### ASTRA paper (SSTQA)

- Source: Guo et al., "ASTRA: Adaptive Semantic Tree Reasoning Architecture", arXiv:2604.08999,
  appendix "Implementation of Evaluation Metrics".
- Files: `benchmarks/sstqa_zh/dataset_adapter.py` (`ASTRA_JUDGE_PROMPT`) quotes the paper's judge
  prompt; `benchmarks/sstqa_zh/_astra_judge.py` is our code around it. No code of the ASTRA
  repository is included.

### Scorers re-implemented without copying

`benchmarks/financemath/evaluator.py` adapts the numeric normalization and tolerance rule of
`utils/evaluation_utils.py` of https://github.com/yale-nlp/FinanceMath (commit
`bdddc58655947475da852e241b96a7dbd1478742`; the GitHub repository states no license, the dataset
card states MIT); it is written anew and copies no upstream file. `benchmarks/bright/evaluator.py`
calls `pytrec_eval` the way BRIGHT's `retrievers.py` does; `benchmarks/scitab/evaluator.py`
re-implements the metrics from the paper of its SOTA agent. Neither copies upstream code.

## 4. Coding-agent tools (pointers only)

Nothing of these tools is included; the harness installs them in each task container.

| tool | address | version used | license |
|---|---|---|---|
| Codex CLI | https://github.com/openai/codex (npm package `@openai/codex`) | 0.149.1 | Apache-2.0 |
| Claude Code | https://github.com/anthropics/claude-code (npm package `@anthropic-ai/claude-code`) | 2.1.319 | proprietary; use is subject to Anthropic's terms |

## 5. Datasets (pointers only)

The repository redistributes no benchmark data and no gold answers. The adapters in
`benchmarks/<slug>/dataset_adapter.py` download each dataset from its source at the pinned revision
into `$COMPARE_WORK/datasets/`; you use the data under its own license. The repository contains
only instance id lists (`benchmarks/<slug>/paper_sample.json`, `benchmarks/scitab/paper_test_split_429.json`,
`sota_agents/tabfact_dspy/scitab_overlap_ids.json`). Each benchmark README gives the source and
the license its authors state:

| benchmark | source | license stated by the authors |
|---|---|---|
| SSTQA (zh) | https://github.com/zjukg/ASTRA (`dataset/SSTQA-zh/`); originates in https://github.com/weAIDB/ST-Raptor | ASTRA: none stated; ST-Raptor: MIT |
| Test of Time | https://huggingface.co/datasets/baharef/ToT | CC BY 4.0 |
| MortarBench | https://github.com/mtoles/MortarBench; mirror https://huggingface.co/datasets/ManavMunjal/MortarBench | Hugging Face card: CC BY 4.0; GitHub: none stated |
| STaRK-PrimeKG | https://huggingface.co/datasets/snap-stanford/stark | CC BY 4.0 |
| ELAIPBench | https://huggingface.co/datasets/KangKang625/ELAIPBench | MIT |
| FrontierScience-Research | https://huggingface.co/datasets/openai/frontierscience | Apache-2.0 |
| Biomni-Eval1 | https://huggingface.co/datasets/biomni/Eval1 | Apache-2.0 |
| CRAG (KG) | https://github.com/facebookresearch/CRAG; KG evidence from https://github.com/ysunbp/CacheRAG-code | CC BY-NC 4.0; the evidence bundle's repository states no license |
| IndustryOR | https://github.com/junbolian/ReLoop (`data/IndustryOR_fixedV2.jsonl`); https://huggingface.co/datasets/CardinalOperations/IndustryOR | CC BY-NC 4.0 (dataset card); ReLoop's copy under the ReLoop license |
| ChemBench | https://huggingface.co/datasets/jablonkagroup/ChemBench | MIT |
| MultiHiertt | https://huggingface.co/datasets/yilunzhao/MultiHiertt | MIT |
| SciTab | https://github.com/XinyuanLu00/SciTab | MIT |
| MatSciBench | https://huggingface.co/datasets/JunkaiZ/MatSciBench | none stated |
| FinanceMath | https://github.com/yale-nlp/FinanceMath | dataset card: MIT; GitHub: none stated |
| GISA | https://huggingface.co/datasets/RUC-NLPIR/GISA | Apache-2.0 |
| OOLONG | https://huggingface.co/datasets/oolongbench/oolong-synth | MIT |
| InsightBench | https://github.com/ServiceNow/insight-bench; mirror https://huggingface.co/datasets/ServiceNow/insight_bench | MIT (GitHub); CC BY 4.0 (Hugging Face) |
| BRIGHT | https://huggingface.co/datasets/xlangai/BRIGHT | CC BY 4.0; the documents come from third-party sites with their own terms |
| MedAgentsBench | https://github.com/gersteinlab/MedicalAgentsBench | MIT for the collection; the source question sets keep their own terms |
| EarthBench | https://github.com/opendatalab/Earth-Agent; images from https://huggingface.co/datasets/Sssunset/Earth-Bench | MIT (GitHub); Apache-2.0 (Hugging Face) |

The benchmark monitor's data (`monitor/data/`) records reported scores, method names and short
quotations from the papers and leaderboards it cites; each record names its source.

## 6. Referenced but not redistributed

- **Agents whose patch files are not included.** The upstream projects state no license, so the
  patch files (which reproduce upstream lines) are not part of this repository; each recipe's
  `NOTES.md` describes every change, and `python -m compare sota setup` asks for the files to be
  placed in `patches/`:
  ASTRA (https://github.com/zjukg/ASTRA, `sota_agents/astra/`),
  CRIT (https://github.com/mtoles/MortarBench, `sota_agents/crit/`),
  CacheRAG (https://github.com/ysunbp/CacheRAG-code, `sota_agents/cacherag/`),
  GSEM (https://github.com/unname797/gsem, `sota_agents/gsem/`).
  EnSI-RAG (https://github.com/RamonMeng/EnSI-RAG, `sota_agents/ensi_rag/`) has no patches; its
  run configuration is written at run time from upstream's own example configuration. The
  scripts in these recipe folders are our own; `sota_agents/crit/score.py` and
  `sota_agents/crit/check_document.py` re-implement, for the released data format, the account and
  transaction traversal and the row selection of MortarBench's `eval.py`.
- **Scorer files not included.** CRAG's `local_evaluation.py` and `prompts/templates.py` (CC BY-NC
  4.0), MatSciBench's `evaluation/` scorer modules, MortarBench's `eval.py` scoring blocks,
  FinanceMath's `utils/evaluation_utils.py` and the Chinese judge prompt of ASTRA's `evaluate.py`
  (no license stated) are not part of this repository; the README of `benchmarks/crag/`,
  `benchmarks/matscibench/`, `benchmarks/mortarbench/`, `benchmarks/financemath/` and
  `benchmarks/sstqa_zh/` says where each file comes from. `benchmarks/crag/evaluator.py` restates
  the truthfulness formula of `local_evaluation.py` and quotes two lines of CacheRAG's scorer in a
  comment; `benchmarks/mortarbench/dataset_adapter.py` quotes two lines of MortarBench's `eval.py`
  in a comment and reproduces its document labels.
- **Datasets**: all of them (section 5).
- **Proprietary tools and packages.** Claude Code (section 4). `sota_agents/reloop/requirements.lock`
  lists `gurobipy`, the Gurobi solver, which is proprietary; its pip package includes a
  size-limited license that suffices for IndustryOR. Several `requirements.lock` files list NVIDIA
  CUDA runtime packages (`nvidia-*`), distributed by NVIDIA under its own license. The package lists
  name these packages; they are installed from their publishers and not included here.
- **Container images.** Dockerfiles and scripts name base images (for example `python:3.12-slim`,
  images pinned by digest, and the sandbox image `ghcr.io/agent-infra/sandbox`); they are pulled at
  build time under their own terms.
- **Online services.** Some agents call search and page-reading services (Tavily, Serper, Jina) with
  the user's own keys; no code of these services is included.
