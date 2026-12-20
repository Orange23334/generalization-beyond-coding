# Results

This folder holds the paper's results table and the settings needed to compute such a table from runs of
your own.

| File | Content |
|---|---|
| `benchmarks.csv` | one row per benchmark of the paper: names, information group, metric, statistical method, cost rule |
| `rows.csv` | the paper's results table, one row per benchmark, with the unrounded values and the cells as printed |

The statistics are in `compare/stats/` (`paired.py`, `cost.py`, `cli.py`).

## The paper's table

`rows.csv` is the results table of the paper (20 benchmarks; Codex significantly better on 5, no significant
difference on 12, the purpose-built agent significantly better on 3). Its columns: `benchmark`, `name`,
`group`, `agent_a`, `agent_b` (the two values of the `agent` column that were compared), `name_a`, `name_b`,
`n`, `n_clusters`, `mean_a`, `mean_b`, `delta`, `ci_lo`, `ci_hi`, `p` (unrounded), `wins_a`, `wins_b`,
`verdict` (`codex`, `purpose_built` or `none`), `method`, and `print_a`, `print_b`, `print_delta`,
`print_ci_lo`, `print_ci_hi`, `print_p`: the cells as the paper prints them. It has the format that the
`stats` command below writes, and the `report` command prints it as the paper's table:

```
python -m compare.stats.cli report --rows results/rows.csv --format md       # or --format tex
```

`tests/stats/test_rows_file.py` checks that every printed cell of `rows.csv` is the rounding of its unrounded
value and equals the paper's table.

## A records file for your own runs

The statistics read one CSV file with one row per benchmark, agent and instance. A row of the coding agent
and a row of the purpose-built agent on the same instance make a pair.

| Column | Meaning | Read by the statistics |
|---|---|---|
| `benchmark` | the benchmark's slug, the folder name under `benchmarks/` | yes |
| `agent` | which agent the row belongs to; the statistics compare `codex` with `purpose_built` unless `--a` and `--b` name other values (for example `--a claude_code`) | yes |
| `agent_name` | the printed name of the agent (`Codex`, `ASTRA`, ...); the `agent` value when empty | yes |
| `instance` | the instance id: the 0-based index of the instance in the benchmark's adapter (`benchmarks/<slug>/dataset_adapter.py`); for GISA the benchmark's own question id. `benchmarks/<slug>/paper_sample.json` lists the ids of the paper's sample and says how it was drawn | yes |
| `seq` | position of the instance in the benchmark's canonical order, from 0. The statistics read the instances in this order, and the bootstrap interval depends on it in the last digit. When the column is empty, the file order is used | yes |
| `cluster` | the resampling cluster: a label shared by the instances that come from the same source (`benchmarks.csv` says what a cluster is for each benchmark); empty where instances are resampled one by one | yes |
| `stratum` | BRIGHT only: the domain of the query, used for the macro mean; empty elsewhere | yes |
| `score` | the instance's score in the benchmark's own metric: 0 or 1 for right-or-wrong metrics; a value in [0, 1] for BRIGHT (nDCG@10), OOLONG (partial credit), GISA (per-format score) and InsightBench (G-Eval); -1, 0 or +1 for CRAG (truthfulness: wrong, missing, right). A row with an empty score is not paired | yes |
| `status` | free text, for example `scored`; an empty or missing answer that was graded is a scored row with the score it received | no |
| `cost_usd` | model cost of the agent's run on this instance in US dollars: every model call, auxiliary calls included. When an agent's cost is metered only per run, the run's total can be divided over its instances; the cost ratio of that row is then an attribution | `cost` only |
| `input_tokens`, `cached_input_tokens`, `output_tokens` | token counts where they are known; `input_tokens` includes the cached ones | no |

Each instance has one record per agent: the agent's one attempt on it (`compare/harness/README.md`, item 15,
gives the rule for trials lost to infrastructure). The coding agent's score of an instance is the reward of
its trial (the task folder `<slug>-<index>` names the instance; `compare/harness/rerun/merge_scores.py` applies
the rule for the trial that counts); the purpose-built agent's score is the `score` of the instance's line in the
`scores.jsonl` that `python -m compare sota score` writes. `docs/reproduce.md` describes the two runs.

## Computing the rows

```
python -m compare.stats.cli stats  --records <records.csv> --out <rows.csv>
python -m compare.stats.cli report --rows <rows.csv> --format md       # or --format tex
python -m compare.stats.cli cost   --records <records.csv> --format md
```

The same three commands are part of the main command line (`python -m compare stats`, `report`, `cost`).
`--records` defaults to `results/records.csv` and `--benchmarks` to `results/benchmarks.csv`. `stats` needs
numpy for three of the methods below (`--unified` needs only the standard library) and prints the verdict
counts. Another pair of agents in the same file is compared with `--a` and `--b`.

## The statistics

For each benchmark the table gives both mean scores on a 0-100 scale, the paired difference (agent A minus
agent B, in points), its 95% interval, a two-sided p-value and the verdict.

- **Interval.** Percentile interval of a paired bootstrap with 20,000 resamples. Whole clusters are drawn
  with replacement; a benchmark without clusters resamples instances.
- **Test.** The exact McNemar test for right-or-wrong scores; a paired sign-flip test for graded scores.
- **Verdict.** An agent is significantly better if `p < .05` and the difference has its sign; otherwise
  there is no significant difference. The interval is not part of the rule.
- **Wins.** Instances on which one agent scores strictly higher than the other (tolerance 1e-9).
- **Rounding.** Once, half up, from the unrounded value.

Each benchmark of the paper has the method that `benchmarks.csv` names in its `method` column. The methods
differ in the random generator that drives the resampling and in whether the test enumerates or samples
sign patterns; the code keeps every seed.

| `method` | Interval | Test | Benchmarks |
|---|---|---|---|
| `bootstrap+mcnemar` | cluster bootstrap, Python generator, seed 20260923 | exact McNemar | 14 benchmarks |
| `bootstrap+signflip_exact` | same | exact sign-flip on the integer differences | CRAG (KG) |
| `bootstrap+signflip_cluster_exact` | same | exact sign-flip over the sums of the eight context windows (2^8 patterns) | OOLONG |
| `numpy_bootstrap+signflip_mc` | instance bootstrap, numpy generator, seed 20260923 | sign-flip over instances, 200,000 sampled patterns, numpy seed 7 | GISA |
| `numpy_cluster_bootstrap+signflip_cluster_mc` | cluster bootstrap, numpy generator, seed 7 | sign-flip over cluster sums, 200,000 sampled patterns, same generator | InsightBench |
| `numpy_cluster_concat_bootstrap+mcnemar` | cluster bootstrap on the concatenated instances, numpy generator, seed 7 | exact McNemar | FrontierScience |
| `stratified_bootstrap+signflip_mc` | macro mean over the four domains; bootstrap within domains, Python generator, seed 1 | sign-flip over queries, 20,000 sampled patterns, seed 7 | BRIGHT |

### One method for every benchmark

`--unified` applies a single method to all benchmarks: the cluster bootstrap with the Python generator
(seed 20260923), the exact McNemar test for 0/1 scores, and otherwise a sign-flip test (over clusters when
the benchmark has them, exact for 20 or fewer clusters or for integer differences, else 20,000 sampled
patterns). A benchmark that is not listed in `benchmarks.csv` is always computed this way, so the command
works on new benchmarks without further settings. Where a benchmark's own method differs, the unified
interval can differ in the last digit, and BRIGHT's scores are then means over queries instead of the macro
mean over domains that the paper prints.

## Cost

`cost` prints, per benchmark, the purpose-built agent's cost divided by Codex's (a ratio of sums) on the
instances named by `cost_rule` in `benchmarks.csv` (`both_right`: both agents right, `both_half`: both scores
at least 0.5, `all_pairs`) and on all paired instances, and the same ratio by outcome: both right, only one
agent right, both wrong; for graded scores, which agent scores higher. These are the cost column of the
paper's long results table and its cost-by-outcome table. The paper's MultiHiertt and FinanceMath rows print
a ratio of whole-run totals instead (marked with a dagger), because MoCA's cost is metered per run.

## What a records file does not cover

The records file gives the results table, its long version in the appendix (scores, differences, intervals,
wins, p-values, cost ratios) and the cost-by-outcome table. Other parts of the paper need further inputs:

| Part of the paper | Needs in addition |
|---|---|
| Score bars comparing Codex with published scores, and the table of published scores | the published score of each purpose-built agent and Codex's score on the split that the publication used |
| Table of samples | the sampling settings per benchmark: `benchmarks/<slug>/paper_sample.json` |
| Figure of differences with cost and time ratios | intervals of the cost ratios and the run time per instance |
| Table of model calls per instance | call counts from traces and usage logs |
| Table of judges | the judge verdicts of the benchmarks scored by a model |
| Ablations (same resources for Codex, step budgets) | records of the ablation runs in the same schema |
| Second configuration (Claude Code on Claude Opus 5.5) | records of those runs in the same schema, compared with `--a claude_code` |
| Failure and win analyses | trace labels (`explain/`), joined on benchmark, agent and instance |
| Benchmark selection, agent selection and configuration tables | the benchmark monitor (`monitor/`) and the agent recipes (`sota_agents/`) |

## License

The files of this folder are released under CC BY 4.0 (see `DATA_LICENSE` at the top of the
repository).
