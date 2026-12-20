# explain: reading the traces

Scores say which agent does better on a benchmark. This folder holds what the paper uses to say why: the codebook
and the instructions for annotating the agents' traces, and the code that turns the labels into the paper's
numbers and figures (the paired trace analysis of the method section, the two results sections on the strengths
of purpose-built agents and of coding agents, and the appendix sections on win reasons and failure patterns).

The commands below run on label tables of your own, in the format described in this file.

## The procedure

**Inputs.** The comparison gives, for every instance of a benchmark, the score of the coding agent (Codex) and of the
purpose-built agent under the same scorer, and one trace per agent: Codex's session log, and the purpose-built
agent's records of its stages. A trace records every model call, tool call and output of the run.

**What is labelled.** Three kinds of task, on the same instance sets as the results table:

1. every *failure* of either agent (a failing agent-instance pair) gets the earliest cause without which the
   instance would have been answered correctly: one of eleven patterns in five groups, or one of two codes that are
   set aside because the failure is the benchmark's or the deployment's;
2. every instance that *only the purpose-built agent* solves gets the main reason for the win;
3. every instance that *only Codex* solves gets the main reason for the win.

For each requirement of an instance, such as a table cell the answer depends on or a condition it must satisfy, the
annotator checks whether the agent saw it, used it and carried it into the submitted answer.

**Who annotates.** LLM agents serve as annotators: Claude Code on Claude Opus 5.5, each reading the trace files of
its tasks under the written codebook, with no network and no model call of its own for answering the question. A
human confirms every label.

**The codebook.** `codebook.md` defines what counts as a failure, the thirteen failure codes, the order in which
they are decided, the boundary rules and the record an annotator writes. `win_reasons.md` gives the reason codes for
one-sided wins and the rules by which they are assigned and derived.

**Independent labels and adjudication.** Labels are checked in one of two ways. Either a second annotator labels a
stratified sample of the failures blind and a third annotator adjudicates the disagreements from the traces, with
every disputable-gold label checked against the benchmark's own materials; or two annotators label every task
independently (`briefs/rater.md`) and a third adjudicates every disagreement (`briefs/adjudicator.md`). Agreement
before adjudication is reported as Cohen's kappa.

**Aggregation.** `aggregate.py` reads the final label tables and computes the shares of each agent's own failures by
pattern and group, pooled over the benchmarks and per benchmark, with 95% intervals from resampling benchmarks; the
failure rates per 100 paired instances; and the counts and shares of the win reasons. `figures.py` draws the failure
map (Figure 4) and the appendix heat map from the same tables.

## Contents

| Path | What it is |
|---|---|
| `codebook.md` | the failure codebook, with the mapping from codes to the paper's names and groups |
| `win_reasons.md` | the reason codes for one-sided wins and their rules |
| `briefs/rater.md`, `briefs/adjudicator.md` | the instructions given to the two raters and to the adjudicator |
| `aggregate.py` | command: label tables -> statistics and the paper's numbers |
| `figures.py` | command: label tables -> the two failure figures |
| `aggregation/common.py` | failure and win definitions, benchmark order of the resampling, table loaders |
| `aggregation/failure_patterns.py` | pattern and group shares, differences, shared failures, rates |
| `aggregation/wins_purpose_built.py` | reasons of the purpose-built agents' wins, capability table |
| `aggregation/wins_codex.py` | reasons of Codex's wins, pipeline-loss share |
| `aggregation/rounding.py` | the whole-percent rounding of the failure map |
| `plots/` | the two figure scripts and their style |

The modules under `aggregation/` and `plots/` are the code that produced the paper's numbers and figures; they read
the label tables from the folder given with `--labels`.

This folder holds no program that launches annotators. To label new runs, give each annotator the codebook, the
brief and one packet per task (the fields a packet needs are listed in `briefs/rater.md`), and write the final codes
into the four tables below.

## The label tables

Four CSV files in one folder. They carry codes and flags only: no rationale, no answer, no reference answer, no
evidence text and no trace. `benchmark` is the folder name of the benchmark under `benchmarks/`, and `instance` is the
instance id of the results table (`results/README.md`). The aggregation covers the 20 benchmarks of the paper, in the
groups and the resampling order of `aggregation/common.py` (`GROUPS`, `ROW_ORDER_R2`); rows of other benchmarks are
not read.

The row order of the three label tables is part of the data: the confidence intervals resample benchmarks in a fixed
order, and for the two win tables that order is the order in which benchmarks first appear in the file.

**`failure_labels.csv`**: one row per failing agent-instance pair. The codes are defined in `codebook.md`.

| Column | Values |
|---|---|
| `benchmark`, `instance` | the instance |
| `agent` | `codex` or `purpose_built`: the agent that fails |
| `primary` | the failure code: the earliest cause without which the instance would have been answered correctly |
| `secondary` | a second code that also fits, or empty |
| `secondary_kind` | `independent` (the secondary would have caused the failure on its own), `co_cause` (only together with the primary), or empty |
| `group` | the paper's group of the primary code: `Retrieval failure`, `Processing loss`, `Reasoning error`, `Early termination`, `Format error`; or `Set aside: disputable gold or scorer`, `Set aside: deployment` for the two codes that are not the agent's own failures |
| `disputable_kind` | for `GOLD_ISSUE` only: the kind of evidence (`gold_drift`, `gold_needs_outside_info`, `question_ambiguous`, `ranking_gold_unattainable`, `rubric_misapplied`, `scorer_surface`, `gold_source_contradiction`, `gold_scope_mismatch`) |
| `source_contradicts_key` | for `GOLD_ISSUE` only: 1 when the label rests on the instance's own source contradicting its key. The sensitivity analysis counts these labels as the agent's own reasoning errors |

An agent's own failures are the rows whose `primary` is neither `GOLD_ISSUE` nor `INFRA`.

**`purpose_built_only_wins.csv`**: one row per instance that only the purpose-built agent solves. The codes and
rules are in `win_reasons.md`, section 2.

| Column | Values |
|---|---|
| `benchmark`, `instance` | the instance |
| `reason` | the category the paper counts: `data`, `tool`, `explicit_step`, `same_information`, `format_or_scoring`, `disputable_reference`, `empty_answer`, `deployment` |
| `code` | the code the annotators assigned: `R-DATA`, `R-TOOL`, `W-STEP`, `V-READ`, `I-ARTIFACT`, `G-GOLD` |
| `regrouped_to_explicit_step` | 1 for a win with the code `I-ARTIFACT` that is counted as an explicit step (`win_reasons.md`, section 2.4) |
| `rdkit` | 1 when the label names the RDKit toolkit as the resource (used by the rule that splits resources into data and tool) |
| `codex_attempted_step` | explicit-step wins only: 1 when Codex's trace shows the same step, 0 when it does not |
| `label_basis` | `two_annotators`, `direct_read` or `earlier_annotations` (`win_reasons.md`, section 4) |

**`codex_only_wins.csv`**: one row per instance that only Codex solves. The codes and rules are in `win_reasons.md`,
section 3.

| Column | Values |
|---|---|
| `benchmark`, `instance` | the instance |
| `reason` | the category the paper counts: `lost_between_stages`, `candidate_dropped`, `unsubmitted_branch`, `step_limit_or_tool_error`, `answer_format_or_setup`, `codex_access_or_computation`, `same_information`, `disputable_reference` |
| `code` | `P-STAGE-LOSS`, `P-DROP`, `P-BRANCH`, `P-BUDGET/TOOL`, `P-INFRA/DELIVERY`, `C-ANY`, `V-READ`, `G-GOLD` |
| `code_detail` | the code before two merges and one split: `C-COMPUTE`, `C-ACCESS`, `C-WHOLE-INPUT` (all `C-ANY` in `code`) and `P-DROPPED-CANDIDATE` (`P-DROP` or `P-BRANCH` in `code`) |
| `code_strict` | the code under the strictest labelling rule, which counts unsubmitted branches and low-confidence losses between stages as `V-READ` |
| `codex_used` | what Codex used on the instance: `compute`, `whole_input`, `code_retrieval`, `data_access`, `web`, `web+code`, `none`, `unknown` |
| `label_basis` | `two_annotators`, `direct_read` or `earlier_annotations` |

The purpose-built agent lost the answer inside its own pipeline on the rows whose `code` is `P-STAGE-LOSS`, `P-DROP`,
`P-BRANCH` or `P-BUDGET/TOOL`.

**`instances.csv`**: one row per paired instance. It gives the aggregation its denominators.

| Column | Values |
|---|---|
| `benchmark`, `instance` | the instance |
| `codex_fails`, `purpose_built_fails` | 1 when the agent fails the instance: score 0 on a benchmark scored right or wrong; CRAG truthfulness below 1; score below 0.5 on BRIGHT, OOLONG, GISA and InsightBench (`aggregation/common.py`, `fails()`) |
| `win` | `codex_only`, `purpose_built_only`, `both_right`, `both_wrong` on a benchmark scored right or wrong; `codex_only`, `purpose_built_only` or `tie` on CRAG, BRIGHT, OOLONG, GISA and InsightBench, where a win is a score higher by more than 1e-9 (`win()`) |

Every failing pair of `instances.csv` has exactly one row in `failure_labels.csv`, and the two win tables hold exactly
the instances whose `win` is `purpose_built_only` or `codex_only`.

## Commands

Both commands read the four tables from `--labels` (default `results/labels`); `explain.figures` also reads the
statistics that `explain.aggregate` writes. Neither reads a trace.

    # statistics and the paper's numbers; standard library only, about three minutes
    python -m explain.aggregate --labels <label folder> --out work/explain/stats

    # Figure 4 and the appendix heat map; needs NumPy and Matplotlib, and the statistics written by the command above
    python -m explain.figures --labels <label folder> --stats work/explain/stats --out work/explain/figures

Without `--out` and `--stats`, the outputs go under `$COMPARE_WORK/explain/` (see `compare/paths.py`).

`aggregate.py` writes one JSON file per statistic, `failure_map.csv` (the per-benchmark failure map with the
figure's rounding) and `paper_numbers.json`, the numbers the paper prints from the labels. The capability table of
the purpose-built agents' wins (`CAP` in `aggregation/wins_purpose_built.py`) names the explicit steps of the
paper's agents per benchmark and checks that it covers every data, tool and explicit-step win exactly once; labels
with another explicit step need an entry there. The count of explicit-step wins for which Codex had the data and
tools subtracts the read-and-rerank wins on which the purpose-built agent's retrieval scope beat Codex's, a
reading of the paper's labels; on other labels that count is left empty.

The intervals are Monte Carlo percentile intervals with fixed seeds (B = 20,000 resamples of benchmarks), so a rerun
on the same tables gives the same numbers. The statistics files keep every share and interval unrounded (key
`unrounded`); the paper rounds half-up from those values, not from the one-decimal values printed beside them.
