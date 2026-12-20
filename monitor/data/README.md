# Audit records: snapshot 2026-11-25

This folder is the data behind the monitor page (`monitor/web/`): for each benchmark, the scores
that papers report on it, the evidence each score was checked against, and the verdicts of the
audit. `monitor/web/build.py` turns the folder into one self-contained HTML page.

| Path | What it is |
|---|---|
| `benchmarks/*.json` | One file per benchmark: 557 files, 14,510 result rows. |
| `comments.json`, `stars.json`, `candidates.json` | Not part of the snapshot. The server creates the comment and star stores when a page is served, and `.gitignore` keeps all three out of the repository, because they hold what the readers of a deployment typed or picked and the names they gave. `candidates.json` is a shortlist built from a deployment's stars and comments (`monitor/audit/candidate_set.py` builds it, `monitor/web/tools/import_payload.py --candidates` puts it here); without it the page's *Candidate set* tab says that the shortlist has not been built. |

## How the records were produced, and how far to trust them

The records are the output of an automated pipeline (`monitor/audit/`). Language models extracted
the scores from the papers and checked each one against the paper's own text; AI agents carried
out the second, closer audits that 27 benchmarks received. Three kinds of content result:

- **Verbatim third-party text.** Quotes, table cells and captions from papers, entries of public
  leaderboards, and sentences from the README files of public repositories. They are kept as they
  were read, including LaTeX markup and the non-English comments some LaTeX sources contain. Fields:
  `rows[].ev[].quote`, `sq`, `bq`, `fsq`, `cpq`, `cell`, `pa.quotes[].quote`, `code_quote`,
  the `*_quote` fields and `score_settings[].quote` and `benchmark_binding_evidence[].quote` of
  `strong.mini_said`, `metric_defs.*.quote`, `boards[].e`.
- **Labels computed by the pipeline.** Row status, method type, repository verdict, tier, counts.
- **Notes written by AI readers.** Free-text reasons and summaries, some in the first person
  ("I read ...", "I confirmed ..."). They are **unreviewed model output**, published as written so
  that every label can be traced to its stated reason. They are not statements by the authors of
  the paper, and a note can be wrong. Fields: `tier_reason`, `run_value.reason`,
  `run_value.sota_holder.why` and `frame_note`, `audit.summary`, `rows[].why`, `anote`, `rwhy`,
  `code_note`, `indep_why`, `sub_why`, `cmp_why`, `align_why`, `review.why`, `reviewed.why`,
  `pa.summary`, `pa.holds`, `pa.notes`, `pa.prior`, `audit.prior`, `caveats[].why`,
  `mnote.why`, `review.problem`, `run_value.sota_holder.correction`, `comparable_note`,
  `eval_set`, `boards[].note`, `tab_notes`, the other fields of `strong.mini_said` (for example
  `method_type_reason`, and `repro_evidence`, which holds either a quote or the reader's summary).

A location such as `arXiv 2004.07347, line 330` or `<name>.txt, line N` in `pa.loc` and
`pa.quotes[].loc` refers to the text of the source as the reader had it; those texts are not part
of the repository. In the same way, some notes name fields or files of the auditors' working
records that this snapshot does not contain (for example `leaderboard_official`, `foreign_rwhy`,
`foreign_rv`, `publication_holds`, `method_decisions`, `PROTOCOL_FINDINGS.md`,
`reproducibility_assessment.json`); the note's own text is all that is released. Notes also use
the readers' working vocabulary: "our comparator" is the row the pipeline had recorded as the
benchmark's purpose-built agent, "the ledger" is the state-of-the-art claim recorded at
collection time (`sota_claim`), and "this project" is the comparison study the audit served.

E-mail addresses were removed from the snapshot. Where one stood, the text reads
`[e-mail address removed]`: one quoted author line in `benchmarks/HybridQA.json`. Nothing else in
the quoted text was changed.

## A benchmark file

The file name is the benchmark's `name` with every run of characters other than ASCII letters and
digits replaced by `_`, cut at 60 characters, plus `.json`. The build refuses a file whose name does
not match the `name` inside it. Comments, stars and a shortlist built from them use the exact
`name`, so renaming a benchmark detaches them.

Top-level fields:

| Field | Meaning |
|---|---|
| `name`, `short` | Full name and the short name shown in the list. |
| `arxiv`, `when`, `year` | arXiv id of the paper that defines the benchmark, and when it first appeared (`when` is year-month; `year` is used when only the year is known). |
| `domain` | Subject area, free text. |
| `citers`, `papers`, `rowcount` | Citations of the defining paper; number of papers with a row here; number of rows. |
| `legitimacy` | `ok` (other groups report on it), `emerging`, or `single_paper_evalset` (only the introducing paper reports on it; the page lists these apart). |
| `independent_adopters` | Number of independent groups recorded as reporting on it. |
| `primary_metric`, `primary_metric_group`, `primary_metric_source` | The measure the benchmark is officially read on, the key of the tab that holds it, and where that choice comes from. |
| `own_metric_mix` | Measures used by the defining paper with their row counts, when it uses more than one. |
| `metric_defs` | Per measure key: the names papers use for it, the defining paper's sentence about it (`quote`), whether higher is better (`hib`). |
| `rows` | One entry per reported result (next table). |
| `boards` | Leaderboards found for the benchmark: `url`, `kind` (`official` or `third_party_aggregator`), `by`, `at` (date read), `n` entries, `col` and `col_metric` (the column ranked on), `e` (entries: `s` score, `sys` system, `rank`, and `match`, `agrees`, `pscore` for the row of this file it corresponds to), `only` (entries without a paper in this file). |
| `official` | True when a leaderboard was found (59 benchmarks). |
| `board_failed` | Leaderboard pages that could not be read, with the error; null in this snapshot. |
| `sota_claim`, `openness` | The published state-of-the-art claim as recorded at collection time, and whether its holder is open (`open-source`, `open-weights`, `closed-API`, ...). |
| `n_comparators`, `n_sas` | Number of rows admitted as usable multi-agent and single-agent comparators: verified evidence, and a repository that was probed and found to implement the method. |
| `tier`, `tier_reason` | The pipeline's automatic judgement of what running a general-purpose agent on this benchmark would show. `A1`-`A3`: a general-purpose agent has a real chance against the best agent. `B1`, `B2`: the scaffold clearly carries the result (`B2`: an environment has to be built first). `C`: an opponent exists, value undecidable. `M`: a plain model holds the top. `D1`-`D3`: no usable opponent. `X`: out of scope. Computed by rule from the rows; the reason text is unreviewed output. |
| `run_value` | The numbers behind the tier: `opponent`, `runnable_opponent`, `model_baseline`, `scaffold_gain`, `eval_n`, `needs_env`, `saturated`, `sota_holder` (who holds the top of the benchmark, with the reader's reason), `codex_covered` (rows whose method is a coding-agent product such as Claude Code or OpenHands, as published by others) and `codex_covered_clean` (whether one of them is a clean row). |
| `audit` | Present on the 27 benchmarks that had a second audit: `status`, `summary`, `reviewed` of `total` rows. With `kind: "row_check"` (6 benchmarks: BRIGHT, FEVEROUS, HybridQA, IndustryOR, MedXpertQA, MultiHiertt) every row was re-read against its paper and filed by frame (split, subset, setting); `added` counts rows the check added. The other 21 come from an audit that re-read the papers and their code. |
| `tab_order`, `tab_labels`, `tab_notes` | Order, labels and notes of the tabs on the six row-checked benchmarks. Elsewhere the page makes one tab per measure key. |
| `ver` | Version stamp of the extraction that produced the rows. |
| `traces` | Reserved for a summary of a deployment's own runs on the benchmark; null in every file of this snapshot. |

The fields used most in a row:

| Field | Meaning |
|---|---|
| `m`, `sysk` | Method name as the paper prints it, and the key that groups rows of one system. `rkm` is the name before an audit renamed it. |
| `s`, `sd`, `n`, `conv` | Score as printed; score as shown; score as a number on the page's scale (a printed 0.533 can be 53.3), which rows are ranked on; whether it was rescaled. |
| `metric`, `mk`, `mkname`, `hib` | The measure as the paper names it, the key of the tab the row is filed under, the tab's name, whether higher is better. |
| `st`, `why` | `clean` (a verified quote, a binding to this benchmark and a passed attribution check), `unverified` (something could not be established) or `refuted` (a check found it wrong), and the reason. Counts in this snapshot: 8,035 / 3,724 / 2,751. |
| `attr`, `anote` | Attribution verdict (`ok`, `wrong_benchmark`, `wrong_method`, `not_a_score`, ...) and the reader's note. |
| `sq`, `bq`, `ev` | Quote holding the score, quote binding the row to the benchmark, and the chain of verified spans (`quote`, `roles`, `in_source`, `names_benchmark`). |
| `cell` | The table row the score was read from: caption, row label, columns with headers and values. |
| `t`, `ag`, `sub` | Method type (`model`, `single_agent`, `multi_agent`, `human`, `unknown`), number of agents, and for a model its kind (`frontier`, `fine_tuned`, ...). |
| `band`, `role`, `indep`, `reported_by` | Who reported the number: `other` papers, the `defining` paper (`role`: `own` system or a baseline it `ran`), or a human `ceiling`; and whether the reporter is independent of the benchmark's authors. |
| `cmp`, `cmp_ok`, `caveats` | `mas` or `sas` when the row is an admitted comparator; whether the number can be read beside the others; caveats with their reasons (`subset`, `protocol changed`, ...). |
| `url`, `rv`, `rwhy`, `cov`, `pushed`, `stars`, `archived`, `code_note`, `code_quote` | The repository found for the method and what a probe of it found: `R2` implements the method and can plausibly be run, `R1` implements it but ships nothing to run it or covers part of it, `R0` the paper's own link is dead or is not the method. |
| `paper`, `arxiv`, `pk`, `when` | Title, arXiv id and key of the source paper (the arXiv id, or a slug of the title), and its date. |
| `backbone`, `variant`, `release`, `maker` | The model the system ran on, whether the row is a backbone variant of another row, and the model's release date and maker. |
| `pa`, `ast` | On audited benchmarks, the audit's verdict on the row: `status`, `summary`, `fixes` (field, old value, new value), `holds`, `notes`, and on row-checked benchmarks `quotes` with their locations. `ast` is the audit's own status word. |
| `added` | On row-checked benchmarks, why the check added the row: `missing_paper`, `better_configuration` or `baseline_in_other_paper`. |
| `review`, `reviewed`, `strong`, `claim`, `disagree` | Records of second readings: a row withdrawn after being read against the paper, a number read off the paper by a reader, the stronger model's reading, the paper's own claim of superiority, and a disagreement between the extractor and the column aligner. |
| `board` | The leaderboard entry that corresponds to the row, when there is one. |

The renderer `monitor/web/shell.html` is the reference for every other field.

## Counts of this snapshot and counts in the paper

The paper's corpus counts describe the audit as it stood when the benchmarks were selected. This
snapshot is later: it also holds one benchmark and the row checks that were added afterwards.
At selection time the audit held 556 benchmarks with 14,208 rows; the paper's corpus also counts
six benchmarks with 7 rows that the reviewers added and that have no benchmark file.

| Quantity | Paper | This snapshot | Why they differ |
|---|---|---|---|
| Benchmarks from the automated collection | 556 | 557 files | HybridQA was added later (53 rows). |
| Corpus including reviewer-added benchmarks | 562 | 557 | The six reviewer-added benchmarks have no benchmark file and are not part of the snapshot. |
| Result records | 14,215 | 14,510 rows in benchmark files | 14,208 in benchmark files at selection time, plus the 7 rows of the six reviewer-added benchmarks. Later row checks added 249 rows on BRIGHT, FEVEROUS, IndustryOR, MedXpertQA and MultiHiertt (each marked `added`), and HybridQA brought 53. The other 551 benchmarks have the same number of rows as at selection time; on the 21 benchmarks of the second audit the rows carry that audit's verdicts. |
| Papers | 7,944 | 8,036 distinct paper keys (`pk`) | Papers of the added rows. The page header shows 9,910, the sum of the per-benchmark paper counts, in which a paper counts once for each benchmark it reports on. |
| Benchmarks with an official leaderboard | 57 of 556 | 59 of 557 | HybridQA, and a leaderboard recorded for BRIGHT by its row check. |
| Benchmarks with candidate agents | 187 of 556 | 186 of 557 | The row check of BRIGHT withdrew the admission of its five single-agent rows; HybridQA has none. |
| Row status (clean / unverified / refuted) | not stated | 8,035 / 3,724 / 2,751 | 7,606 / 3,817 / 2,785 at selection time. |

The reviewers' shortlist (87 benchmarks, 115 pairs of a benchmark and a purpose-built agent) is not
part of the snapshot. Of the paper's 20 benchmarks, 15 have a file here (Test of Time, STaRK,
ELAIPBench, CRAG, IndustryOR, ChemBench, MultiHiertt, SciTab, MatSciBench, FinanceMath, GISA,
OOLONG, BRIGHT, MedAgentsBench, Earth-Bench-Lite), FrontierScience-Research is one of the six
reviewer-added benchmarks, and SSTQA, MortarBench, Biomni-Eval1 and InsightBench entered the study
outside the shortlist and are not in this folder.

## License

The files of this folder are released under CC BY 4.0 (see `DATA_LICENSE` at the top of the
repository). Quotations from papers and other reproduced material remain under the terms of
their sources.
