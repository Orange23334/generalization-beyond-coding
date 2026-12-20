# The benchmark audit

This folder holds the procedure of Section 3.1 and Appendix A of the paper: for each benchmark it
builds a leaderboard of published results in which every score carries the passage it was read
from, and it proposes the comparable state-of-the-art (SOTA) agents. A person then designates the
agent that the comparison system (`compare/`) runs against the coding agent.

The scripts are the ones that produced the audit behind the paper. Their locations, endpoint, model names
and credentials come from `config.py`; prompts, version stamps, cache keys, thresholds and the stage order
are those of the paper's audit.
`PRINCIPLES.md` states the rules the scripts follow and why.

## 1. What the audit produces

All output goes to one data root (`AUDIT_ROOT`, default `./work/audit`).

| Output | File in the data root | Content |
|---|---|---|
| Record | `_v3_audit/<benchmark>.json` | One per benchmark: the defining paper, the official metrics, every extracted result row with its quotations, attribution verdict, method type and repository verdict, and the entries of the official leaderboard where one exists |
| Board as text | (standard output) | `python render_leaderboard.py <name>` (or `--all`): the rows grouped by metric, each marked clean, unverified or refuted with the reason, and the usable comparators |
| Page payload | `audit_data.json` | The rows of every record in the form the monitor page reads (`make_ui_data.py`) |
| Page | `site/index.html` | The static monitor page, built by `monitor/web` from the payload |
| Shortlist | `_candidate_set.json` | The benchmarks and opponent agents that reviewers marked on the page (`candidate_set.py`) |

Caches in the same root: citation lists (`_p2_citers/`), paper full texts (`_p2_fulltext/`), model
answers (`_llm_cache/`), repository probes (`_repo_probe/`), stage logs (`_run_logs/`). The
catalog of benchmarks to audit is `_website_data.json`; a benchmark enters the audit by being
appended to it (section 6).

## 2. The six stages and the human step

The driver `run_audit.py` runs 42 entries in a fixed order. Each entry belongs to one of six
public stages. `python run_audit.py --list` prints the same grouping with every entry's script,
flags and position in the run order.

| Stage | What it decides | Driver entries (position in the run order) | Model calls | Web search | Fetches |
|---|---|---|---|---|---|
| `identity` | Which paper defines the benchmark; its names; whether it is a subset of another benchmark; scope; the three testability blockers; the official metrics and their direction; the size of the task set | resolve (1), variants (2), source_check (3), testability (4), primary_metric (21), set_size (22), identity_web (23), freeze (27) | yes | only identity_web, when the citation graph finds no paper | Semantic Scholar, arXiv |
| `collect` | Which papers cite the defining paper, and which of them name the benchmark outside comments and related work | first half of extract (5); mention_only (16), bindmac (29) | no | no | Semantic Scholar citations; arXiv source and PDF, ar5iv |
| `extract` | Per paper: method, score, metric label, deviations and backbone, each with a quotation; the whole results table of the defining paper; a second read by the strong model; then the mechanical gates on quotation, table cell, column, binding, direction and method name | second half of extract (5); names (8), table_cells (12), column_fix (13), score_cols (14), align (15), bind_table (17), bind_judge (18), baselines (19), dir1 (28), unnameable (30), undefmacro (31), relative (32), regate (33), notsolver (34), unjudged (35) | yes: extract, names, align, bind_judge, baselines. The other entries are code only | no | no (texts come from the cache) |
| `verify` | In a separate pass per row: does the number belong to this method, this benchmark, this metric; the method type with a quotation | attribution (7), method_repro (11), model_dates (24), subtype (36) | yes | no | no |
| `code` | For agent rows: where the repository is and whether its contents implement the method | repro_repo (9), predates (10) | yes | yes (repro_repo) | GitHub |
| `rank` | Which metric labels name an official metric; the official leaderboard, kept apart and linked to the paper rows; the page payload and the page | boards (6), claims (20), boards_fetch (25), link (26), metric_group (37), sotaholder (38, off), ui_pre (39), run_value (40), ui (41), page (42) | yes: boards, claims, boards_fetch, link, metric_group | yes (boards) | leaderboard pages, repository READMEs |
| human selection | Which benchmarks are worth a run, which agent is the comparable SOTA agent | none: `monitor/web/serve.py` (page with stars and comments), `candidate_set.py`, `candidate_domains.py`, then people | one optional call (`candidate_domains.py`) | no | no |

`--stage identity,collect` selects the entries of those stages and keeps the original order. It is
another way to write `--only` and does not reorder anything, so a run by stage is correct only if
the earlier entries of the full sequence have already run. The default run is the full sequence
except the one entry flagged `off` (section 3).

The human step: reviewers read the boards on the page and mark benchmarks and methods;
`candidate_set.py` turns the marks and comments into a shortlist; every marked pair is read back
against the paper that prints its score; an author designates the comparable SOTA agent under the
criteria of the paper (public code, replaceable backbone model, documented evaluation set) and
lists the higher published results that were not used. The designation is recorded per benchmark
in `benchmarks/<slug>/run_policy.json` of this repository (`sota_system`, `comparator_repo`).

## 3. Why there are 42 entries

The paper describes the procedure in 13 steps. The driver has 42 entries that start 40 scripts,
because each check is a separately cached and version-stamped program:

- **18 entries carry the procedure of the paper**: resolve, variants, source_check, testability,
  extract, boards, attribution, names, repro_repo, method_repro, primary_metric, identity_web,
  boards_fetch, link, freeze, metric_group, ui, page.
- **16 entries are validators** (flag `validator`): predates, table_cells, column_fix, score_cols,
  align, mention_only, bind_table, bind_judge, dir1, bindmac, unnameable, undefmacro, relative,
  regate, notsolver, unjudged. Each addresses one class of wrong rows that extraction can store,
  and each reads rows that extraction already stored and corrects or refutes them.
- **7 entries only add a column to the review page** (flag `decoration`): baselines, claims,
  set_size, model_dates, subtype, sotaholder, run_value. None of them decides whether a row is
  verified or a candidate.
- **1 entry is a duplicate build** (flag `duplicate`): ui_pre builds the page payload a first time
  because run_value reads that derived file.
- **1 entry is off by default** (flag `off`): sotaholder (one of the seven above) records for each
  benchmark whether its top published result is held by an agent or by a plain model; run_value
  reads that field. Its two input files, `_not_sota_checked.json` and `_sota_verdicts.json` in the
  data root, come from a separate per-benchmark review step for which this release has no script
  (the header of `mark_sota_holder.py` lists their fields). The driver therefore leaves the entry
  out of a run unless it is named in `--only`; named without the two files, it stops with an
  error.

Two more entries depend on inputs that no script of this release produces, and they do nothing
without them. set_size only considers benchmarks that already have runs of the coding agent in
`compare_results/<benchmark>/inst_0000.json` under the data root and no
`t1_specs/<benchmark>/run_policy.json`, so in a fresh data root it finds no benchmark;
`confirm_identity_by_web.py --traces-first` (not used by the driver) selects records by the same
folder. regate re-gates rows that carry a `score_reviewed` field, and attribution and the page
also read a `comparator_review` field; both fields are written by a per-row read-back of the
paper outside the driver, for which this release has no script.

One by-hand script belongs to the procedure and is not a driver entry: `verify_method_type.py`
(the method type judged per row; `--estimate`, then `--apply`). Later entries read its labels.

A single-pass implementation would fold this into the six stages:

- `identity` would ask all its questions about the defining paper in one read (names, parent
  benchmark, scope, blockers, metrics, task count) and not in six separate calls;
- the sixteen validators would run inside extraction, before a row is stored, as one pass that
  locates the score in its table, binds it to the benchmark, fixes its direction and checks the
  method name. Most of the order constraints of section 4 would disappear, because later entries
  would no longer rewrite rows;
- `verify` would return attribution, method type and model subtype from one call per row;
- the payload would be built once, and the tier and the page-only columns would be optional.

This release does not do that, for one reason. Model answers are cached by stage, stage version,
model and inputs. Every merged call has a new key, so nothing in the cache would be reused, every
judgment would be drawn again, and the new judgments would have to be validated against the
corpus before they could stand in for the records behind the paper. The released code is the code
that produced those records. The public stage tags are the bridge: they show where each entry
would go.

## 4. Gates that stay separate

These must not be merged or removed in any restructuring.

1. **The quotation gate is code.** A score is kept only if its quotation occurs in the paper and
   contains the number; a label that could exclude something is `unknown` without a checked
   quotation, and `unknown` cannot exclude. If the model that extracted a number also certified
   its quotation, the gate would check nothing.
2. **Attribution is a second pass.** Rows that pass the quotation gate still belong to another
   method, benchmark or metric in a substantial share of cases (16% in the paper's corpus). The
   extractor cannot be its own checker.
3. **The repository is judged from its contents.** Matching a repository to a method by name
   collides with unrelated projects of the same name. The judgment needs the README, the file
   list and the date check.
4. **Order constraints.** Breaking them destroys data without an error: variant detection before
   extraction; links from board entries to rows after everything that rebuilds rows; naming after
   attribution and before the repository stage; metric mapping after every stage that can change
   a metric string; identity resolved once and then frozen.
5. **Official leaderboards stay apart from paper rows.** A board entry has no passage against
   which its number can be checked. It is a reference for the author, not a candidate.
6. **The human rulings.** Which benchmarks are worth running, the read-back of every marked pair
   against its paper, the designation under the comparability criteria, the list of stronger
   results that were not used, and the replacement of an agent when a newer one appears. The paper
   says that the procedure proposes and an author selects; automating this step would change the
   method.

## 5. What a run needs

**Variables** (all read in `config.py`; nothing has a host-specific default):

| Variable | Meaning |
|---|---|
| `AUDIT_ROOT` | the data root; default `$COMPARE_WORK/audit`, that is `./work/audit` |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | an OpenAI-compatible endpoint and its key; several keys separated by commas are used in rotation |
| `AUDIT_MODEL_SMALL` | the model of the per-paper extraction and of most judgments; default `openai/gpt-5.4-mini` |
| `AUDIT_MODEL` | the model of the second read and of the harder judgments; default `openai/gpt-5.4` |
| `SEMANTIC_SCHOLAR_API_KEY` | optional; without it the public rate limit applies |
| `GITHUB_TOKEN` | optional; raises the rate limit of repository lookups |
| `PAPERCLIP_BIN` | optional path of a full-text search command, used as one fallback when a defining paper is resolved; when it is empty that fallback is skipped and the script says so |

The driver sets `AUDIT_ONLY` and `AUDIT_RECOVERY` for the entries it starts (section 6); they are
not meant to be set by hand.

**A wrong endpoint or key.** An entry that is about to call a model stops at once when
`OPENAI_BASE_URL` or `OPENAI_API_KEY` is not set. It cannot tell a wrong value from a right one.
Several entries catch a failing model call and store the outcome as the verdict of that row or
benchmark: extract caches an empty answer to the testability question, align records that the
row's table has no column on the benchmark's metric, and `verify_method_type.py` records that the
paper never names the method. In the records and in the cache these outcomes look like judgments,
and a later run can reuse them without asking again. A run made with a wrong endpoint, an invalid
key or a model name that the endpoint does not serve must therefore be discarded, not resumed:
delete its data root, or put back a copy made before the run, and start again. Trying a new
endpoint on one benchmark in a separate data root first costs little.

**Services.** Model calls go through the `litellm` package to the endpoint above. Three entries
(boards, repro_repo, identity_web) use hosted web search, which is the `web_search` tool of the
Responses interface on the same endpoint; they need an endpoint that offers it. Citation lists
come from the Semantic Scholar Graph API. Full texts come from arXiv (LaTeX source first, then
the PDF, then the ar5iv HTML rendering). Repository contents come from the GitHub API. Python
packages: `litellm` and `pypdf`; `openpyxl` is optional and is needed only for leaderboards
published as `.xlsx` files.

**Models.** The corpus behind the paper was built with GPT-5.4-mini (extraction and most
judgments) and GPT-5.4 (second read, official metrics, source check, metric mapping, reading of
boards). The defaults of `config.py` are these two names as the scripts wrote them, because the
model name is part of every cache key and of every record's provenance. Another model works, but
it draws other judgments: under another small model the same extraction prompt can leave far more
of a benchmark's evaluating papers without a headline number.

**Caches.** A full run over a corpus of about 700 benchmark records (the page and the snapshot in
`monitor/data` show the in-scope records among them) built: about 40,000 full
texts (3.9 GB), 685 citation lists (0.2 GB), about 300,000 cached model answers (1.2 GB), records
of 0.14 GB and repository probes of 0.1 GB. A second run over the same root is mostly cache hits.
The caches are not part of this repository: the full texts are third-party papers.

**Cost.** `python run_audit.py --tier T1 --estimate` prices a run before anything is spent, from
the citing-paper and row counts the records hold and from the price constants at the top of
`run_audit.py` (list prices of the two models above, per million tokens). By that formula one
benchmark with a few hundred citing papers costs on the order of one US dollar, and a corpus of
several hundred benchmarks on the order of a thousand, about half for the extraction calls and
more than a third for the second read. For a benchmark that has no record yet the driver prints that
it has no estimate. The formula covers the entries that dominate the cost, not every entry.
The spend the driver reports after a run is the sum of the cost lines the entries print. Several
entries compute that line with per-token rates of their own that are lower than the list prices
above, and some print none, so the reported spend is a lower bound on what the endpoint bills.

## 6. Adding one benchmark

The commands run from the repository root. They call models and the services of section 5.

```bash
export AUDIT_ROOT=$PWD/work/audit
export OPENAI_BASE_URL=...  OPENAI_API_KEY=...

# 1. Intake. Only identity is asserted: name, defining paper, a line of domain text.
cat > new_entries.json <<'EOF'
[{"canonical_name": "HybridQA",
  "arxiv_id": "2004.07347",
  "paper_title": "HybridQA: A Dataset of Multi-Hop Question Answering over Tabular and Textual Data",
  "github": "https://github.com/wenhuchen/HybridQA",
  "domain": "multi-hop question answering over tables and linked passages",
  "modality": "text"}]
EOF
python monitor/audit/add_benchmarks.py new_entries.json            # dry run
python monitor/audit/add_benchmarks.py new_entries.json --apply

# 2. Resolve the defining paper, then look at the record and at the price of the rest.
python monitor/audit/run_audit.py --benchmark HybridQA --only resolve
python monitor/audit/run_audit.py --benchmark HybridQA --skip resolve --estimate

# 3. Only in a data root that has no _primary_metric.json yet: read the official metrics first.
python monitor/audit/run_audit.py --benchmark HybridQA --only primary_metric

# 4. Every other entry, scoped to this benchmark.
python monitor/audit/run_audit.py --benchmark HybridQA --skip resolve

# 5. Read the board.
python monitor/audit/render_leaderboard.py HybridQA --markdown
```

Step 3 is needed once per data root. The entry align (position 15) takes the benchmark's own
metric from the page builder `make_ui_data.py`, and the page builder refuses to load without the
file `_primary_metric.json`. The entry primary_metric (position 21) writes that file, so the
default order does not provide it in a new data root: the run stops at align with the message
`cannot read <root>/_primary_metric.json`. primary_metric needs only the resolved record, so it
can run directly after resolve. Once the file exists, the default order runs through. For a
benchmark that the file does not hold yet, align then takes the metric from the other sources of
the page builder (the rows of the defining paper, the note in the catalog, the majority of the
rows), and primary_metric adds the benchmark later in the same run.

`--benchmark` scopes the entries to one benchmark: resolve and extract take the name as an
argument and select every catalog entry whose name contains it (case ignored), so a name that is
part of a longer name (ChemBench, ChemBench4K) selects both there. For the other entries the driver
loads `_only_benchmark.py`, which filters the record list inside the entry's interpreter. There
the name is matched after normalisation; when nothing matches, the hook falls back to a substring
match and prints a notice, so check the first lines of the log.
The last entries rebuild the payload and the page from all records in the root.

To collect marks and build the shortlist:

```bash
python monitor/web/serve.py --page $AUDIT_ROOT/site/index.html \
       --comments $AUDIT_ROOT/_comments.json --stars $AUDIT_ROOT/_stars_live.json
python monitor/audit/candidate_set.py             # stars + comments + rows -> _candidate_set.json
python monitor/audit/candidate_domains.py         # optional: one model call, domain groups and a rank
python monitor/audit/run_audit.py --only page     # rebuild the page with the shortlist tab
```

`candidate_set.py` also reads two optional files that hold the outcome of the read-back:
`_candidate_fixes.json` (per benchmark, method and paper: the corrected score, its quotation, or
the instruction to drop the pair) and `_lead_resolution.json` (benchmark names written in comments,
resolved to catalog names). They are written by the people doing the read-back; no script of this
folder produces them.

Other entry points: `--recovery` runs the entries against `_v3_recovery/` and leaves the records
untouched; `revalidate_evidence.py --apply` recomputes the mechanical evidence flags after a
change to the quotation matching; `check_staleness.py` reports judgments made by an older stage
version; `python monitor/audit/test_audit_gates.py` runs the offline regression tests of the gates
(no network, no model). The page has its own test in `monitor/web/tests/`.

Scripts that are run by hand and are no driver entry (the header of each gives its command):

- candidates for the catalog: `find_missing_benchmarks.py` collects benchmark names announced in
  the titles of the cached citing papers, `classify_missing.py` sorts them, and
  `select_candidates.py` judges which are worth an audit and appends the chosen ones to the catalog;
- name variants: `find_variants.py --harvest-only` finds names that extend the name of an audited
  benchmark and writes `_variant_candidates.json`,
  `resolve_external.py` settles by web search whether each is the same benchmark, a subset or
  another benchmark, and `apply_identity.py` writes the verified answers into the records, where
  extraction reads them;
- `merge_recovered_rows.py <record> <recovery record>` adds the rows that a `--recovery` run
  recovered to the rows of the record and changes nothing else; it is a dry run unless `--apply`
  is given, and then writes the merged record to the second path;
- `upgrade_fulltext_cache.py` replaces cached PDF and HTML texts by the LaTeX source where arXiv
  has one;
- `resolve_method_macros.py` is the macro expansion that two validators import; run by itself it
  rewrites method names that are LaTeX macros.

**Taking a benchmark out of scope.** A record whose field `out_of_scope` is true is left out of the
driver's estimate and of the page payload, and 21 entries skip it: boards, names, baselines, claims,
subtype, metric_group and every validator except regate. repro_repo judges no method that occurs
only in such a record, but writes verdicts found elsewhere onto its rows. The other entries do not
test the field.
No script of this release sets it. To take a benchmark out of scope, add `"out_of_scope": true`
to its record `_v3_audit/<benchmark>.json` by hand, after extraction: the extractor does not copy
the field when it builds or rebuilds a record.

## 7. What cannot be rebuilt bit for bit

A fresh run of this code does not reproduce the paper's corpus exactly. The released snapshot
(`monitor/data`) is the evidence; the code shows how it was made and lets a reader audit a
benchmark of their own.

1. **The model.** The judgments are those of GPT-5.4-mini and GPT-5.4 at the time of the run.
   Another model, or the same model later, answers differently.
2. **Cache keys.** Answers are keyed by stage, stage version, model and inputs. Without the
   original cache every call is made again.
3. **Version stamps are tested literally.** `make_ui_data.py` shows only records whose extractor
   version is `e12` and reports the others as dropped. A changed stamp changes the page.
4. **The corpus is not one run of the current code.** Its records carry several extractor
   versions, and later corrections were applied to the page data outside the driver: a re-read of
   several hundred records before publication, row checks on individual benchmarks, and the
   read-back corrections of the shortlist.
5. **Time.** The citation lists were retrieved in July and August 2026. The paper measures 18%
   more citing papers about two months later. Web search results (official boards, repositories,
   identities) are not reproducible.
6. **Full-text assembly.** `fulltext_lib.py` decides which text of a paper is searched for
   quotations: only the files the main LaTeX file includes, nothing after `\end{document}`, no
   comments. Texts cached under an earlier rule are re-assembled on read unless
   `AUDIT_FULLTEXT_REASSEMBLE=0` is set.
7. **The pre-filter.** Alias matching and the removal of comments and related work decide which
   papers are read at all. The paper states that the recall of this filter was not measured.
8. **Order and `--apply`.** Several scripts are dry runs unless `--apply` is given; the driver
   passes it. Running scripts by hand in another order changes the records (section 4).
9. **Fallbacks that do not stop a run.** A failed citation fetch yields a shorter cached list;
   the optional full-text search is skipped when it is not configured; `--benchmark` is a
   substring match in the driver's estimate and in resolve and extract, and the scoping hook falls
   back to a substring match with a notice.
10. **The page.** The payload holds the audit only; it has no field for runs of the coding agent.
    The `page` entry builds the page with `monitor/web`.
