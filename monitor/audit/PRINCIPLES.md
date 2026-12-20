# Principles of the benchmark audit

The audit builds, for each benchmark, a leaderboard of published results in which every number
carries the evidence it rests on, and it proposes the comparable state-of-the-art (SOTA) agents.
Its output goes into a paper, so correctness dominates cost and latency. This document states the
rules the stage scripts follow and the reason for each. The paper describes the same procedure in
Section 3.1 and Appendix A; `README.md` maps it to the scripts.

Terms. A *benchmark* `b` has a *defining paper* `p_b`. A *row* is one published result on `b`: a
method, a score, the metric as the reporting paper names it, and the deviations from the official
setting. The *record* of a benchmark holds all its rows with their evidence. A row is *verified*
when its attribution, its binding to the benchmark, its score quotation and its method name stand.
A verified agent row whose repository was judged to implement the method, under an unchanged
protocol, is a *candidate*.

## 1. A model judges meaning; code checks facts

Any step that needs a semantic judgment is a model call that reads the actual text. Examples: is
this the paper that defines the benchmark or one that only uses it; is this method multi-agent;
did this paper change the evaluation protocol; does this repository implement the method.
Hand-written rules (regular expressions, keyword lists, substring matching) are used only for
facts that are fully mechanical: identifier overlap, counting, arithmetic thresholds, caching,
paging, and whether a given string occurs in a given text.

- A rule that survives is declared: it has a name in the record or in the log, so a reader can
  audit it.
- Labels are derived from extracted facts. The model returns the facts and a quotation (for
  example the episode length, the size of the human-rating study, the access terms); code derives
  the label. Thresholds can then change without a new judgment.
- The evidence a judge sees is never cut to save money. A judgment made on a fragment of a paper
  is a wrong judgment, not a cheap one. Limiting how many items are judged (a pilot before a full
  run) is fine; limiting how much of the source each judgment sees is not. Cost is controlled by
  caching answers and by not asking the same question twice.

## 2. The quotation rule

A score is kept only if the extractor returns a verbatim quotation for it, the quotation occurs in
the paper (whitespace normalised, nothing else relaxed), and the quotation contains the number.
This check is deterministic code. It is never the model's own report that it quoted correctly.

The same rule holds for every label that can exclude a benchmark or a row: method type,
reproducibility, the testability blockers, scope, a changed protocol, a subset.

1. The judge returns a verbatim quotation that supports the label.
2. Code confirms that the quotation occurs in the source text.
3. A label whose quotation fails becomes `unknown`, and `unknown` may never be the reason
   something is excluded. It can decline to promote; it cannot demote.

Two consequences. Human effort at construction time (people writing or validating a dataset) is
not human judging at evaluation time; only the second is a blocker. And the mechanical part ends
at "this sentence occurs in the paper": what the sentence means stays with the judge.

## 3. Attribution is a separate pass

A quotation that checks out proves that the number is in the paper. It does not prove that the
number belongs to this method, on this benchmark, under this metric: a neighbouring table row, a
column for another dataset or an improvement over a baseline all pass the mechanical gate. The
paper reports that 16% of the quotation-validated results fail attribution.

So a second model pass judges every row: does this score belong to this method, this benchmark
and this metric. The extractor is not its own checker, and the pass covers every row. Choosing
"suspicious" rows first would itself be a semantic judgment, and a misattributed number usually
looks plausible.

The binding of a score to the benchmark is established in the cheapest sound way: by the table's
column header, row group or caption when one names the benchmark, and by a judged verdict
otherwise. A verdict whose stated reason does not name the benchmark is refused.

## 4. Identity is resolved once and then frozen

Which paper defines a benchmark is metadata, not something to recompute in every run.

- Resolution follows a fixed chain: curated links of the catalog entry, then Semantic Scholar,
  then an optional full-text search, then a web search whose answer is accepted only when its
  quotation is found in our own fetch of the cited page.
- Curated links outrank automatically scraped identifiers, and the record says which source
  decided.
- `no_defining_paper` is a legitimate value (competition datasets, community resources), reached
  only after the whole chain has failed.
- A variant or subset has its own identity, linked to its parent. Variant detection runs before
  extraction, because extraction has to ask about the variant and not about the parent.
- The verified identity is written to a registry. Later stages read it and do not derive it
  again.

## 5. Scope and testability

The audit serves a comparison of a coding agent with purpose-built agents on non-coding tasks.

- Benchmarks whose requested outcome is code are out of scope. They are flagged, not deleted.
- A collection that only aggregates other benchmarks is flagged and not swept, because its
  constituents are already separate entries and its score is a mixture. (The record of such a
  collection cites this rule as `AUDIT_PRINCIPLES D(b2)`.)
- Exactly three conditions make a benchmark untestable: grading that needs human raters at scale,
  a simulation with a very long horizon, and proprietary access. Paid interfaces, live web access,
  GPU compute and token volume are cost. They are recorded and never used to exclude.

## 6. Deviations are recorded, not rejected

A published number has a frame: metric, split, setting, sampling regime, backbone model.

- A result on a subset, with a changed metric or under another setting stays on the board with
  its deviation and the quotation that establishes it.
- A subset is a caveat and not a disqualification: the coding agent can be run on the same subset
  when the subset is documented. A changed protocol disqualifies, because the task itself was
  replaced.
- The best result on the full benchmark is kept apart from the best result in any frame. A subset
  result is never reported as the benchmark's result.
- Agent rows, plain-model rows, classical-system rows and human performance are kept apart. Human
  performance is a ceiling, not a competitor.
- A row is a method on a backbone in a frame. The same method reported by several papers keeps
  all its numbers, each with its source; a reproduction that differs from the original is
  information.
- The official metrics of a benchmark are read from its defining paper, each with the sentence
  that defines it and its direction. Metric names used by citing papers are mapped to them once
  per benchmark, with the whole list in view. A direction is a fact about a row and is never
  inferred from a metric name alone.
- Refuted rows stay visible with the reason. A row that silently disappears teaches nothing.

## 7. Method type

A method counts as multi-agent only if it has at least two distinct agent roles or instances that
communicate or coordinate (planner and executor exchanging messages, debate, role-specialised
teams). A single agent that reasons step by step, reflects on its own output or calls tools is a
single agent. Papers use the word loosely, so the judge is given this definition and returns a
quotation about the row it types, not about the paper's own system. A row with a model's name is a
model; a row named "Human" is a human.

## 8. A repository is judged from its contents

Whether a method can be re-run decides whether it can serve as an opponent.

- The repository is located from the paper's links and, failing that, by web search. It is then
  judged from its own README, file list and dates: does it exist, is it this method's repository,
  does it implement the method.
- Matching a repository to a method by name is not evidence, because names collide. A repository
  whose last commit predates the paper by years and whose description is about something else is
  withdrawn.
- The verdict has three levels: code that implements the method, partial code, no working code.
  The record keeps the judgments the verdict was derived from.
- The backbone model need not be open. The agent framework must be.
- A method name that is a LaTeX macro, the word "Ours" or a description cannot be looked up. Such
  a row is named from the paper's own definitions where they exist and is otherwise unverified.

## 9. Independence is shown, not decided

Whether a usable opponent exists and whether anyone other than the benchmark's authors has
evaluated on it are two questions. The second does not veto the first. An agent reported only by
the paper that defines the benchmark is kept and labelled as author-reported, so that such rows
are never mixed silently with independent results.

## 10. Official leaderboards are kept apart

Where a benchmark has an official leaderboard, it is found, its table is parsed, and the page is
judged for being the official board and for who publishes it. Its entries are stored beside the
paper rows and linked to the row of the same system where there is one, with agreement or
disagreement of the two scores shown. A board entry has no passage in a paper against which its
number can be checked, so it is never a candidate. The board is a reference for the person who
designates the SOTA agent.

## 11. The procedure proposes; a person designates

The automated stages end with a board per benchmark and its candidate rows. What follows is done
by people and is part of the method.

1. Reviewers read the boards on the page and mark benchmarks and methods.
2. Each marked pair is read back against the paper that prints the score, by a second reader. A
   corrected score replaces the extracted one and the original stays visible.
3. An author of the study designates the comparable SOTA agent: a purpose-built agent with public
   code, a replaceable backbone model and a documented evaluation set. A system whose advantage
   comes from a model trained by its authors is not comparable. When a benchmark's own paper
   introduces an agent, that agent is designated if it meets the conditions and no stronger
   comparable agent has been published.
4. Higher published results that were not used are listed with the reason.
5. The search is repeated shortly before the comparison, because the literature keeps moving.

Agreement between two model passes is not a measurement of the procedure's accuracy. The scores
that enter a comparison are checked by a person against the table that prints them.

## 12. Rules of the implementation

- **The stage order is a dependency order.** Extraction rebuilds rows, so links from board entries
  to rows are written after it. Naming follows attribution and precedes the repository stage.
  Metric mapping follows every stage that can change a metric string. The driver is the supported
  entry point, because a stage that is run by hand is run once and is missing from every record
  extracted later.
- **Answers are cached by stage, stage version, model and inputs.** A change to one prompt bumps
  one version stamp and recomputes one stage. Every record carries the versions and models that
  produced it.
- **Each field belongs to one stage.** A stage that rebuilds a record carries forward every field it does not
  own. A judgment about the method (its repository, its name, its number of agents) survives a
  new reading of the paper. A judgment about a number (attribution) survives only while the number
  is unchanged, and the record says when it was dropped. The key that matches rows across a
  rebuild is not a field that another stage rewrites.
- **A results file is a cache.** It is merged, never replaced by the output of a partial run.
- **Every stored judgment has a consumer.** A field that decides whether a row can be used is
  read by the renderer. The single definition of a usable row lives in `render_leaderboard.py`,
  computed at render time, and every other consumer imports it.
- **A missing input is not a neutral default.** A build that lacks a required file stops. A build
  that takes a default for an optional file prints which one, so a degraded page cannot be
  mistaken for a complete one.
- **A fix goes into the stage, not into the record.** A defect found on one benchmark is a defect
  of a stage and will recur on the next benchmark. The correction belongs in the stage, with its
  version stamp bumped and a test in `test_audit_gates.py` that fails when the fix is reverted.
- **Estimate before spending.** The driver prints the expected cost of a run from the volumes the
  records hold, with the constants it used.

Tiers (`T1`, `T2`, ...) and the run-value ranking are planning aids for choosing which benchmarks
to run first. The paper does not use them, and they do not affect which rows are verified or
candidates.
