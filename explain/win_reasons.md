# Reasons for one-sided wins

**This document describes the rules as implemented.** The reason categories for instances that only one agent
solves were not written as a codebook before the annotation. They are defined by the scripts that assigned and merged
the labels and by the instructions given to the annotators. This document writes those rules down in the paper's
terms. It was written after the annotation, from the scripts.

Each one-sided win carries **one** reason code: the main reason for the win. The released tables carry the code and,
in the `reason` column, the category the paper prints.

## 1. Which instances are labelled

- A benchmark scored right or wrong: exactly one agent scores 1.
- A benchmark with continuous scores (CRAG, BRIGHT, OOLONG, GISA, InsightBench): one agent's score is higher by more
  than 1e-9. The tolerance removes one pair of scores that differ only by a floating-point residue.

`explain/aggregation/common.py` holds this rule as `win()`. In the paper's instance sets, 275 instances are solved only
by the purpose-built agent and 377 only by the coding agent (Codex).

## 2. Instances only the purpose-built agent solves

### 2.1 Codes and the paper's categories

| Code | Rule | Category in the paper (`reason`) |
|---|---|---|
| `R-DATA` | A resource Codex lacked decided the instance, and the resource is data Codex could not reach: a live service or a curated memory. | data or tools that only the purpose-built agent used (`data`) |
| `R-TOOL` | A resource Codex lacked decided the instance, and the resource is a model or tool applied to evidence both agents had. | data or tools that only the purpose-built agent used (`tool`) |
| `W-STEP` | A named step of the purpose-built agent's process decided the instance, with the same information on both sides. | explicit step (`explicit_step`) |
| `V-READ` | Both agents had the same information and reached different answers; no step of the purpose-built agent is responsible. | same information (`same_information`) |
| `I-ARTIFACT` | The win comes from delivery, answer format or the grader on Codex's side. | format or scoring (`format_or_scoring`), empty answer (`empty_answer`) or deployment (`deployment`); see 2.4 |
| `G-GOLD` | The reference answer is questionable. | disputable reference answer (`disputable_reference`) |

`R-DATA` and `R-TOOL` are one code, `R-REACH`, until the split of 2.3.

### 2.2 How a code is assigned

Labels come from two procedures.

**Direct labelling by two annotators.** Two annotators read both traces and each give one code; a third annotator
rules on disagreements (`briefs/`). The annotators also fill the fields of 2.3.

**Labels kept from the first pass.** The first pass combined two earlier per-instance annotations and a direct read:

1. One earlier annotation gives each win one of the five classes of the table above (resource, step, no responsible
   step, delivery or grader, questionable reference). It maps one to one onto the codes.
2. A second earlier annotation gives each win a family, which maps onto the codes as follows: tool -> `R-REACH`;
   search -> `R-REACH` when the annotation flags a resource, a dense-retrieval scope or a live service, else
   `W-STEP`; check, count, ensemble -> `W-STEP`; rule -> `R-REACH`; format -> `I-ARTIFACT`; interpretation ->
   `V-READ`; chance -> `G-GOLD` when the annotation names an ambiguity, the reference or a dispute, else `V-READ`.
3. An instance with no earlier label, with one label only, or with two labels that disagree after mapping is read
   from the traces, and the code is set per instance. A per-instance decision takes precedence over both earlier
   annotations. Otherwise the first annotation's class is the code.
4. BRIGHT is decided by rule: when the purpose-built agent's first embedding retrieval already scores higher than
   Codex's final ranking, the code is `R-REACH` (the retrieval model); otherwise it is `W-STEP` (the
   read-and-rerank loop supplied the margin).
5. A verification pass re-read a sample of the labels and moved individual labels; the moves are applied to the
   code. BRIGHT wins on which the purpose-built agent's retrieval scope did beat Codex's moved from `W-STEP` to
   `R-REACH`.

### 2.3 Derived fields

- **Split of the resource code.** `R-REACH` becomes `R-TOOL` on BRIGHT and EarthBench, and on ChemBench when the
  label's subtype names the RDKit toolkit; every other `R-REACH` becomes `R-DATA`. The released table carries the
  flag `rdkit` for this rule. `wins_purpose_built.run()` asserts the rule on every row.
- **Did Codex attempt the step** (`codex_attempted_step`, `W-STEP` only). 1 when the equivalent operation is visible
  in Codex's trace, 0 otherwise. Only visible artefacts count: tool calls with their inputs and outputs, writes of
  the answer, web searches and the final message. The marker depends on the step: code that iterates over records
  for record-by-record counting; a second write of the answer or re-ranking wording for read-and-rerank; arithmetic
  in executed code for recomputation from raw cells; parsing code for exhaustive enumeration of stored facts; a
  confidence statement for a confidence filter; ten or more web searches for exhaustive web search; wording that
  weighs missing information for an evidence standard; an abstention or a challenge of the premise for abstaining
  when evidence is missing. ELAIPBench's forced second pass is set to 0 for every win: the equivalent would be a
  second pass over the answer, and no Codex trace on these instances rewrites its answer.
- **Capabilities.** Every `R-DATA`, `R-TOOL` and `W-STEP` win belongs to exactly one capability, a named resource or
  step of one purpose-built agent. `CAP` in `explain/aggregation/wins_purpose_built.py` lists each capability with
  its code and the benchmark rule that selects its wins; the script asserts that the capabilities cover each such win
  once.
- **Codex had the data and tools for the step.** The number of explicit-step wins minus those of the prompt tuned on
  labelled data (Codex has no such data) minus the two read-and-rerank wins on which the purpose-built agent's
  retrieval scope beat Codex's.
- **Margin below threshold.** On a continuous benchmark, a win with a margin below 0.05 was marked for the
  annotators; the mark does not change the code.

### 2.4 Regrouping in the paper

The paper's counts differ from the codes in two places. Both are in the `reason` column and are applied by
`explain/aggregate.py`; the code column keeps what the annotators assigned.

1. Eight GISA wins with the code `I-ARTIFACT` are counted as explicit steps (`regrouped_to_explicit_step` = 1). On
   them Codex's answer lacked the scorer's table format, and the purpose-built agent has an explicit step that
   reformats the answer table into that format. With them the paper counts 75 explicit-step wins.
2. The remaining `I-ARTIFACT` wins are split by what happened on Codex's side: a format or scoring issue (27), an
   empty answer (2; the failure label of the same pair is `ABSTAIN`, a premature end of the turn), or a fault of the
   deployment (1; the failure label is `INFRA`).

Resulting counts on the 275 wins: data or tools 41 (data 3, tool 38), explicit step 75, same information 107, format
or scoring 27, disputable reference answer 22, empty answer 2, deployment 1.

## 3. Instances only the coding agent solves

### 3.1 Codes and the paper's categories

| Code (`code`) | Rule | Category in the paper (`reason`) |
|---|---|---|
| `P-STAGE-LOSS` | The purpose-built agent lost information the answer needed between two stages of its pipeline (conversion, extraction, selection of passages or records). | lost between stages (`lost_between_stages`) |
| `P-DROP` | A selection step of the purpose-built agent discarded a correct candidate: a vote, a filter, a re-ranking. | correct candidate discarded (`candidate_dropped`) |
| `P-BRANCH` | A correct candidate never left its branch: one branch found it and the agent never submitted it. | unsubmitted branch (`unsubmitted_branch`) |
| `P-BUDGET/TOOL` | The purpose-built agent hit its own step limit, its own tool failed, or its own retrieval returned nothing. | step limit or tool error (`step_limit_or_tool_error`) |
| `P-INFRA/DELIVERY` | The purpose-built agent's answer was lost in delivery (answer format or channel) or its run failed in the deployment. | answer-format or setup failure (`answer_format_or_setup`) |
| `C-ANY` | The purpose-built agent reasoned wrongly or retrieved partially, and Codex's own computation or its own access to the data decided the instance. | Codex computed or accessed it (`codex_access_or_computation`) |
| `V-READ` | Both agents had the same information; the purpose-built agent reasoned wrongly and nothing on Codex's side was decisive. | same information (`same_information`) |
| `G-GOLD` | The purpose-built agent's answer is not a failure of the agent: a questionable reference or an equivalent answer the judge rejected. | disputable reference answer (`disputable_reference`) |

The first four codes are the **pipeline losses**: the purpose-built agent lost the answer inside its own pipeline.
`C-ANY` is the union of three finer codes kept in `code_detail`: `C-COMPUTE` (Codex's computation), `C-ACCESS`
(Codex's access to data, a corpus or the web) and `C-WHOLE-INPUT` (Codex read the whole input). `P-DROP` and
`P-BRANCH` are one code, `P-DROPPED-CANDIDATE`, in `code_detail`.

### 3.2 Precedence

The code is decided on the purpose-built agent's side first, then on Codex's side, then by reading:

    G-GOLD > P-INFRA/DELIVERY > P-BUDGET/TOOL > P-STAGE-LOSS > P-DROPPED-CANDIDATE
           > C-COMPUTE / C-WHOLE-INPUT / C-ACCESS > V-READ

For labels kept from the first pass, the input is the kind of the purpose-built agent's failure on the instance
(from an earlier labelling of those failures, by hand or by rule from structural fields of the agent's records) and an
earlier attribution of the win:

1. The failure is not a failure of the agent (reference error, ambiguous reference, judge false negative, dataset
   defect, valid answer that is not the reference) -> `G-GOLD`.
2. Deployment crash -> `P-INFRA/DELIVERY`. Answer-format or channel loss -> `P-INFRA/DELIVERY`, except an answer the
   judge rejects although it equals the reference literally (an unsimplified ratio) -> `G-GOLD`.
3. Own step limit or own tool error -> `P-BUDGET/TOOL`. A retrieval miss counts here when the agent's own retrieval
   returned nothing, never surfaced the reference item or never opened it.
4. Information lost between stages -> `P-STAGE-LOSS`.
5. A correct candidate lost in selection or fusion -> `P-DROPPED-CANDIDATE`.
6. Otherwise (a reasoning failure, or a partial retrieval miss) the Codex side decides: the attribution names
   Codex's computation -> `C-COMPUTE`; it names Codex's direct access -> `C-ACCESS` on BRIGHT, GISA and
   STaRK-PrimeKG and `C-WHOLE-INPUT` elsewhere; no such attribution and a partial retrieval miss -> `C-ACCESS`; no
   such attribution and a reasoning failure -> `V-READ`.
7. Without a failure label, the attribution alone decides: reasoning of the purpose-built agent -> `V-READ`;
   reference or judge -> `G-GOLD`; selection with a correct candidate -> `P-DROPPED-CANDIDATE`; information loss
   between stages -> `P-STAGE-LOSS`; deployment, budget or format -> `P-INFRA/DELIVERY`. An instance that no rule
   resolves is read from the traces.

Rules for single benchmarks and per-instance decisions from a direct read are applied on top:

- BRIGHT, from the two rankings: the purpose-built agent read more reference documents than it ranked into its top
  ten -> `P-DROPPED-CANDIDATE`; else Codex has more reference documents in its top ten -> `C-ACCESS`; else `V-READ`
  (same documents, better order).
- ELAIPBench, for a stage-loss label assigned by rule: the snippets the agent extracted are checked for the terms of
  the correct option. Terms present -> `V-READ` (the judging stage misread them); terms absent -> `P-STAGE-LOSS`
  with high confidence; unclear -> `P-STAGE-LOSS` with low confidence.
- A verification pass re-read a sample and moved individual labels; the moves are applied before the derivations of
  3.3.

Labels made later by two annotators and an adjudicator use the same codes and the same precedence, decided directly
from both traces.

### 3.3 Derived fields

- **`code`** from `code_detail`: `P-DROPPED-CANDIDATE` becomes `P-BRANCH` when the correct candidate stayed inside
  its branch (it was ranked below another candidate within the branch, or it was the output of a second answer path
  that the agent never reports), else `P-DROP`. `C-COMPUTE`, `C-ACCESS` and `C-WHOLE-INPUT` become `C-ANY`. Every
  other code is unchanged. `wins_codex.run()` asserts this.
- **`code_strict`**, the strictest labelling rule: every `P-BRANCH`, every ELAIPBench `P-STAGE-LOSS` with low
  confidence and one FinanceMath `P-DROP` (set per instance) become `V-READ`.
- **Lost inside the pipeline**: `code` is one of `P-STAGE-LOSS`, `P-DROP`, `P-BRANCH`, `P-BUDGET/TOOL`. The paper's
  pooled share is 166 of 377 (44%); under `code_strict` it is 35%.
- **`codex_used`**: what Codex used on the instance, from its trace. For labels of the first pass it is set by rule
  from trace features, first match wins: `web` (FrontierScience and MatSciBench: the run used web search), `compute`
  (it ran a computation before answering), `whole_input` (it read the input in full), `code_retrieval` (on a
  benchmark whose input is a staged file or corpus, it computed on or queried that input with code), `data_access`,
  `none`. GISA is `web+code` (every Codex run there uses web search
  and code). `unknown` marks a run without a session log. Later labels carry the annotators' value. This field
  describes Codex's run; it is not the reason code.

The paper's two counts on Codex's side are read from these fields by `explain/aggregate.py`: Codex used code, a data
service or the web on the instances whose `codex_used` is `compute`, `code_retrieval`, `data_access`, `web` or
`web+code` (211 of 377), and its own data access or computation is the main reason on the instances whose
`code_detail` is `C-COMPUTE` or `C-ACCESS` (36).

## 4. Where a label comes from

The column `label_basis` of both tables records how the label was made:

- `two_annotators`: two annotators labelled the instance independently from both traces, and a third adjudicated;
- `direct_read`: a label of the first pass that rests on a direct read of both traces;
- `earlier_annotations`: a label of the first pass derived from the earlier per-instance annotations by the rules
  above, some of them assigned by rule from structural fields of the purpose-built agent's records.

The first two together are the labels "from a direct read of both traces" in the paper: 215 of the 275
purpose-built-only wins and 164 of the 377 Codex-only wins.
