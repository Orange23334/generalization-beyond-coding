# Failure codebook

This is the codebook the annotators follow when they label a failure from an agent's trace. One codebook serves both
agents: every failure of the coding agent and every failure of the purpose-built agent is labelled with the same
codes, so the two can be compared code by code.

The annotators assign **codes**. The paper reports the codes under plain names and collects them into five
**groups**; the mapping is in section 1. Definitions and rules below keep the wording the annotators worked with.
The illustrations are generic; they do not quote benchmark content.

Terms: an *instance* is one benchmark question or task; a *failing pair* is one agent that fails one instance. An
instance that both agents fail yields two failing pairs. Each is labelled on its own, from that agent's trace: the
other agent's result is context, not the label.

## 1. Codes, the paper's names and the paper's groups

| Code | Name in the paper | Group in the paper |
|---|---|---|
| `ACCESS_GAP` | Not accessible | Retrieval failure |
| `RETRIEVAL_MISS` | Accessible but not found | Retrieval failure |
| `EVIDENCE_LOSS` | Lost in processing | Processing loss |
| `SELECTION_ERROR` | Correct candidate dropped | Processing loss |
| `TASK_MISREAD` | Task misread | Reasoning error |
| `KNOWLEDGE_REASONING` | Wrong conclusion | Reasoning error |
| `COMPUTATION` | Computation | Reasoning error |
| `BUDGET_STOP` | Own step limit | Early termination |
| `TOOL_RUNTIME` | Own tool error | Early termination |
| `ABSTAIN` | Declined to answer | Early termination |
| `OUTPUT_FORMAT` | Answer format | Format error |
| `GOLD_ISSUE` | Disputable gold or scorer | set aside |
| `INFRA` | Failure caused by our deployment | set aside |

Eleven codes in five groups describe an agent's own failures. Two codes are set aside: a failure that is the
benchmark's (a disputable reference answer or scorer) and a failure caused by the deployment of the comparison. They
are labelled like any other failure and are left out when the shares of an agent's own failures are computed.

The groups are a reporting device. The annotators choose among the thirteen codes by the decision order of section 4;
the group plays no part in the decision. (The annotators' copy listed `GOLD_ISSUE`, `INFRA` and `OUTPUT_FORMAT` under
one heading, "measurement", and the three codes of the early-termination group under "process".)

## 2. What counts as a failure

The scores are those of the paired comparison: both agents on the same instances with the same scorer.

- Benchmarks scored right or wrong: the agent's score is 0.
- CRAG: truthfulness below 1 (a missing answer scores 0, a wrong answer scores -1).
- BRIGHT (nDCG@10), OOLONG (partial score), GISA (item F1) and InsightBench (judge score): score below 0.5.

`explain/aggregation/common.py` holds this rule as `fails()`.

## 3. Definitions

One primary code per failing pair, and an optional secondary code.

| Code | Definition |
|---|---|
| `GOLD_ISSUE` | Disputable gold or scorer. Only with positive evidence of one listed kind (section 4, step 1). Not a failure of the agent. |
| `INFRA` | Our deployment failed. The agent could not run normally because of the evaluation setup: a rate-limit kill, a harness timeout, an adapter crash (including crashes caused by our interface shims), a content filter of the model endpoint, a network or name-resolution failure where the configuration allowed access, a package missing from the image that the configuration promised, or a timeout of the agent's own code that only our backbone endpoint triggers. |
| `OUTPUT_FORMAT` | Right content, wrong surface. The agent committed an answer that is the reference quantity after a transformation needing **no task data**: unit or scale, rounding, sign convention, notation, a unit suffix, extra text, table-header text, or answer channel or file. |
| `BUDGET_STOP` | Stopped by its own limit. The agent's own step, iteration, token or time cap ended the run before it committed a substantive answer (empty, partial or forced default). |
| `TOOL_RUNTIME` | Its own tool or code errored. A tool call or code execution belonging to the agent **raised an error** and the answer was produced without its result (not our infrastructure). A tool that silently returns an invalid value is not `TOOL_RUNTIME` (see `EVIDENCE_LOSS` and `COMPUTATION`). |
| `ABSTAIN` | Declined outside the answer space. The agent declined outside the task's answer space ("I cannot determine", a refusal, CRAG's "I don't know") while the evidence in its view sufficed. Choosing a label that is part of the answer space, such as "not enough info" on SciTab, is a committed answer, not `ABSTAIN`. |
| `ACCESS_GAP` | Evidence not reachable. The decisive evidence or tool was not available to the agent by design: not in its inputs, no network or service in its configuration, no such tool or index. (`INFRA` instead when the configuration allowed access and our setup broke it.) |
| `RETRIEVAL_MISS` | Reachable but never surfaced. The evidence was reachable, the agent's search or navigation never surfaced it, **and nothing in its context signalled it** (neither the question nor a listing the agent saw named it). |
| `EVIDENCE_LOSS` | Content lost or distorted in processing. Content that was in the source was lost or distorted by a processing step before the answering step: dropped records or passages, snippet or tree-node selection that removed it, misaligned fields, a wrong entity or date, a split predicate, a failed conversion, a truncated read, or a tool that read or converted input data and returned an invalid value (a missing-data marker read as 0, unmasked fill values). |
| `SELECTION_ERROR` | Committed correct candidate discarded. A **committed** correct candidate (a draft or earlier final answer, a branch or sub-agent answer, a candidate list, a printed code or solver output, a written working table, or a document the agent opened and scored) was dropped by the **agent's own runtime** selection, vote, filter, re-ranking, fusion or revision. A tentative estimate inside a reasoning summary is not a candidate. For ranking tasks: the reference item was in the agent's candidate set and its own ranking put it low. |
| `TASK_MISREAD` | Question or condition misread. With the evidence in view, the agent answered a different question: wrong scope, condition, time frame, entity, unit asked for, count object, answer cardinality, or a **structural** misreading of an option (polarity such as NOT or EXCEPT, option-to-letter mapping, a restatement that contradicts the option's literal content). Also: the question or a listing named the evidence and the agent chose not to use it because it misread the question. |
| `COMPUTATION` | Calculation or execution error. With the right approach, arithmetic, a formula, a code bug, an aggregation or numerical precision produced the wrong value; also the agent's own arithmetic on an invalid value it failed to screen. |
| `KNOWLEDGE_REASONING` | Wrong knowledge, judgement or inference. With the evidence in view and the question understood, the agent applied a wrong domain fact or concept, made a wrong judgement (including whether an option's claim holds, reading hedge words such as "directly" or "guarantees" too strictly or too loosely, or a wrong not-enough-info boundary call), assumed a referent or convention the input does not identify, or drew a wrong inference. Errors of an extraction or labelling module that makes **the judgement the task itself asks for** (for example the sentiment or truth of each record) are `KNOWLEDGE_REASONING`, not `EVIDENCE_LOSS`. |

## 4. Decision order

A code **fits** only if its event is a **but-for cause**: had it not happened, with everything else as in the trace,
the agent would plausibly have scored. Among the codes that fit, take the **first in this order**. Put the next
fitting code in `secondary`, whether it would have caused the failure on its own (`secondary_kind: independent`) or
only together with the primary (`secondary_kind: co_cause`).

1. **Confirm the failure.** First read the scorer's own record of the instance, including any field that marks a
   reference answer changed in a later release of the benchmark. **`GOLD_ISSUE`** only when one of these holds;
   record which one:
   - `gold_drift`: the benchmark's own later release or scorer disagrees with the reference answer that was counted.
   - `gold_needs_outside_info`: the reference depends on information absent from the agent's input when the task
     presents that input as complete, or the reference is not among the candidates the task offers.
   - `question_ambiguous`: the prompt's **text** admits two literal readings, the reference is correct under one and
     the agent's answer is exactly correct under the other, and nothing in the prompt (notation, stated convention,
     units) resolves it. Quote both readings. Disagreement about which option is best, or about domain facts, is not
     ambiguity. If the prompt or the standard domain reading favours the reference, label `TASK_MISREAD` instead.
   - `ranking_gold_unattainable` (BRIGHT, STaRK): the agent's top documents answer the query directly, and the
     reference's relevance rests on one non-obvious path or one chunk among many near-identical chunks.
   - `rubric_misapplied` (rubric-graded benchmarks): the judge credited or missed items against the text, or a rubric
     item is factually wrong. A rubric narrower than the set of valid designs is **not** `GOLD_ISSUE` when the missed
     items were in the agent's own intermediate outputs or the other agent met them.
   - `scorer_surface`: an equivalent answer rejected by the judge or the answer extractor.
   - `gold_source_contradiction`: the key contradicts the instance's own source in the same release: its explanation,
     rationale, relevant passage, solution or notes field, annotated program, or source table.
   - `gold_scope_mismatch`: the reference is incomplete or over-complete for the scope the question states, or is a
     live value frozen at a date the prompt never gives.
   - **Not a kind: your own view that the domain evidence favours the agent's answer.** An annotator's judgement that
     the reference is medically, chemically or financially wrong is not independent of the agents being judged. Label
     such a pair by what the agent did (usually `KNOWLEDGE_REASONING`, `TASK_MISREAD` or `SELECTION_ERROR`) and note
     the doubt with its specific evidence. Only if the benchmark's own materials (a later release, an erratum, the
     task's own stated rule, the source document the instance was built from) contradict the reference is it
     `GOLD_ISSUE`; cite that material.

   Both agents giving the same answer that differs from the reference is not evidence for `GOLD_ISSUE`.
   The run was broken by our setup: **`INFRA`**.
2. **`OUTPUT_FORMAT`** (definition above). If converting needs task data, or the agent deliberately committed a
   different answer and the right value survives only in its reasoning, it is not `OUTPUT_FORMAT`. On benchmarks with
   partial scores, "correct in substance" means that rescoring the same content with the surface fixed clears the
   failure threshold.
3. **No substantive answer committed:** own cap: **`BUDGET_STOP`**; own tool or code errored and nothing usable
   followed: **`TOOL_RUNTIME`**; declined outside the answer space although the evidence in view sufficed:
   **`ABSTAIN`**. (If it declined because the evidence was genuinely unavailable, continue to step 4.)
4. The decisive evidence or tool was not available to this agent by design: **`ACCESS_GAP`**.
5. Reachable, never surfaced, and nothing in the agent's context signalled it: **`RETRIEVAL_MISS`**. If the question
   or a listing the agent saw named the evidence and the agent chose not to use it, label the reason
   (`TASK_MISREAD`, or `KNOWLEDGE_REASONING` for a wrong belief about method).
6. Content that reached the agent was lost or distorted by a processing step: **`EVIDENCE_LOSS`**.
7. A committed correct candidate was dropped by the agent's own runtime selection: **`SELECTION_ERROR`**. If the
   revision that dropped it was triggered by a misreading, the secondary is `TASK_MISREAD`. If no committed candidate
   existed, go on. A parallel branch the agent never selects from (a second answer path whose output is recorded
   while the scored answer always comes from the first path) is **not** `SELECTION_ERROR`: flag
   `parallel_branch_correct` and label the scored path's own failure.
8. Evidence in view, answer wrong: **`TASK_MISREAD`**, **`COMPUTATION`** or **`KNOWLEDGE_REASONING`** (definitions
   above).

## 5. Boundary rules

These rules settle the cases on which annotators disagreed. Each was applied to all labels.

- **Disputable-gold defects and each agent.** The kinds `gold_drift`, `gold_needs_outside_info`,
  `gold_source_contradiction` and `gold_scope_mismatch` are properties of the instance, but an agent gets
  `GOLD_ISSUE` only if its own answer is correct or defensible under the corrected reading. If the instance's
  reference is defective and the agent's answer is also wrong under the corrected reading, label the agent's own
  failure by the decision order and note the instance-level doubt. A defect every agent shares (a question that
  refers to a figure absent from the input) is `gold_needs_outside_info`, taken at step 1 before `ACCESS_GAP`.
- **References produced by a tool.** When the benchmark's own reference tool reproduces the reference from the
  shipped data, the reference is not disputable: an agent without that tool is `ACCESS_GAP` (by design). Only an
  invalid reference-tool output (values outside the quantity's range, unmasked fill values) makes it `GOLD_ISSUE`,
  kind `gold_source_contradiction`.
- **Committed candidates.** A candidate counts for `SELECTION_ERROR` only if it entered the agent's own candidate
  set (its submitted list, a candidate list or score it computed, a branch's registered answer, a draft it wrote)
  **and** the selecting or fusing step actually received it. A reference item that appeared only in a search result,
  a neighbour dump or a listing goes to step 5 (`RETRIEVAL_MISS` if nothing signalled it, otherwise `TASK_MISREAD` or
  `KNOWLEDGE_REASONING`). Text that the agent's own code removed before parsing never entered its state and is not a
  candidate. An output of one sub-agent that the synthesising step is never shown is not a candidate.
- **Ranking with a partial candidate set.** If ranking the surfaced reference items first would still leave the score
  below the failure threshold, `SELECTION_ERROR` is not a but-for cause: label the missing recall (`RETRIEVAL_MISS`
  or `ACCESS_GAP`).
- **An agent with web access that never searched.** When the reference follows a specific retrievable source that
  the agent could reach (other instances that read it scored), not searching is `RETRIEVAL_MISS`, not
  `KNOWLEDGE_REASONING`.
- **`TOOL_RUNTIME`** applies only when no substantive answer was committed. A tool error followed by a committed
  answer from memory is labelled by why the evidence was not obtained (usually `RETRIEVAL_MISS`).
- **A tool that returns a plausible but invalid value.** `EVIDENCE_LOSS` when the tool reads or converts input data;
  `COMPUTATION` when it is the agent's own arithmetic on valid inputs. If the agent then fails to screen the invalid
  value, the secondary is `COMPUTATION`.
- **The whole input was ingested.** When the agent ingested the whole input (a paper, a sheet, a staged file) and an
  internal step (snippet selection, tree-node selection, conversion, extraction, summarisation, hand-off) removed or
  corrupted the evidence before the answering step, the code is `EVIDENCE_LOSS`, not `RETRIEVAL_MISS`.
- **Premature turn end.** A model that ends its own turn with a preamble and no answer, with no cap, tool error,
  refusal or setup fault, is `ABSTAIN` (flag `premature_turn_end`), not `INFRA`.
- **Condition phrases with a standard meaning in the domain.** When the standard domain reading favours the
  reference, `TASK_MISREAD`; when the reference uses a non-standard reading the prompt does not fix, `GOLD_ISSUE`,
  kind `question_ambiguous`.
- **Reasoning order.** An ignored or narrowed condition in the question stem is `TASK_MISREAD`; judging whether the
  content of an option or claim holds (including hedge words) is `KNOWLEDGE_REASONING`.
- **Secondaries.** A jointly necessary cause that comes earlier in the decision order must be the primary. On a
  `GOLD_ISSUE` pair, an error of the agent that independently breaks an explicit constraint of the question may be
  recorded as an independent secondary.
- **Network by design and by fault.** When the task instruction or the agent's configuration states that there is no
  network, evidence that is only online is `ACCESS_GAP`. When the configuration allowed a service and the connection
  or name resolution failed in the deployment, the code is `INFRA`.

## 6. Notes for specific benchmarks

- **CRAG.** "I don't know" (score 0) when the staged evidence and the agent's reachable sources lack the answer is
  `ACCESS_GAP`, not `ABSTAIN`. A wrong answer given without the evidence is `ACCESS_GAP` with secondary
  `KNOWLEDGE_REASONING`. A false-premise question answered as if the premise held is `TASK_MISREAD`. A literal
  "I don't know" against a reference that is itself "I don't know", or an equivalent answer the judge rejected, is
  `GOLD_ISSUE` (`scorer_surface`).
- **Ranking benchmarks (BRIGHT, STaRK).** Reference item never among the agent's candidates: `RETRIEVAL_MISS` (or
  `ACCESS_GAP` if its index could not contain it); reference item among its candidates but ranked low:
  `SELECTION_ERROR` (unless `ranking_gold_unattainable`).
- **Multiple choice (ELAIPBench, MedAgentsBench, ChemBench, MortarBench).** Per-option verdicts right but the final
  selection differs: `SELECTION_ERROR`. Cardinality misread: `TASK_MISREAD`. Wrong per-option judgement (including
  hedge words): `KNOWLEDGE_REASONING`.
- **SciTab.** "Not enough info" is an answer class: a wrong call of it is `KNOWLEDGE_REASONING` unless
  `gold_needs_outside_info` holds.
- **GISA.** Copying the question's parenthetical descriptions or units into the headers of the answer table is
  `OUTPUT_FORMAT` on both agents.
- **Test of Time.** An answer that adds a unit word to the bare number the task asks for is `OUTPUT_FORMAT`.
- **In-context aggregation with no visible work (OOLONG and similar).** Reread the relevant records. If a reasonable
  per-record labelling reproduces the agent's answer (it turns on borderline records): `KNOWLEDGE_REASONING`; if the
  answer is wrong under every reasonable labelling: `COMPUTATION`. Add the flag `in_context_aggregation`; confidence
  `low` unless a session log exists.
- **Agents that plan subtasks (Biomni-Eval1, ChemBench, MatSciBench).** A subtask can fail whole with the agent's
  model-invocation error when its fixed timeout is shorter than the backbone's response time. If that killed the
  planned route to the decisive evidence and any later fallback also failed to reach it: `INFRA`, with the
  fallback's failure as secondary. If a later subtask did retrieve the evidence and the agent still erred, `INFRA`
  does not apply.

## 7. Annotator protocol

1. **Label blind first.** Decide the primary code from the traces. Only then read any earlier label of the same
   pair as a check; if you change your label after seeing one, say so and why.
2. Earlier labels are shown only for the agent being rated. They are leads, not labels.
3. Cite the files and the line numbers or JSON pointers you opened.

## 8. Record written for each failing pair

```json
{"benchmark": "...", "instance": "...", "agent": "codex|purpose_built", "system": "Codex|<name of the purpose-built agent>",
 "primary": "<CODE>", "secondary": "<CODE>|null", "secondary_kind": "independent|co_cause|null",
 "subtype": "short free text: the GOLD_ISSUE kind and flags such as parallel_branch_correct, in_context_aggregation",
 "rationale": "one or two sentences naming what went wrong and where",
 "evidence": [{"path": "<trace file>", "loc": "line N or #json.pointer", "what": "what this line shows"}],
 "answer_given": "...", "gold": "...", "decisive_evidence_available_to_agent": "yes|no|partial|n/a",
 "read_depth": "full_trace|decisive_parts|record_only", "confidence": "high|medium|low",
 "prior_labels_checked": "which earlier label was read after committing, and whether the label changed"}
```

The released label table keeps the codes of this record (`primary`, `secondary`, `secondary_kind`, the `GOLD_ISSUE`
kind) and none of its text fields.
