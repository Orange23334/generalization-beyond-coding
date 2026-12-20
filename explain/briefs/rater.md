# Rater brief: trace labels

This is the instruction given to each of the two annotators who label a set of tasks from the agents' traces. Facts
that belong to one labelling round (the list of tasks, the folders, the settings of the runs being read) are written
here as placeholders in angle brackets; the rules are the ones the annotators received.

This brief changes no definition. It only says where the codebooks are, which records you are reading, and where to
write. Label the tasks exactly as the existing labels were made, with the same codebooks, the same protocol and the
same output record.

## 1. The tasks

- A **failure** task is one failing agent-instance pair. You label the failing agent, and the other agent is
  context, not the label.
- A **purpose-built-only win** is an instance that only the purpose-built agent answers correctly; on a benchmark
  with continuous scores, the purpose-built agent scores strictly higher. You give one reason code for why it won.
- A **Codex-only win** is an instance that only Codex answers correctly; on a benchmark with continuous scores,
  Codex scores higher by more than 1e-9. You give one reason code.
- On a benchmark with continuous scores, the task gives the margin in both directions, and for a purpose-built-only
  win also a mark that is 1 when the margin is below 0.05.
- An agent fails an instance of a benchmark with continuous scores when its score is below 0.5 (CRAG: truthfulness
  below 1); on a benchmark scored right or wrong, when its score is 0.

## 2. Codebooks: read these, not this brief

- **Failure labels:** `codebook.md`. It defines what counts as a failure, the thirteen codes, the **decision order**
  (the first fitting but-for cause is the primary code), the boundary rules, the notes for specific benchmarks, the
  **annotator protocol** and the **record** you write.
- **Purpose-built-only wins:** `win_reasons.md`, section 2: the codes, the split of the resource code into data and
  tool, the rule for whether Codex attempted the step, and the list of capabilities.
- **Codex-only wins:** `win_reasons.md`, section 3: the codes, their precedence, the derived codes and what Codex
  used.
- **Calibration:** three existing final labels of each kind are provided as examples.

## 3. Protocol

1. **Two raters.** Raters A and B each label every task on their own, and neither sees the other's file.
2. **Annotator protocol of the codebook, as written.** Label blind first: decide from the traces. Only then open the
   packet's block of earlier labels, and use it only as a check. If you change a label after reading an earlier one,
   say so and why in the record.
   - Earlier labels are final labels of the same instance from a previous labelling round. **They may refer to
     another record** of the instance than the one you read; the packet names the record each was made on. They
     are leads, not labels.
   - They are shown for the rated agent only: a Codex failure shows its failure label and the label of the
     purpose-built-only win, if any; a failure of the purpose-built agent shows its failure label and the label of
     the Codex-only win, if any; a win shows the earlier label of the same kind.
3. **Citations.** Cite the real paths and line numbers or JSON pointers that you opened.
4. **Nothing to answer the question yourself.** Make no model call, no benchmark run and no network fetch. A
   disputable-gold label needs the benchmark's own materials (codebook, decision order, step 1). Your own domain
   doubt goes into the record as a note with its evidence.
5. **One label per task.**

## 4. The records you read

Each packet states the setting of both agents on the instance: what the agent was given, whether it had network
access and which tools, and which judge scored the answer. Read it before the
traces: a failure for information that an agent could not reach by design is a different code from a failure of the
deployment.

<Facts of the round: for each benchmark, the setting of the records whose traces are labelled, and where it differs
from the setting of the records the earlier labels were made on.>

## 5. Files

- `<tasks file>`: one record per task. Task ids are `failure:<benchmark>:<instance>:<codex|purpose_built>`,
  `purpose_built_only:<benchmark>:<instance>` and `codex_only:<benchmark>:<instance>`.
- `<packets>/<task id>.json`: one packet per task. It holds:
  - the task, the rated agent, the task instruction and the failure definition;
  - the reference answer and a pointer to it;
  - for Codex: score, answer given, pointer to the answer, the run record, the session log files, the harness log,
    the trajectory summary, the scorer's detail record, the instruction the run saw, and the verdict;
  - for the purpose-built agent: score, answer given, pointer to the answer, an excerpt of its report, the run
    record, pointers into its trace and logs, and the verdict;
  - the setting of both agents;
  - the earlier labels.

## 6. Output: one JSON line per task

Write `<ratings>/<chunk>.<A|B>.jsonl`, one line per task in task order. Every line carries `task_id` and `kind`,
plus the fields of its kind. A script checks every line: all fields present, codes from the code sets.

**Failure:** the record of `codebook.md`, section 8, with `task_id` and `kind` added.

**Purpose-built-only win:**

```json
{"task_id": "purpose_built_only:<benchmark>:<instance>", "kind": "purpose_built_only", "benchmark": "...", "instance": "...",
 "codex_score": 0, "purpose_built_score": 1, "margin": "<purpose-built minus Codex, or 1.0 on a right-or-wrong benchmark>",
 "margin_below_threshold": 0,
 "code_unsplit": "R-REACH|W-STEP|V-READ|I-ARTIFACT|G-GOLD", "subtype": "short free text",
 "source": "rater A|B, blind", "evidence_anchor": "path:line or #pointer: what it shows",
 "codex_attempted_step": "0|1 for W-STEP, else empty",
 "code": "R-DATA|R-TOOL|W-STEP|V-READ|I-ARTIFACT|G-GOLD",
 "capability": "one capability of the list in win_reasons.md, or a new one defined in the rationale, when the code is R-DATA, R-TOOL or W-STEP; else empty",
 "rationale": "one or two sentences"}
```

**Codex-only win:**

```json
{"task_id": "codex_only:<benchmark>:<instance>", "kind": "codex_only", "benchmark": "...", "purpose_built_agent": "...", "instance": "...",
 "code_detail": "G-GOLD|P-INFRA/DELIVERY|P-BUDGET/TOOL|P-STAGE-LOSS|P-DROPPED-CANDIDATE|C-COMPUTE|C-WHOLE-INPUT|C-ACCESS|V-READ",
 "subtype": "short free text", "codex_used": "compute|whole_input|code_retrieval|web|data_access|none|unknown",
 "confidence": "high|medium|low", "margin": "<Codex minus purpose-built on a benchmark with continuous scores, else empty>",
 "purpose_built_failure_kind": "<what kind of failure the purpose-built agent's own run shows>",
 "source": "rater A|B, blind", "evidence_anchor": "...", "note": "...",
 "code": "P-DROP|P-BRANCH for P-DROPPED-CANDIDATE, C-ANY for C-*, else the code_detail", "code_strict": "..."}
```

## 7. After rating

A third annotator reads the traces of every disagreement and rules on it (`adjudicator.md`). A script then writes
the final labels and computes the agreement of the two raters before adjudication (Cohen's kappa). The final labels
replace the labels of the same tasks in the label tables, and the aggregation is run again.
