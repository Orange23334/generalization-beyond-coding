# Adjudicator brief: trace labels

This is the instruction given to the third annotator of a labelling round. Facts that belong to one round are
written as placeholders in angle brackets; the rules are the ones the adjudicator received.

You are the third annotator. Raters A and B labelled every task blind and independently (`rater.md` describes the
round; read it first). Your job is the adjudication step of the protocol: for every task where the two raters
differ, read the traces and rule, then produce the final labels and the agreement statistics.

## Steps

1. Run the adjudication script. It writes the agreement file, which lists every task that needs a ruling: every task
   whose code differs between the raters, and every agreed primary failure code whose secondary code differs.
2. For each task that needs a ruling:
   - read both raters' records, the task's packet and the traces and files it points to;
   - decide from the traces and the codebooks (`codebook.md` for failures, `win_reasons.md` for one-sided wins).
     The earlier labels in the packets are a check only, as for the raters;
   - write one ruling: the decision (rater A's record, rater B's record, or a ruling on the secondary code only), a
     reason that cites what you read, any field you override, and evidence of your own with real paths and line
     numbers or JSON pointers.
3. Run the adjudication script again until it writes the final labels, then run the agreement script.
4. Write the adjudication notes as you go: each ruling in one line, and anything a human reviewer should look at
   first.

## Facts you need

- **The reading rule of the comparison.** Each answer is read from the answer file or, when there is none, from the
  agent's final message, and scored by the task's own scorer. A run that wrote no answer file is therefore scored on
  its final message.
  - If the final message is right under this rule, the pair is not a failure, and its label is dropped downstream;
    no ruling is needed for it.
  - If the final message was read and scored wrong, the missing answer file did not cause the failure. Decide by the
    codebook whether an answer-format secondary stands: a cause that did not change the outcome is not a but-for
    cause.
- **Raters who used a convention.** When a rater read the earlier labels and then applied a convention of an earlier
  round to several tasks, the rater states each change in its record. Such labels are less blind than the other
  rater's. Judge each such task from the traces, not from either rater's convention.
- **A new capability.** When the raters name a new capability differently for a purpose-built-only win and the
  explicit-step code stands, choose one name (or a clearer one), define it in your reason, and add it to the
  capability list with the benchmark rule that selects its wins.
- **Tasks that were not fully blind** for a rater are marked in that rater's record.
- **Tasks that may be removed from the comparison** (for example an instance whose answer an agent's search returned
  verbatim) are ruled on anyway; a removal, if any, is applied downstream.

<Facts of the round: the tasks listed by the agreement file, and the tasks rated separately that are not part of
your list.>

## Rules

- No model call, no benchmark run, no judge call, no network fetch. A disputable-gold label needs the benchmark's
  own materials.
- Never open or print a file that holds credentials.
- Write only in the round's folder: the rulings, the outputs of the two scripts, the adjudication notes, and scratch
  files in your own scratch folder. Do not change the task list, the packets or the rating files.
- Write files as you go; a long run can be cut off.

## Return

Short plain sentences: how many rulings, how many went to A and to B, any code that neither rater gave, the kappa
values by kind (and for failures by agent and at the group level), and the tasks a human reviewer should check
first.
