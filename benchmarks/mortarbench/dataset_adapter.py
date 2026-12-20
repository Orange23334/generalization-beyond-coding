r"""Row loader for MortarBench: mortgage underwriting questions over a synthetic bank
statement (Plaid JSON) plus a synthetic loan application (ULAD/MISMO XML).

NOTE 1. THE RELEASED SET IS 90 QUESTIONS OVER 9 LOAN FILES, NOT THE PAPER'S 188.
The MortarBench paper's Table 1 reports 188 test cases from 47 unique questions. That set is not
in the release. What the authors published is the seed corpus the 188 were mutated out of:

    data/benchmark_dataset_metadata.json   -> 90 question rows, 90 unique question_ids
    data/benchmark_dataset_test_cases.jsonl-> 9 loan files (test_case_number 1-7, 9, 10;
                                              there is no test case 8)
    data/questions_unique_generated.csv    -> 47 unique questions (the paper's 47)

The 188 are produced at run time by `generate_test_cases.py`, whose defaults are
`--questions data/questions_unique_generated.csv` and `--cases_per_question 2`, and whose loop is
`len(df) * cases_per_question * 2 polarities` (generate_test_cases.py:1229-1232) = 47 * 2 * 2 =
188. It writes to `generated_data/<dataset_path>/test_cases/`, which the repository ignores, and
`eval.py::load_dataset` (eval.py:403-409) reads only from that generated directory. So the 188
the paper scores can be regenerated in kind but were never published, and nothing in the authors'
evaluation path reads the released corpus: `--metadata_path` and `--test_cases_path` are paths
that `preprocess_data()` (eval.py:308-390) writes, and that function is never called. A run of
the upstream agents over the released 90 therefore needs a loader that builds a
load_dataset-shaped frame from the two released files (see `sota_agents/crit/`); this module is
the loader for the coding agent's tasks.

The 188 are also not byte-reproducible from the seed. `generate_test_cases.py --seed` calls
`random.seed(...)`, but the profile generator draws outside that stream: `PlaidGenerator.__init__`
sets `self.dataset_id = str(uuid.uuid4())[:8]` (dataset_generator.py:165) and
`self.base_date = datetime.date.today()` (dataset_generator.py:167), and transaction ids are
`f"plaid-{dataset_id}-{counter:05d}"` (dataset_generator.py:175). Every regeneration invents new
transaction ids and re-dates every statement, so a regenerated 188 is a fresh draw from the same
generator. This benchmark folder therefore runs the released 90, the only MortarBench questions
with gold labels that exist as data, and the paper's scores over 188 are a reference in a
different frame.

NOTE 2. THE PAPER'S TYPE PERCENTAGES ARE OVER THE 47 QUESTIONS, NOT THE 188 CASES.
Counting data/questions_unique_generated.csv (47 rows, column `answer_type`):

    id_list          27 / 47 = 57.45%   (paper: 57.4%)
    boolean          14 / 47 = 29.79%   (paper: 29.8%)
    id_list_account   5 / 47 = 10.64%   (paper: 10.6%)
    dollar_amount     1 / 47 =  2.13%   (named in the paper's prose, absent from its Table 1)

The released 90 have a different mix and carry no dollar_amount row:

    txn_id_list      57 / 90 = 63.33%
    boolean          26 / 90 = 28.89%
    account_id_list   7 / 90 =  7.78%

NOTE 3. TWO BANK STATEMENTS.
Upstream's `agents.py` has a `bank_statement_b` field, fed only by the generated path:
`load_dataset` reads `metadata["bank_statement_b_path"]` and passes a separate dict
(eval.py:437-444). The released statements have no such field. There, borrowers with two
institutions are expressed inside the single `bank_statement` payload as
`{"plaid_files": [payload_a, payload_b]}` (test cases 4 and 9, two payloads each).
`render_document()` below detects that shape and renders it through upstream's two-statement
prompt layout.

NOTE 4. GRADING IS TWO-STAGE.
MortarBench does not ask the answering model for ids. `prompts.model_answer_instruction` tells the
model, for list questions, to describe the relevant transactions in text and not to output
transaction ids (prompts.py:64,66). A second, separate model call then converts that prose to a
JSON id list under `prompts.cleaning_answer_instruction` (prompts.py:70-75), and only that JSON
reaches the grader. For that call eval.py builds a flattened id -> description transaction table
and an account summary (eval.py:644-645) and passes them in (eval.py:722-728), so the cleaning
model is shown an id table the answering model is not; the character counts at the bottom of this
file cover the prompt documents only.

The grader has four separate branches (eval.py:915-1002):
  * txn_id_list / account_id_list (eval.py:933-989): regular expression, json.loads, lowercase,
    last-4 truncation for accounts, set equality; a gold answer of "none", "[]" or "" is the
    empty set, but only when it parses to exactly one token (eval.py:966).
  * boolean (eval.py:917-932): gold mapped through {yes,true,1}/{no,false,0} and compared with
    `predicted.strip().strip(".").strip().lower()` by string equality, with no list parsing.
    That is 26 of the released 90 rows.
  * dollar_amount (eval.py:990-1000): `abs(pred-gt) <= 0.01` after
    agents.normalize_dollar_answer, with a graded F1.

Both agents of the paper get the extraction stage (see generator.py and run_policy.json,
`extraction_stage`). This module therefore passes the gold answer on as the raw released string
and records `answer_type`; it does not normalise, because normalisation is the grader's job.

PROVENANCE. The two released files are pinned by their git blob SHA-1, a content hash that can be
verified offline (`git hash-object` on a local copy reproduces it):

    data/benchmark_dataset_metadata.json    d9d7510dd2489a147f900693e7dfea3a7ec9ba38  28,016 B
    data/benchmark_dataset_test_cases.jsonl 187f595d08e8adfe2d4b7ffc477f79f542d66ceb 410,065 B

They are read from github.com/mtoles/MortarBench (commit
4e6c9a227f296dd5c1505f424789cd35bbe98058 carries exactly these blobs). The Hugging Face mirror
`ManavMunjal/MortarBench` at ab3421d6b1a9f0cedbb9f98d34a4e1eb4473532f ships the same 90 rows
pre-joined as `data/questions.jsonl`; its payloads parse equal to the GitHub pair for all 9 loan
files (bank_statement is a JSON string there and a nested object on GitHub).

NETWORK. The two files are fetched when an instance is first materialized and cached under
`$COMPARE_WORK/datasets/mortarbench/`. The task itself needs no network: the corpus is synthetic
and self-contained.
"""
from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from pathlib import Path
from typing import Any

from compare.paths import DATASETS

GH_OWNER_REPO = "mtoles/MortarBench"
GH_BRANCH = "main"
GH_TREE_SHA = "4e6c9a227f296dd5c1505f424789cd35bbe98058"          # unused; equals GH_COMMIT_SHA
# The commit of the repository whose tree carries the two blobs below. The files are downloaded
# from GH_BRANCH and accepted only if their git blob hashes are those of this commit.
GH_COMMIT_SHA = "4e6c9a227f296dd5c1505f424789cd35bbe98058"
RAW_BASE = f"https://raw.githubusercontent.com/{GH_OWNER_REPO}/{GH_BRANCH}/"

# (published path, git blob sha-1, byte size)
METADATA_FILE = "data/benchmark_dataset_metadata.json"
METADATA_BLOB = "d9d7510dd2489a147f900693e7dfea3a7ec9ba38"
METADATA_BYTES = 28016
TESTCASE_FILE = "data/benchmark_dataset_test_cases.jsonl"
TESTCASE_BLOB = "187f595d08e8adfe2d4b7ffc477f79f542d66ceb"
TESTCASE_BYTES = 410065

# Mirror, not read by this module. The md5 is that of one observed download of the file; it is
# recorded for reference and is not checked anywhere.
HF_REPO = "ManavMunjal/MortarBench"
HF_REVISION = "ab3421d6b1a9f0cedbb9f98d34a4e1eb4473532f"
HF_QUESTIONS_FILE = "data/questions.jsonl"
HF_QUESTIONS_MD5_OBSERVED = "5365ca15e7dcd47e793cc3688b195a42"   # 4,303,842 B

PAPER = "arXiv:2606.19416v3"

DEFAULT_SPLIT = "test"          # the HF split name; the release has no train/dev
N_INSTANCES = 90                # released question rows -- see NOTE 1
N_LOAN_FILES = 9
N_UNIQUE_QUESTIONS_PAPER = 47   # data/questions_unique_generated.csv, the mutation seed
N_TEST_CASES_PAPER = 188        # 47 x 2 profile pairs x 2 polarities; not released

# Answer types the grader knows (eval.is_correct). `dollar_amount` exists in the 47-question
# seed CSV but appears in none of the released 90; it is listed so a future universe that
# includes it does not silently fall through.
ANSWER_TYPES = ("boolean", "txn_id_list", "account_id_list", "dollar_amount")

# Everything the agent must not see. `answer`/`answer_type` are gold; `pii` is annotator
# metadata about the question, harmless but still annotation, so it rides in gold too.
GOLD_KEYS = ("answer", "answer_type", "pii")

# How the statement dict is stringified into the prompt.
#
# "json" is the setting that matches upstream's bytes. Upstream does not hand `build_prompt` a
# live Python dict: eval.py round-trips the statement and then serialises it --
#     bank_statement_obj_to_use = json.loads(json.dumps(plaid_bank_statement_obj))   # eval.py:655
#     bank_statement           = json.dumps(bank_statement_obj_to_use, indent=2)     # eval.py:657
# and bank_statement_b likewise at eval.py:658-662. So build_prompt's f-string interpolates an
# indent=2 JSON string and never a Python repr.
#
# "python_repr" is kept only so that the size table at the bottom of this file can be reproduced.
# It diverges from upstream (single quotes, True/False) and must not be used for a run.
STATEMENT_RENDER = "json"

_CACHE: list[dict[str, Any]] | None = None


# --------------------------------------------------------------------------- fetch + verify

def _cache_dir() -> Path:
    return DATASETS / "mortarbench"


def _git_blob_sha1(raw: bytes) -> str:
    """Git's own object hash: sha1(b"blob <len>\\0" + content). Lets us verify a downloaded
    file against the SHA the repository tree already publishes, with no second source."""
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def _fetch(rel_path: str, blob_sha: str, nbytes: int) -> bytes:
    p = _cache_dir() / rel_path
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        with urllib.request.urlopen(RAW_BASE + rel_path, timeout=900) as r:
            tmp.write_bytes(r.read())
        tmp.replace(p)
    raw = p.read_bytes()
    got = _git_blob_sha1(raw)
    if got != blob_sha:
        raise RuntimeError(
            f"{p} hashes to git blob {got} ({len(raw)} bytes); this build was measured on "
            f"{blob_sha} ({nbytes} bytes) from {RAW_BASE + rel_path}. "
            f"Delete the cache and re-materialize.")
    return raw


def _rows() -> list[dict[str, Any]]:
    """The 90 released question rows, each joined to its loan file's two documents.

    The join is metadata.question_id -> metadata.test_case_number -> test_cases.jsonl, which
    is the same join eval.preprocess_data wrote the two files apart on (eval.py:308-390).
    Released order is preserved and IS the global_index, so an index means the same row on
    every machine.
    """
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    meta = json.loads(_fetch(METADATA_FILE, METADATA_BLOB, METADATA_BYTES).decode("utf-8"))
    cases_raw = _fetch(TESTCASE_FILE, TESTCASE_BLOB, TESTCASE_BYTES).decode("utf-8")
    cases: dict[int, dict[str, Any]] = {}
    for line in cases_raw.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cases[int(rec["test_case_number"])] = rec

    if len(meta) != N_INSTANCES:
        raise RuntimeError(f"expected {N_INSTANCES} MortarBench question rows, got {len(meta)}")
    if len({r["question_id"] for r in meta}) != N_INSTANCES:
        raise RuntimeError("question_id is not unique across the released rows")
    if len(cases) != N_LOAN_FILES:
        raise RuntimeError(f"expected {N_LOAN_FILES} loan files, got {len(cases)}")

    joined: list[dict[str, Any]] = []
    for r in meta:
        tc = int(r["test_case_number"])
        if tc not in cases:
            raise RuntimeError(f"question {r['question_id']} points at missing test case {tc}")
        case = cases[tc]
        if r["answer_type"] not in ANSWER_TYPES:
            raise RuntimeError(f"question {r['question_id']}: unknown answer_type {r['answer_type']!r}")
        joined.append({**r, "bank_statement": _as_obj(case["bank_statement"]), "ulad_du": case["ulad_du"]})
    _CACHE = joined
    return _CACHE


def _as_obj(statement: Any) -> dict[str, Any]:
    """GitHub stores bank_statement as a nested object; the HF mirror stores the same payload
    as a JSON string. Accept either so a mirror swap does not change instance bytes."""
    if isinstance(statement, str):
        return json.loads(statement)
    return statement


# --------------------------------------------------------------------------- rendering

def split_statements(statement: dict[str, Any]) -> list[dict[str, Any]]:
    """One payload per financial institution.

    Seven of the nine loan files are a single flat payload (`override_accounts` at top level).
    Test cases 4 and 9 bundle two payloads under `plaid_files` because those borrowers bank at
    two institutions -- this is the released form of what the generated path calls
    `bank_statement_b` (NOTE 3). Both carry exactly 2 payloads, with 3 accounts and 1 account
    respectively.
    """
    if isinstance(statement, dict) and "plaid_files" in statement:
        return [p for p in statement["plaid_files"]]
    return [statement]


def _stringify(payload: dict[str, Any]) -> str:
    if STATEMENT_RENDER == "python_repr":
        return repr(payload)
    return json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False)


def render_document(record: dict[str, Any]) -> str:
    """The two source documents as one continuous text, in upstream's own prompt layout.

    `prompts.build_prompt` (prompts.py:42-60) joins its parts with a blank line and labels the
    statement "Bank Statement:" when there is one and "Bank Statement 1:"/"Bank Statement 2:"
    when there are two, then "ULAD DU:". Those labels and that order are reproduced here. The
    question and the answer-format instruction are not part of this string.

    What this does not give: comparability with the runs behind the paper's Table 2. Those ran on
    generated cases, whose payloads are shaped differently from the released ones.
      * The released statement is `{override_accounts, seed}`, with transaction keys
        date_transacted / date_posted / amount / description / currency / transaction_id.
      * The generated statement is dataset_generator.py:585-600 = seed / statement_type /
        override_accounts / SearchParams / Transactions / BankStatementAccounts / BankStatements /
        AggregateFigures, and `strip_tags` (eval.py:392-400) pops only `override_accounts`,
        leaving Transactions / BankStatements as the prompt's transaction view.
      * The generated ULAD is JSON (eval.py:427; generate_test_cases.py:636) while the released
        `ulad_du` is MISMO XML.

    This is also why `_assert_gold_free` keeps `override_accounts`: on a released statement that
    block is the only account container there is, so stripping it would reduce a
    13,244-character statement to 44 characters.
    """
    payloads = split_statements(record["bank_statement"])
    out: list[str] = []
    if len(payloads) == 1:
        out.append(f"Bank Statement: {_stringify(payloads[0])}")
    else:
        for i, payload in enumerate(payloads, start=1):
            out.append(f"Bank Statement {i}: {_stringify(payload)}")
    out.append(f"ULAD DU: {record['ulad_du']}")
    return "\n\n".join(out)


def _assert_gold_free(document: dict[str, Any], index: int) -> None:
    """Re-check the split on every instance rather than trusting the code above it.

    Two hazards. (a) The gold keys: `answer`, `answer_type`, `pii`. (b) One specific to
    MortarBench: `eval.strip_tags` drops `override_accounts` from generated statements because
    the generator leaves `tag`/`tags` ground-truth labels on transactions there
    (eval.py:392-401). In the released statements `override_accounts` is where the transactions
    are, and it carries no tag keys in any of the 9 loan files, so stripping it would delete the
    document. It is therefore kept, and the absence of the labels is asserted instead.
    """
    blob = json.dumps(document, sort_keys=True, default=str)
    for key in GOLD_KEYS:
        if f'"{key}"' in blob:
            raise RuntimeError(f"instance {index}: gold key {key!r} reached the agent-visible document")
    for leak in ('"tag"', '"tags"'):
        if leak in blob:
            raise RuntimeError(
                f"instance {index}: generator label {leak} reached the document; the released "
                f"corpus has none, so this is a regenerated or mutated source -- strip it")


# --------------------------------------------------------------------------- loader interface

def n_instances(split: str = DEFAULT_SPLIT) -> int:
    return N_INSTANCES


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if not 0 <= index < N_INSTANCES:
        raise IndexError(f"index {index} out of range; MortarBench holds {N_INSTANCES} released items")
    row = _rows()[index]
    uid = str(row["question_id"])          # "<test_case>-<n>", e.g. "6-9"; unique across the 90

    document = {
        "question_id": uid,
        "loan_id": str(row["loan_id"]),
        "test_case_number": int(row["test_case_number"]),
        "question": str(row["question"]),
        "bank_statement": row["bank_statement"],
        "ulad_du": str(row["ulad_du"]),
    }
    _assert_gold_free(document, index)

    inst = {
        "global_index": index,
        "split": split,
        "uid": uid,
        "question": document["question"],
        "document": document,
        "document_text": render_document(row),
        "instance_result": {
            "answer": str(row["answer"]),          # raw released gold answer; see NOTE 4
            "answer_type": str(row["answer_type"]),
            "pii": bool(row["pii"]),
            # `arm` is the emitter's stratification key: it refuses a prefix that would drop an
            # entire arm. MortarBench's released 90 divide into 57 txn_id_list, 26 boolean and
            # 7 account_id_list. This lives in gold, never in the document, because the answer
            # type tells the agent the shape of the answer.
            "arm": str(row["answer_type"]),
            "uid": uid,
            "upstream": {
                "dataset": f"github:{GH_OWNER_REPO}@{GH_BRANCH}",
                "files": [METADATA_FILE, TESTCASE_FILE],
                "blobs": [METADATA_BLOB, TESTCASE_BLOB],
                "mirror": f"hf:{HF_REPO}@{HF_REVISION}/{HF_QUESTIONS_FILE}",
                "split": DEFAULT_SPLIT,
                "index": index,
                "paper": PAPER,
                # Pinned to a revision: the scorer is a function in a file at a commit.
                "official_scorer": f"{GH_OWNER_REPO}@{GH_COMMIT_SHA}:eval.py::is_correct",
            },
        },
    }
    json.dumps(inst, sort_keys=True, default=str)
    return inst


# --------------------------------------------------------------------------- the draw

def arm_counts(split: str = DEFAULT_SPLIT) -> dict[str, int]:
    """Released rows per answer type. Measured, not taken from the paper -- see NOTE 2."""
    counts: dict[str, int] = {}
    for row in _rows():
        counts[row["answer_type"]] = counts.get(row["answer_type"], 0) + 1
    return dict(sorted(counts.items()))


def stratified_probe(k: int = 10, seed: int = 20260919, split: str = DEFAULT_SPLIT) -> list[int]:
    """A reproducible, proportionally stratified probe of k instances.

    The paper's row uses all 90 released questions; this function is for a small trial run
    before a full one (for example to measure cost), and it is seeded so that the trial can be
    repeated.

    Sampling is uniform at random within each stratum. Strata are the answer types, read off the
    data. Sizes are proportional with largest-remainder rounding, so the allocation sums to
    exactly k. Determinism: strata are visited in sorted name order, each stratum's pool is
    sorted by global_index, and a single random.Random(seed) is consumed across them, so the draw
    depends only on (k, seed, the released file).

    A stratum smaller than its allocation is taken whole; the shortfall is redistributed to the
    remaining strata in the same largest-remainder order.

    k must be at least 7 to cover all three answer types. Proportional allocation over
    57 / 26 / 7 gives account_id_list an exact share of 7k/90, which does not round up to 1 until
    k = 7, so every k <= 6 draws no account row (stratified_probe(3) returns 2 txn_id_list rows
    and 1 boolean row). The account branch of the scorer (its last-4 truncation) is exercised
    only by that type.
    """
    if not 1 <= k <= N_INSTANCES:
        raise ValueError(f"k must be in 1..{N_INSTANCES}, got {k}")

    strata: dict[str, list[int]] = {}
    for i, row in enumerate(_rows()):
        strata.setdefault(row["answer_type"], []).append(i)
    names = sorted(strata)

    exact = {s: len(strata[s]) * k / N_INSTANCES for s in names}
    alloc = {s: int(exact[s]) for s in names}
    # largest remainder, ties broken by stratum name so the result never depends on dict order
    order = sorted(names, key=lambda s: (-(exact[s] - int(exact[s])), s))
    for s in order[: k - sum(alloc.values())]:
        alloc[s] += 1
    # a stratum cannot give more than it has; push the remainder to the next-in-line strata
    for s in names:
        if alloc[s] > len(strata[s]):
            spill = alloc[s] - len(strata[s])
            alloc[s] = len(strata[s])
            for t in order:
                if spill and t != s and alloc[t] < len(strata[t]):
                    take = min(spill, len(strata[t]) - alloc[t])
                    alloc[t] += take
                    spill -= take

    rng = random.Random(seed)
    picked: list[int] = []
    for s in names:
        picked.extend(rng.sample(sorted(strata[s]), alloc[s]))
    return sorted(picked)


# What stratified_probe(k=10, seed=20260919) draws from the released 90.
# Strata: account_id_list 7, boolean 26, txn_id_list 57.
# Proportional exact: 0.7778 / 2.8889 / 6.3333 -> largest remainder -> 1 / 3 / 6 = 10.
#
#   global_index  uid    loan file   answer type
#   11            2-2    tc 2        boolean
#   12            2-3    tc 2        txn_id_list
#   44            5-6    tc 5        boolean
#   51            9-4    tc 9        account_id_list
#   65            7-7    tc 7        txn_id_list
#   74            6-5    tc 6        txn_id_list
#   76            6-7    tc 6        txn_id_list
#   78            6-9    tc 6        txn_id_list
#   81            10-1   tc 10       txn_id_list
#   88            10-8   tc 10       boolean
#
#   -> [11, 12, 44, 51, 65, 74, 76, 78, 81, 88]
#
# It touches 6 of the 9 loan files (2, 5, 6, 7, 9, 10), including test case 9, one of the two
# multi-institution `plaid_files` cases, and two rows whose gold answer is "none".
#
# Size of a row, in characters.
#
# (a) Released source, per question row, over all 90 rows:
#       bank_statement (compact released JSON)   min   8,358  median 12,398  max 16,204
#       ulad_du (MISMO XML)                      min  20,555  median 30,435  max 45,285
#       the two together                         min  28,913  median 42,332  max 61,489
#
# (b) `document_text` as this module renders it, per question row, over all 90:
#       STATEMENT_RENDER="json"        min 32,154  median 47,375  max 68,395  mean 50,782
#       STATEMENT_RENDER="python_repr" min 28,940  median 42,359  max 61,517  mean 45,289
#     The whole difference is the pretty-printing. Summed over all 90 rows: 4,570,450 characters
#     of document in "json", 4,076,060 in "python_repr".
#
# (c) Per loan file, "json" rendering. Only nine distinct document pairs serve all 90 rows:
#       tc  1: 41,360   tc  2: 51,530   tc  3: 32,154   tc  4: 59,773   tc  5: 44,337
#       tc  6: 46,250   tc  7: 60,721   tc  9: 68,395   tc 10: 47,375
#     Rows per loan file: tc 6, 7 and 9 carry 11 questions each; 1, 2 and 4 carry 10; 3, 5 and
#     10 carry 9. `load_instance` preserves the released order, in which question_ids are
#     grouped by test case.


def _selfcheck() -> None:
    """Print the counts and sizes this file documents, recomputed from the released bytes."""
    import statistics

    rows = _rows()
    print(f"released rows            : {len(rows)}")
    print(f"unique question_ids      : {len({r['question_id'] for r in rows})}")
    print(f"loan files               : {len({r['test_case_number'] for r in rows})} "
          f"{sorted({r['test_case_number'] for r in rows})}")
    counts = arm_counts()
    for name, n in counts.items():
        print(f"  arm {name:<16}: {n:>3}  ({100.0 * n / len(rows):.2f}%)")
    print(f"paper's seed corpus      : {N_UNIQUE_QUESTIONS_PAPER} unique questions -> "
          f"{N_TEST_CASES_PAPER} mutated cases, NOT released (NOTE 1)")

    lens = sorted(len(load_instance(i)["document_text"]) for i in range(len(rows)))
    print(f"document_text chars      : min {lens[0]:,}  median {int(statistics.median(lens)):,}  "
          f"max {lens[-1]:,}  mean {int(statistics.mean(lens)):,}  "
          f"(STATEMENT_RENDER={STATEMENT_RENDER!r})")

    draw = stratified_probe()
    print(f"probe k=10 seed=20260919 : {draw}")
    for i in draw:
        inst = load_instance(i)
        print(f"   idx {i:>2}  uid {inst['uid']:>5}  tc {inst['document']['test_case_number']:>2}  "
              f"{inst['instance_result']['arm']:<16} gold {inst['instance_result']['answer']!r}")


if __name__ == "__main__":
    _selfcheck()
