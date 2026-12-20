#!/usr/bin/env python3
"""Stage MortarBench's released 90 instances into the directory layout `eval.py::load_dataset` reads.

    mortarbench_load_released.py [--dataset released90] [--clone DIR] [--force] [--check]

`eval.py:1349-1353` reads only `generated_data/<dataset_path>/test_cases/`, which upstream ignores
in git and does not ship. The two files that do ship (`data/benchmark_dataset_metadata.json`, 90
question rows, and `data/benchmark_dataset_test_cases.jsonl`, 9 loan files) cannot be reached from
the released harness (`--metadata_path` / `--test_cases_path` are output paths of a function that
has no call site). This script is the bridge, and it is the only thing that writes the agent's input.

It writes, and writes nowhere else:

    <clone>/generated_data/<dataset>/test_cases/questions.csv          90 rows, released order
    <clone>/generated_data/<dataset>/test_cases/test_case_00NN/        NN = 1..90, one per question
        bank_statement.json    the released statement, in the `plaid_files` shape (see below)
        ulad.json              the released ULAD, a JSON string (the released ULAD is MISMO XML)
        metadata.json          ground_truth_answer + rephrased_question + the released pii flag
    <clone>/generated_data/<dataset>/test_cases/_loader_manifest.json  what was written, and from what

Every instance comes through `benchmarks/mortarbench/dataset_adapter.py`, so (a) the two released
files are verified against their git blob hashes before a byte is written, (b) the adapter's
gold-free assertion runs on every one of the 90 documents, and (c) row i of `questions.csv` is
`load_instance(i)` by construction, which is what makes `--row_indexes i` mean the instance the
benchmark means. `run.sh` re-checks that independently (`check_alignment.py`).

The statement shape
-------------------
`load_dataset` calls `strip_tags` on every loaded statement unless `--include_tags`
(`eval.py:423-425`, default False). `strip_tags` (`eval.py:392-401`) pops the top-level key
`override_accounts`; its docstring says that block is generator-only and carries tag labels. That
is true of the authors' generated statements, whose transaction view survives in other keys. It is
false of the released corpus, where `override_accounts` is the document: 7 of the 9 loan files
carry the keys `('override_accounts', 'seed')` and 2 carry `('plaid_files',)`, and there is no
`tag`/`tags` key anywhere. A loader that wrote the released `bank_statement` field verbatim would
hand the agent a document that `strip_tags` reduces to the `seed` key alone (test case 1: 19,230
characters down to 48).

The failure is silent for three reasons that hold together:
  * the repair path at `eval.py:628-634` (`if not plaid_bank_statement_obj: ...`) never fires,
    because the leftover `seed` key makes the dict truthy;
  * the extraction stage is blinded by the same object: `flatten_plaid_transactions` and
    `extract_plaid_accounts` (`eval.py:639-645`) both return `[]`, so the cleaning call gets an empty
    reference table and cannot produce a single `plaid-` id;
  * an agent blinded this way still returns a number, because rows whose gold is `none` or `yes`
    survive, and that number can sit above the benchmark's constant-answer floor.

Therefore each released payload is written wrapped as `{"plaid_files": [payload]}`. `strip_tags`
pops only the top-level `override_accounts`, so the block survives inside the list, and
`iter_plaid_accounts` (`eval.py:189-199`) reads the `plaid_files` shape natively: both the prompt
and the extraction table come out whole. Two of the nine released loan files (test cases 4 and 9)
already use that shape, so this normalises the other seven to a shape upstream itself ships; for
those two the written bytes are the released bytes.

Two alternatives are not used:
  * `--include_tags` keeps `override_accounts` and leaks nothing, but `prompts.py:51-52` then appends
    `TAG_TRUST_NOTE` to every prompt of the agent ("These tags should be considered perfectly
    complete and accurate ..."), an instruction the coding agent does not get and that is false of
    data without tags.
  * Omitting `bank_statement.json` makes `eval.py:628` load `data/Test Case N Docs/plaid_with_ids.json`
    from disk. Eight of the nine files equal the released payload; test case 2 does not (same 68
    transactions, ids, amounts and dates, different descriptions), so that route changes the
    document on 10 of the 90 rows.

What the wrapped shape costs: on the seven flat loan files the agent's rendered statement carries
one extra JSON nesting level relative to the coding agent's task, whose document is
`json.dumps(payload, indent=2)` under a "Bank Statement:" label. Same keys, values, transaction ids
and order. On test cases 4 and 9 only the labelling differs (upstream renders one "Bank Statement:"
holding both payloads; the coding agent's task renders "Bank Statement 1:" / "Bank Statement 2:").

A second, smaller difference on the same axis cannot be avoided without patching `eval.py`:
`load_dataset` reads `ulad.json` with `json.dumps(json.load(f), indent=2)` (`eval.py:426-427`), and
the released `ulad_du` is a MISMO XML string, not a JSON object. The agent therefore sees the XML
as a JSON string literal (same characters, quoted, with `\n` escapes) where the coding agent sees
the raw XML.

Two things `load_dataset` does to these columns
-----------------------------------------------
1. `"pii": False` is hard-coded at `eval.py:465`, whatever `questions.csv` says. The flag is written
   into `questions.csv` and `metadata.json` anyway (the scorer reads the released flag from the
   dataset adapter), so upstream's own "Final F1 Accuracy" keeps all 90 rows in its denominator
   instead of dropping the 7 pii rows (`eval.py:743-744`). The reported score comes from
   `benchmarks/mortarbench/evaluator.py`, which reports both denominators.
2. `question_col` cannot change the prompt here. The released rows carry one question text, so
   `question` and `rephrased_question` are written identical; `run.sh` passes
   `--question_col rephrased_question` (eval.py's default) so the run says which column was used.

Idempotent: it stages into a temporary directory under `generated_data/` and swaps it in, so a
second run produces byte-identical output and never leaves a half-written tree. It refuses to
replace a `<dataset>` directory it did not write (no `_loader_manifest.json`) unless `--force`.
It writes nothing outside `<clone>/generated_data/`, which upstream ignores in git, so the pinned
clone stays clean.

Offline: `urllib.request.urlopen` is disabled before the adapter is imported. The two released
files must already be in the benchmark's source cache (materialize the benchmark once); if they
are not, this refuses instead of reaching the network.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))                       # the repository root, for `compare`
from compare.paths import AGENTS, benchmark_dir                # noqa: E402

SPEC = benchmark_dir("mortarbench")
DEFAULT_CLONE = Path(os.environ.get("AGENT_DIR", str(AGENTS / "crit")))

# The columns `eval.py::load_dataset` reads out of questions.csv, each with the line that reads it.
#   revised_answer      eval.py:430   gt fallback (metadata.json's ground_truth_answer wins)
#   answer_type         eval.py:447   mapped through id_list/id_list_account at :449-453
#   rephrased_question  eval.py:456   the --question_col default; also :461's fallback
#   question            eval.py:456   the other legal --question_col
#   test_case_number    eval.py:469   int(); NaN falls back to the row number
# question_id / answer / pii / loan_id are NOT read by load_dataset. They are written because
# check_alignment.py joins on question_id (the RELEASED uid, "<test_case>-<n>"), and because
# a staged corpus that cannot be read back by hand is not reviewable.
COLUMNS = ("question_id", "test_case_number", "loan_id", "question", "rephrased_question",
           "answer", "revised_answer", "answer_type", "pii")

MANIFEST = "_loader_manifest.json"


def _no_network(*_a, **_k):
    raise RuntimeError(
        "mortarbench_load_released.py must read the staged source cache, never the network; "
        "materialize the benchmark once (with network access) so its source cache is populated")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    # sort_keys=False: the statement's key order is part of the document the model reads, and
    # upstream re-serializes it with indent=2 at eval.py:657 -- match that so a hand diff is clean.
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def stage(adapter, out_root: Path, dataset: str) -> dict:
    """Write <out_root>/test_cases/ for all 90 released rows. Returns the manifest."""
    tc_root = out_root / "test_cases"
    tc_root.mkdir(parents=True, exist_ok=True)

    rows, wrapped, native = [], 0, 0
    for i in range(adapter.N_INSTANCES):
        inst = adapter.load_instance(i)          # runs _assert_gold_free on the document
        doc = inst["document"]
        ir = inst["instance_result"]

        payloads = adapter.split_statements(doc["bank_statement"])
        if isinstance(doc["bank_statement"], dict) and "plaid_files" in doc["bank_statement"]:
            native += 1
        else:
            wrapped += 1
        statement = {"plaid_files": payloads}    # the wrapped shape -- see the module docstring

        tc_dir = tc_root / f"test_case_{i + 1:04d}"
        tc_dir.mkdir(parents=True, exist_ok=True)
        _write_json(tc_dir / "bank_statement.json", statement)
        # A JSON *string*: eval.py:426-427 does json.load() then json.dumps(), and the released
        # ULAD is MISMO XML. Anything else here is not loadable by upstream's reader.
        _write_json(tc_dir / "ulad.json", doc["ulad_du"])
        _write_json(tc_dir / "metadata.json", {
            "ground_truth_answer": ir["answer"],
            "rephrased_question": doc["question"],
            "question_id": inst["uid"],
            "test_case_number": doc["test_case_number"],
            "loan_id": doc["loan_id"],
            "answer_type": ir["answer_type"],
            "pii": bool(ir["pii"]),
            # NOT written: bank_statement_b_path. The released two-institution loan files (4 and 9)
            # carry both payloads inside `plaid_files`; pointing eval.py at a second file as well
            # would render one of them twice (eval.py:433-441, :641-642).
            "loader": "sota_agents/crit/mortarbench_load_released.py",
        })

        rows.append({
            "question_id": inst["uid"],
            "test_case_number": doc["test_case_number"],
            "loan_id": doc["loan_id"],
            "question": doc["question"],
            "rephrased_question": doc["question"],   # the release has one question text per row
            "answer": ir["answer"],
            "revised_answer": ir["answer"],
            "answer_type": ir["answer_type"],
            "pii": bool(ir["pii"]),
        })

    qcsv = tc_root / "questions.csv"
    with qcsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    return {
        "written_by": "sota_agents/crit/mortarbench_load_released.py",
        "dataset": dataset,
        "n_rows": len(rows),
        "n_loan_files": adapter.N_LOAN_FILES,
        "order": "released order; row i == dataset_adapter.load_instance(i)",
        "statement_shape": "plaid_files",
        "statement_shape_why": (
            "eval.py:423-425 strip_tags pops top-level override_accounts, which on the RELEASED "
            "corpus is the whole document (7 of 9 loan files); wrapping each payload as "
            "{'plaid_files': [payload]} survives it and is read natively by iter_plaid_accounts "
            "(eval.py:189-199)."),
        "statement_shape_wrapped_rows": wrapped,
        "statement_shape_native_rows": native,
        "ulad_rendering": (
            "ulad.json holds the released MISMO XML as a JSON string; eval.py:426-427 json.load()s "
            "it and json.dumps()s it back, so the agent reads it escaped where the coding agent "
            "reads it raw. Content-identical, rendering-different; declared, not fixed."),
        "pii_note": (
            "pii is written here but eval.py:465 hard-codes pii=False into its frame, so upstream's "
            "own summary keeps all rows in its denominator. The reported score comes from "
            "benchmarks/mortarbench/evaluator.py, which reports both."),
        "source": {
            "files": [adapter.METADATA_FILE, adapter.TESTCASE_FILE],
            "blobs": [adapter.METADATA_BLOB, adapter.TESTCASE_BLOB],
            "repo": f"github:{adapter.GH_OWNER_REPO}@{adapter.GH_COMMIT_SHA}",
            "cache": str(adapter._cache_dir()),
        },
        "questions_csv_sha256": _sha256(qcsv),
        "columns": list(COLUMNS),
    }


def verify(adapter, tc_root: Path) -> list[str]:
    """Offline re-read of what was written. Every failure is returned, none raises."""
    bad: list[str] = []
    qcsv = tc_root / "questions.csv"
    rows = list(csv.DictReader(qcsv.open(newline="", encoding="utf-8")))
    if len(rows) != adapter.N_INSTANCES:
        bad.append(f"questions.csv has {len(rows)} rows, expected {adapter.N_INSTANCES}")
        return bad
    for i, row in enumerate(rows):
        inst = adapter.load_instance(i)
        if row["question_id"] != inst["uid"]:
            bad.append(f"row {i}: question_id {row['question_id']!r} != load_instance uid {inst['uid']!r}")
        if row["question"] != row["rephrased_question"]:
            bad.append(f"row {i}: question and rephrased_question differ; --question_col would change the prompt")
        if row["revised_answer"] != inst["instance_result"]["answer"]:
            bad.append(f"row {i}: revised_answer does not match the released gold")
        d = tc_root / f"test_case_{i + 1:04d}"
        for name in ("bank_statement.json", "ulad.json", "metadata.json"):
            if not (d / name).is_file():
                bad.append(f"row {i}: {d / name} is missing")
        if not (d / "bank_statement.json").is_file():
            continue
        st = json.loads((d / "bank_statement.json").read_text(encoding="utf-8"))
        if list(st) != ["plaid_files"] or not st["plaid_files"]:
            bad.append(f"row {i}: bank_statement.json is not the wrapped {{'plaid_files': [...]}} shape")
            continue
        # The invariant of check_document.py, on the bytes on disk rather than the object in memory:
        # strip_tags pops only a TOP-LEVEL override_accounts, so this shape must survive it whole.
        after = dict(st)
        after.pop("override_accounts", None)
        if after != st:
            bad.append(f"row {i}: strip_tags would change this statement")
        n_txn = sum(len(a.get("transactions", []) or [])
                    for p in st["plaid_files"] for a in (p.get("override_accounts") or []))
        if n_txn == 0:
            bad.append(f"row {i}: no transactions survive in the staged statement")
        ul = json.loads((d / "ulad.json").read_text(encoding="utf-8"))
        if not isinstance(ul, str) or not ul.strip().startswith("<"):
            bad.append(f"row {i}: ulad.json is not the released XML string")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clone", type=Path, default=DEFAULT_CLONE)
    ap.add_argument("--dataset", default="released90",
                    help="generated_data/<dataset>/ -- eval.py's --dataset_path")
    ap.add_argument("--force", action="store_true",
                    help="replace a <dataset> directory this loader did not write")
    ap.add_argument("--check", action="store_true",
                    help="verify an already-staged dataset and write nothing")
    a = ap.parse_args()

    urllib.request.urlopen = _no_network                       # before dataset_adapter is imported
    sys.path.insert(0, str(SPEC))
    import dataset_adapter as adapter                          # noqa: E402

    gen_root = (a.clone / "generated_data").resolve()
    out_root = (gen_root / a.dataset).resolve()
    # The one write this script is allowed to make. A --dataset with a .. in it, or a --clone
    # pointing at the spec directory, dies here rather than in the middle of a tree.
    if gen_root != out_root and gen_root not in out_root.parents:
        print(f"refusing: {out_root} is not inside {gen_root}", file=sys.stderr)
        return 2
    if not (a.clone / "eval.py").is_file():
        print(f"refusing: {a.clone} does not look like the MortarBench clone (no eval.py)", file=sys.stderr)
        return 2

    if a.check:
        bad = verify(adapter, out_root / "test_cases")
        for b in bad:
            print("  FAIL", b)
        print(f"[check] {out_root} : {'OK' if not bad else str(len(bad)) + ' problem(s)'}")
        return 0 if not bad else 1

    if out_root.exists() and not (out_root / "test_cases" / MANIFEST).is_file() and not a.force:
        print(f"refusing: {out_root} exists and carries no {MANIFEST}; this loader did not write it. "
              f"Use --force to replace it, or a different --dataset.", file=sys.stderr)
        return 3

    staging = gen_root / f".staging_{a.dataset}_{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        manifest = stage(adapter, staging, a.dataset)
        bad = verify(adapter, staging / "test_cases")
        if bad:
            for b in bad:
                print("  FAIL", b, file=sys.stderr)
            print(f"refusing: the staged tree failed {len(bad)} of its own checks; nothing was swapped in",
                  file=sys.stderr)
            return 4
        manifest["verified"] = "all 90 rows re-read from disk: order, gold, plaid_files shape, "\
                               "strip_tags survival, non-empty transactions, ulad XML string"
        _write_json(staging / "test_cases" / MANIFEST, manifest)
        if out_root.exists():
            shutil.rmtree(out_root)
        os.replace(staging, out_root)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    print(f"[loader] {out_root}")
    print(f"[loader] {manifest['n_rows']} rows over {manifest['n_loan_files']} loan files; "
          f"{manifest['statement_shape_wrapped_rows']} rows wrapped into plaid_files, "
          f"{manifest['statement_shape_native_rows']} already native")
    print(f"[loader] questions.csv sha256 {manifest['questions_csv_sha256']}")
    print(f"[loader] {manifest['verified']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
