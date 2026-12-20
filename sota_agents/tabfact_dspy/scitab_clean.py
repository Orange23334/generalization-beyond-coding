#!/usr/bin/env python3
r"""The SciTab cleaning step of tabfact-prompt-optimization, recovered.

    scitab_clean.py --self-test                 # 320/320 fields exact against upstream's shipped rows
    scitab_clean.py --clean-file SRC.json DST.json   # clean every row of a SciTab-format file
    scitab_clean.py --record                    # the {module, version, sha256, ...} a run records

Imported by prepare_scitab.py and score.py. Standard library only, so it runs under the host
python3 and under the agent's environment.

Contains code adapted from tabfact-prompt-optimization
(https://github.com/xiaodu0123/tabfact-prompt-optimization, commit
df4beb245b57846b85d451ef00d63872d352bf5c, MIT License, Copyright (c) 2026 Xiaotang Du), modified:
TOKENS_TO_REMOVE and clean_text from scripts/process_data/process_mmsci.py, table_formater from
scripts/utils.py.

WHY IT EXISTS. The README of the upstream repository says "We cleaned SciTab data by removing the
special tags in the claims and tables." and scripts/process_data/process_scitab.py takes
`--input_file` documented as "Path to the cleaned SciTab data". The cleaning step itself is NOT
shipped; only its OUTPUT is, as the 80 SciTab rows inside data/hybrid/hybrid_train.json and
hybrid_dev.json. Diffing those 80 rows against the raw rows of the same ids in the SciTab release
pins the transform exactly: 320/320 fields (claim, table_caption, table_column_names,
table_content_values) reproduce, and the 80 shipped rows are fixpoints of it.

WHAT IT IS. The token list is upstream's own, scripts/process_data/process_mmsci.py:12-15, and the
whitespace rule is process_mmsci.py:26 with ONE difference: `flags=re.ASCII`. Without it,
re.sub(r"\s+", " ") also collapses U+00A0 and 14 of the 80 rows mismatch on interior NBSP (the
self-test counts them); with it all 80 match. str.strip() still removes a TRAILING NBSP (it uses
str.isspace()), which is what the shipped rows show. The cleaner is recovered, not guessed; the
self-test is the proof and run.sh runs it before every run.

WHAT IT TOUCHES. claim, table_caption, table_column_names, table_content_values. id, label, paper,
paper_id and table_id are untouched: gold is never cleaned, only the model-facing text.
SCOPE. SciTab rows only, exactly as the upstream README says: upstream's hybrid files also hold
PubHealthTab and TabFact rows (no paper_id), which upstream did not pass through this cleaner and
which clean_pipeline_record() therefore leaves as shipped. is_scitab_row() is the discriminator; the
self-test covers all 120 non-SciTab rows.

Over the 1,224-row test set it changes 1,033 rows (1,032 carry a tag somewhere; one more changes
on whitespace alone) and 199 claims (193 tagged, 6 whitespace-only).

result_echo() below is what scripts/eval.py writes back for a row (utils.process_evaluation_results:
claim, caption, table, gold_label), with table_formater ported verbatim from scripts/utils.py:14-33;
the scorer aligns a result against the echo of the CLEANED row.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

CLEANER_VERSION = "1"

# scripts/process_data/process_mmsci.py:12-15, verbatim (order matters only for "[BOLD] " vs "[BOLD]":
# the trailing space is part of the token, exactly as upstream wrote it).
TOKENS_TO_REMOVE = (
    "[BOLD] ", "[ITALIC] ", "[EMPTY]", "[CONTINUE]",
    "<bold>", "</bold>", "<italic>", "</italic>",
)

CLEANED_STR_FIELDS = ("claim", "table_caption")
CLEANED_LIST_FIELDS = ("table_column_names",)
CLEANED_MATRIX_FIELDS = ("table_content_values",)
CLEANED_FIELDS = CLEANED_STR_FIELDS + CLEANED_LIST_FIELDS + CLEANED_MATRIX_FIELDS
UNTOUCHED_FIELDS = ("id", "label", "paper", "paper_id", "table_id")

# The patched clone: AGENT_DIR, else $COMPARE_AGENTS_DIR/tabfact_dspy (default $COMPARE_WORK/agents).
CLONE = Path(os.environ.get("AGENT_DIR") or Path(os.environ.get("COMPARE_AGENTS_DIR")
             or Path(os.environ.get("COMPARE_WORK", "work")) / "agents") / "tabfact_dspy")
_TAG_RE = re.compile("|".join(re.escape(t) for t in TOKENS_TO_REMOVE))


def clean_text(text) -> str:
    """process_mmsci.py:20-26 with flags=re.ASCII (see module docstring)."""
    text = str(text)
    for token in TOKENS_TO_REMOVE:
        text = text.replace(token, "")
    return re.sub(r"\s+", " ", text, flags=re.ASCII).strip()


def clean_scitab_record(row: dict) -> dict:
    """A copy of `row` with the model-facing fields cleaned. Labels and ids untouched."""
    out = dict(row)
    for f in CLEANED_STR_FIELDS:
        if f in out and out[f] is not None:
            out[f] = clean_text(out[f])
    for f in CLEANED_LIST_FIELDS:
        if f in out and out[f] is not None:
            out[f] = [clean_text(v) for v in out[f]]
    for f in CLEANED_MATRIX_FIELDS:
        if f in out and out[f] is not None:
            out[f] = [[clean_text(v) for v in r] for r in out[f]]
    return out


def is_scitab_row(row: dict) -> bool:
    """SciTab rows carry paper_id; the PubHealthTab / TabFact rows of upstream's hybrid files do not.
    Upstream cleaned SciTab only (its README), so the cleaner applies to these rows and no others."""
    return "paper_id" in row


def clean_pipeline_record(row: dict) -> dict:
    """The agent's pipeline view of `row`: cleaned when it is a SciTab row, as shipped otherwise.
    On the 1,224-row test set this is clean_scitab_record; on upstream's hybrid files it is the
    identity (their SciTab rows are already cleaned -- fixpoints -- and the other rows are not SciTab)."""
    return clean_scitab_record(row) if is_scitab_row(row) else dict(row)


def is_clean(row: dict) -> bool:
    """True when cleaning would change nothing (the row is a fixpoint of the cleaner)."""
    c = clean_scitab_record(row)
    return all(c.get(f) == row.get(f) for f in CLEANED_FIELDS)


def has_tag(row: dict) -> bool:
    """True when any removable token appears anywhere in the row's cleaned fields."""
    return _TAG_RE.search(json.dumps({f: row.get(f) for f in CLEANED_FIELDS}, ensure_ascii=False)) is not None


def table_formater(table_list) -> str:
    """Verbatim port of scripts/utils.py:14-33 (the name is upstream's spelling)."""
    if not table_list or len(table_list) == 0:
        return "Empty table"
    headers = table_list[0]
    rows = table_list[1:]
    table_str = ""
    header = "|| " + " | ".join(map(str, headers)) + " ||\n"
    table_str += header
    for row in rows:
        row_str = "|| " + " | ".join(map(str, row)) + " ||\n"
        table_str += row_str
    return table_str


def result_echo(row: dict) -> dict:
    """What eval.py echoes for `row` as it was READ: utils.load_examples:36-53 builds claim / table /
    caption / answer, and process_evaluation_results:56-72 writes them back as claim / table /
    caption / gold_label. Pass the cleaned row to get the echo the agent's pipeline produces."""
    return {
        "claim": row["claim"],
        "table": table_formater([row["table_column_names"]] + row["table_content_values"]),
        "caption": row["table_caption"] if row["table_caption"] is not None else "",
        "gold_label": str(row["label"]),
    }


def cleaner_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def cleaner_record() -> dict:
    """What a run's rows.json records so the cleaning step is auditable after the fact."""
    return {
        "module": "sota_agents/tabfact_dspy/scitab_clean.py",
        "version": CLEANER_VERSION,
        "sha256": cleaner_sha256(),
        "recovered_from": "diff of the 80 SciTab rows in data/hybrid/hybrid_{train,dev}.json against "
                          "data/scitab/scitab_test.json (320/320 fields exact); token list from "
                          "scripts/process_data/process_mmsci.py:12-15; upstream README.md:23",
        "tokens_removed": list(TOKENS_TO_REMOVE),
        "whitespace": "re.sub(r'\\s+', ' ', text, flags=re.ASCII).strip()  (NBSP preserved inside, "
                      "stripped at the ends)",
        "fields": list(CLEANED_FIELDS),
        "untouched": list(UNTOUCHED_FIELDS),
    }


def clean_file(src: Path, dst: Path, indent: int | None = 4) -> dict:
    """Clean every row of a SciTab-format JSON list. indent=4 matches upstream's save_json so the
    output is the file process_scitab.py expects as its --input_file."""
    rows = json.loads(Path(src).read_text(encoding="utf-8"))
    cleaned = [clean_scitab_record(r) for r in rows]
    Path(dst).write_text(json.dumps(cleaned, ensure_ascii=False, indent=indent), encoding="utf-8")
    changed = sum(1 for a, b in zip(rows, cleaned) if a != b)
    return {"rows": len(rows), "rows_changed": changed, "src": str(src), "dst": str(dst),
            "dst_sha256": hashlib.sha256(Path(dst).read_bytes()).hexdigest()}


def _clean_text_no_ascii(text) -> str:
    """process_mmsci.py:20-26 exactly as shipped (no re.ASCII) -- only for the self-test's contrast."""
    text = str(text)
    for token in TOKENS_TO_REMOVE:
        text = text.replace(token, "")
    return re.sub(r"\s+", " ", text).strip()


def _clean_record_with(row: dict, fn) -> dict:
    out = dict(row)
    for f in CLEANED_STR_FIELDS:
        if out.get(f) is not None:
            out[f] = fn(out[f])
    for f in CLEANED_LIST_FIELDS:
        if out.get(f) is not None:
            out[f] = [fn(v) for v in out[f]]
    for f in CLEANED_MATRIX_FIELDS:
        if out.get(f) is not None:
            out[f] = [[fn(v) for v in r] for r in out[f]]
    return out


def self_test(clone: Path = CLONE, verbose: bool = True) -> dict:
    """Against upstream's own shipped cleaned rows. Raises AssertionError on any miss."""
    raw = {x["id"]: x for x in json.loads((clone / "data/scitab/scitab_test.json").read_text(encoding="utf-8"))}
    n = ok = rows = fix = 0
    no_ascii_mismatch = other = other_untouched = 0
    for split in ("hybrid_train.json", "hybrid_dev.json"):
        for x in json.loads((clone / "data/hybrid" / split).read_text(encoding="utf-8")):
            if not is_scitab_row(x):         # the PubHealthTab / TabFact rows of the hybrid set
                other += 1
                other_untouched += clean_pipeline_record(x) == x   # the pipeline view leaves them alone
                continue
            assert clean_pipeline_record(x) == clean_scitab_record(x)
            rows += 1
            got = clean_scitab_record(raw[x["id"]])
            for f in CLEANED_FIELDS:
                n += 1
                ok += got[f] == x[f]
            fix += is_clean(x)               # the shipped row must be a fixpoint of the cleaner
            # the sibling process_mmsci.clean_text:20-26 (no re.ASCII) collapses interior NBSP too:
            alt = _clean_record_with(raw[x["id"]], _clean_text_no_ascii)
            no_ascii_mismatch += any(alt[f] != x[f] for f in CLEANED_FIELDS)
    # the NBSP rule on a synthetic string: interior kept, trailing stripped, runs collapsed
    assert clean_text("a b  c  ") == "a b c", repr(clean_text("a b  c  "))
    assert clean_text("[BOLD] x [CONTINUE] y <bold>z</bold>") == "x y z"
    rep = {"rows": rows, "fields": n, "fields_exact": ok, "fixpoints": fix,
           "rows_that_need_re_ASCII": no_ascii_mismatch, "non_scitab_hybrid_rows": other,
           "non_scitab_hybrid_rows_untouched": other_untouched, "version": CLEANER_VERSION, "sha256": cleaner_sha256()}
    if verbose:
        print(f"self-test: {ok}/{n} fields exact over {rows} shipped rows; {fix}/{rows} are fixpoints; "
              f"{no_ascii_mismatch} would mismatch without re.ASCII; {other_untouched}/{other} non-SciTab hybrid "
              f"rows left as shipped by clean_pipeline_record")
    assert rows == 80 and n == 320, rep
    assert ok == n, f"cleaner does not reproduce upstream's shipped cleaned rows: {rep}"
    assert fix == rows, f"shipped rows are not fixpoints: {rep}"
    assert no_ascii_mismatch > 0, "re.ASCII made no difference; the docstring's claim is stale"
    assert other == 120 and other_untouched == other, rep
    if verbose:
        print("SELF-TEST OK")
    return rep


def main(argv: list[str]) -> int:
    if not argv or argv[0] == "--self-test":
        self_test()
        return 0
    if argv[0] == "--clean-file" and len(argv) == 3:
        print(json.dumps(clean_file(Path(argv[1]), Path(argv[2]))))
        return 0
    if argv[0] == "--record":
        print(json.dumps(cleaner_record(), indent=1))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
