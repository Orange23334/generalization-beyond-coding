#!/usr/bin/env python3
"""Score the CoT + MIPROv2 program's SciTab predictions through the benchmark's own evaluator.

    score.py --benchmark scitab --run <run dir> --out <scores.jsonl>
             [--subset all|nonoverlap|overlap] [--gold-pipeline cleaned|raw] [--no-paper-split]
    score.py --self-test

eval.py of tabfact-prompt-optimization (via utils.process_evaluation_results) writes one entry per
evaluated example in input order: example_id, claim, caption, table, gold_label, predicted_label
("None" plus `error` when the program raised), is_correct, reasoning. Alignment: entry j is gold row
indices[j] of the gold file; the run's inputs/rows.json (prepare_scitab.py) supplies the indices and
the gold file.

THE GOLD IS CLEANED BEFORE IT IS COMPARED. The agent's pipeline feeds CLEANED inputs
(scitab_clean.py; stated in the upstream README) while the benchmark's gold file is RAW. Entry j is
aligned by comparing its echoed claim, caption, table and gold_label against
scitab_clean.result_echo() of the CLEANED gold row. An entry that differs is REFUSED and counted
wrong, and the summary's input_pipeline_verdict says whether the refused entries echo the RAW row
instead. That is how a run that skipped the cleaning step is caught rather than scored: the cleaner
changes 1,033 of the 1,224 rows (199 claims), so a raw-input run refuses most of its entries.
--gold-pipeline raw scores such a run against the raw echo for the record only, and its summary is
labelled LEGACY: not the agent's pipeline, not comparable to its published 70.6.

TWO COLUMNS, BOTH ALWAYS REPORTED. comparator_run is the headline on the run's own ids, denominator
the benchmark's official 1,224 that both agents are scored on. paper_test_429 is the SAME
predictions restricted to the 429-row test portion of the agent's paper
(benchmarks/scitab/paper_test_split_429.json, reproduced from upstream process_scitab.py), the
like-for-like denominator of its published 70.6 / 70.5. The 80 ids MIPROv2 optimised on are all
outside that portion, and this scorer asserts it from scitab_overlap_ids.json whenever that file is
given and exists; a missing file is recorded in the column as NOT asserted, never dropped silently.
The split indexes the benchmark's 1,224-row gold. Against any other gold the column is SKIPPED with
a note.

EXIT STATUS of the command line: 0 when the verdict is `cleaned` or LEGACY; 3 when it is RAW INPUTS
or MISALIGNED, so a drifted run fails at the shell instead of scoring 0.0 with exit 0. The JSON
summary is printed either way.

Each entry goes through the benchmark's evaluate(final_kwargs={"answer": predicted_label},
instance_result=dataset_adapter.instance_result(row, index)) and then aggregate(), which reports
accuracy (headline) and 3-class macro-F1 (alongside). An entry that raised (`error`) enters with no
answer and is wrong, as upstream's answer_exact_match scored it. Standard library only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scitab_clean as SC  # noqa: E402  (the one copy of the recovered cleaner)

try:
    from compare import paths
except ImportError:                                   # started as a file, outside `python -m compare`
    sys.path.insert(0, str(HERE.parents[1]))
    from compare import paths

SPEC = paths.benchmark_dir("scitab")
# The benchmark's raw 1,224-row file (SciTab's dataset/sci_tab.json); used when a run's rows.json names no gold file.
SCITAB_SOURCE = Path(os.environ.get("SCITAB_GOLD") or paths.DATASETS / "scitab" / "sci_tab.json")
PAPER_SPLIT = SPEC / "paper_test_split_429.json"
OVERLAP = HERE / "scitab_overlap_ids.json"
ECHO_FIELDS = ("claim", "gold_label", "caption", "table")
PIPELINES = ("cleaned", "raw")


def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load(SPEC / "evaluator.py", "scitab_evaluator")
A = _load(SPEC / "dataset_adapter.py", "scitab_dataset_adapter")


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _read_json(p) -> dict | list:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def expected_echo(row: dict, gold_pipeline: str) -> dict:
    """What eval.py echoes for `row` under the given pipeline: for the agent's, the cleaned row when
    it is a SciTab row and the row as shipped otherwise (upstream's hybrid files hold PubHealthTab and
    TabFact rows the SciTab cleaner never touched -- scitab_clean.clean_pipeline_record)."""
    return SC.result_echo(SC.clean_pipeline_record(row) if gold_pipeline == "cleaned" else row)


def _verdict_text(gold_pipeline: str, n: int, refused: int, echo_raw: int) -> str:
    if gold_pipeline == "raw":
        return ("LEGACY: scored against the RAW (tagged) echo. This is NOT the agent's pipeline "
                "(its README cleans SciTab) and the number is not comparable to 70.6.")
    if refused == 0:
        return "cleaned: every entry echoes the cleaned row; the agent's cleaning step was executed."
    if echo_raw:
        return (f"RAW INPUTS: {echo_raw}/{n} entries echo the raw (tagged) row, not the cleaned one. This "
                f"run did not execute the agent's cleaning step (stated in its README); it must be re-run "
                f"and its number must not be printed against 70.6.")
    return f"MISALIGNED: {refused}/{n} entries match neither the cleaned nor the raw row."


def _paper_column(verdicts: list, gold: list, paper_split, overlap, overlap_missing=None) -> dict | None:
    """The same verdicts restricted to the paper's test portion, with the zero-overlap assertion.

    Skipped, with a note, unless `gold` is the benchmark's 1,224-row file the split indexes: a
    caller that scores against another gold (upstream's 100-row hybrid_train.json, say) and calls
    score(results, gold, indices) positionally gets the default split with that gold, and indexing
    gold[1223] on a 100-row list would raise IndexError."""
    if paper_split is None:
        return None
    ps = _read_json(paper_split) if not isinstance(paper_split, dict) else paper_split
    s429 = set(ps["test_indices"])
    col = {"label": ps.get("label", "paper's own test portion"),
           "split_file": str(paper_split) if not isinstance(paper_split, dict) else None,
           "split_sha256": _sha(paper_split) if not isinstance(paper_split, dict) else None,
           "n_of_split": len(s429), "overlap_80_on_split": None}
    out_of_range = sorted(i for i in s429 if not (0 <= i < len(gold)))
    if len(gold) != 1224 or out_of_range:
        col.update({"skipped": True, "gold_rows": len(gold), "split_indices_out_of_range": len(out_of_range),
                    "n_in_this_run": None, "accuracy": None, "macro_f1": None, "n": 0, "n_total": 0,
                    "skipped_note": (f"paper_test_429 SKIPPED: the split indexes the benchmark's 1,224-row gold "
                                     f"(sci_tab.json) but this gold has {len(gold)} rows and {len(out_of_range)} "
                                     f"split indices fall outside it; the column is defined only against the "
                                     f"1,224-row file, the headline column above is unaffected")})
        return col
    if overlap_missing is not None:
        col["overlap_note"] = (f"NOT ASSERTED: overlap file {overlap_missing} is missing, so the zero-overlap "
                               f"check of the 80 optimisation ids against this split was not made here")
    if overlap is not None:
        ov = _read_json(overlap) if not isinstance(overlap, dict) else overlap
        inter = s429 & set(ov["overlap_indices"])
        if inter:
            raise ValueError(f"{len(inter)} of MiPROv2's optimisation ids are inside the paper test split")
        col["overlap_80_on_split"] = 0
        col["overlap_note"] = ("the 80 instances MiPROv2 optimised on (hybrid_train 40 + hybrid_dev 40) are "
                               "all outside the paper's test portion, so this column is free of "
                               "optimisation overlap by construction")
    sel = [v for v in verdicts if v["comparator_run"]["gold_index"] in s429]
    col["n_in_this_run"] = len(sel)
    labels = [gold[i]["label"] for i in sorted(s429)]
    floor = E.score_labels(labels, ["supports"] * len(labels))
    col["null_floor_accuracy"] = round(floor["accuracy"], 4)
    col["null_floor_macro_f1"] = round(floor["macro_f1"], 4)
    col["null_floor_note"] = ("a constant solver on this label-balanced portion (143/143/143), not the "
                              "0.3734/0.1812 of the 457/411/356 full set")
    if sel:
        a = E.aggregate(sel)
        m = a["metrics"]
        col.update({"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "n": m["n"], "n_total": m["n_total"],
                    "accuracy_ci95": m["accuracy_ci95"], "macro_f1_ci95": m["macro_f1_ci95"],
                    "n_refused_alignment": sum(1 for v in sel if v["metrics"].get("stage") == "refused"),
                    "per_label": m["per_label"]})
    else:
        col.update({"accuracy": None, "macro_f1": None, "n": 0, "n_total": 0})
    return col


def score(results: list, gold: list, indices: list[int], *, gold_pipeline: str = "cleaned",
          paper_split=PAPER_SPLIT, overlap=OVERLAP) -> tuple[dict, list]:
    if gold_pipeline not in PIPELINES:
        raise ValueError(f"gold_pipeline must be one of {PIPELINES}, not {gold_pipeline!r}")
    if len(results) != len(indices):
        raise ValueError(f"length mismatch: {len(results)} results vs {len(indices)} gold rows")
    if paper_split is not None and not isinstance(paper_split, dict) and not Path(paper_split).is_file():
        raise FileNotFoundError(f"paper split file missing: {paper_split} (pass --no-paper-split to drop the column)")
    overlap_missing = None
    if overlap is not None and not isinstance(overlap, dict) and not Path(overlap).is_file():
        overlap_missing, overlap = str(overlap), None
    verdicts, errored, disagree, echo_raw = [], 0, 0, 0
    refused = collections.Counter()
    pred = collections.Counter()
    for j, (res, idx) in enumerate(zip(results, indices)):
        row = gold[idx]
        ir = A.instance_result(row, idx)
        exp = expected_echo(row, gold_pipeline)
        bad = [f for f in ECHO_FIELDS if res.get(f) != exp[f]]
        if bad:
            refused["total"] += 1
            for f in bad:
                refused[f] += 1
            raw_echo = SC.result_echo(row)
            matches_raw = gold_pipeline == "cleaned" and all(res.get(f) == raw_echo[f] for f in ECHO_FIELDS)
            echo_raw += matches_raw
            v = {"correct": False, "score": 0.0,
                 "metrics": {"stage": "refused", "expected_label": row["label"], "predicted_label": None,
                             "mismatched_fields": bad, "echo_matches_raw_row": matches_raw,
                             "gold_pipeline": gold_pipeline},
                 "detail": (f"alignment mismatch at result {j} / gold row {idx} on {','.join(bad)} "
                            f"against the {gold_pipeline} echo"
                            + ("; the entry echoes the RAW row (input was not cleaned)" if matches_raw else ""))}
        elif res.get("error"):
            errored += 1
            v = E.evaluate(None, {}, ir, instance_index=idx)
        else:
            v = E.evaluate(None, {"answer": res.get("predicted_label")}, ir, instance_index=idx)
            disagree += int(bool(v["correct"]) != bool(res.get("is_correct")))
        pred[str(v["metrics"].get("predicted_label"))] += 1
        v["comparator_run"] = {"result_index": j, "gold_index": idx, "example_id": res.get("example_id")}
        verdicts.append(v)
    agg = E.aggregate(verdicts)
    m = agg["metrics"]
    n = len(verdicts)
    summary = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "n": m["n"], "n_total": m["n_total"],
               "n_refused_alignment": refused["total"],
               "n_refused_by_field": {f: refused[f] for f in ECHO_FIELDS},
               "n_refused_echo_matches_raw_row": echo_raw,
               "n_error": errored, "n_disagree_with_eval_py_is_correct": disagree, "predicted_labels": dict(pred),
               "gold_pipeline": gold_pipeline,
               "input_pipeline_verdict": _verdict_text(gold_pipeline, n, refused["total"], echo_raw)}
    agg["comparator_run"] = {"system": "CoT (+MiPROv2 when --load_path) via tabfact-prompt-optimization eval.py",
                             **summary}
    agg["paper_test_429"] = _paper_column(verdicts, gold, paper_split, overlap, overlap_missing)
    agg["columns"] = {
        "headline": "comparator_run: accuracy (vs 70.6) and macro-F1 (vs 70.5) on this run's ids; denominator "
                    "the benchmark's official 1,224, which both agents are scored on",
        "like_for_like": "paper_test_429: the SAME predictions restricted to the 429-row test portion of "
                         "the agent's paper (arXiv:2602.17937), the denominator of its 70.6/70.5; the "
                         "80-id optimisation overlap is exactly zero on it",
    }
    return agg, verdicts


def run(results_path: Path, rows_file: Path | None, gold_file: Path | None, out: Path | None,
        gold_pipeline: str | None = None, paper_split=PAPER_SPLIT, overlap=OVERLAP) -> dict:
    results = _read_json(results_path)
    meta = _read_json(rows_file) if rows_file else None
    gpath = gold_file or (Path(meta["gold_file"]) if meta else SCITAB_SOURCE)
    gold = _read_json(gpath)
    indices = meta["indices"] if meta else list(range(len(gold)))
    if gold_pipeline is None:
        # rows.json written by prepare_scitab.py says "cleaned": true; one without the key is still
        # scored against the cleaned pipeline, the agent's, and flagged.
        gold_pipeline = "cleaned" if (meta is None or meta.get("cleaned", True)) else "raw"
    agg, verdicts = score(results, gold, indices, gold_pipeline=gold_pipeline,
                          paper_split=paper_split, overlap=overlap)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for v in verdicts:
                refused = v["metrics"].get("stage") == "refused"
                f.write(json.dumps({"id": v["comparator_run"]["gold_index"], "score": v["score"],
                                    "correct": bool(v["correct"]),
                                    "answer": None if refused else v["metrics"].get("predicted_label"),
                                    "verdict": v}, ensure_ascii=False, default=str) + "\n")
        out.with_suffix(".aggregate.json").write_text(json.dumps(agg, indent=2, default=str), encoding="utf-8")
    p = agg.get("paper_test_429") or {}
    keys = ("n_in_this_run", "n_of_split", "accuracy", "macro_f1", "n_refused_alignment", "overlap_80_on_split")
    if p.get("skipped"):
        keys = ("skipped", "skipped_note", "gold_rows", "n_of_split")
    elif p.get("overlap_80_on_split") is None and p.get("overlap_note"):
        keys = keys + ("overlap_note",)
    return {"results": str(results_path), "gold_file": str(gpath), **agg["comparator_run"],
            "paper_test_429": {k: p.get(k) for k in keys} if p else None}


def exit_status(verdict: str) -> int:
    """0 for `cleaned` (every entry aligned) and LEGACY (--gold-pipeline raw, for the record); 3 for
    RAW INPUTS and MISALIGNED, so a drifted run fails at the shell instead of scoring 0.0 with exit 0."""
    return 0 if verdict.startswith(("cleaned", "LEGACY")) else 3


def self_test() -> int:
    gold = _read_json(SCITAB_SOURCE)
    assert len(gold) == 1224, len(gold)
    clean = [SC.clean_scitab_record(r) for r in gold]
    n_rows_changed = sum(1 for a, b in zip(gold, clean) if a != b)
    n_claims_changed = sum(1 for a, b in zip(gold, clean) if a["claim"] != b["claim"])
    assert (n_rows_changed, n_claims_changed) == (1033, 199), (n_rows_changed, n_claims_changed)

    def res(idxs, pred, pipeline="cleaned"):
        src = clean if pipeline == "cleaned" else gold
        out = []
        for j, i in enumerate(idxs):
            e = SC.result_echo(src[i])
            out.append({"example_id": j, **e, "predicted_label": pred(gold[i]),
                        "is_correct": pred(gold[i]) == gold[i]["label"], "reasoning": ""})
        return out

    full = list(range(1224))
    a, _ = score(res(full, lambda r: r["label"]), gold, full)
    s = a["comparator_run"]
    assert s["accuracy"] == 1.0 and s["macro_f1"] == 1.0 and s["n"] == 1224 and s["n_refused_alignment"] == 0, s
    assert s["input_pipeline_verdict"].startswith("cleaned"), s["input_pipeline_verdict"]
    p = a["paper_test_429"]
    assert p["n_in_this_run"] == 429 and p["n"] == 429 and p["accuracy"] == 1.0 and p["overlap_80_on_split"] == 0, p
    print("cleaned echo of gold -> accuracy", s["accuracy"], "macro_f1", s["macro_f1"], "n", s["n"],
          "| paper_test_429 n", p["n"], "accuracy", p["accuracy"], "overlap_80_on_split", p["overlap_80_on_split"])

    a, _ = score(res(full, lambda r: "supports"), gold, full)
    s = a["comparator_run"]
    assert round(s["accuracy"], 4) == a["metrics"]["null_floor_accuracy"] == 0.3734, s
    assert round(s["macro_f1"], 4) == a["metrics"]["null_floor_macro_f1"] == 0.1812, s
    p = a["paper_test_429"]
    assert round(p["accuracy"], 4) == p["null_floor_accuracy"] == round(143 / 429, 4), p
    assert round(p["macro_f1"], 4) == p["null_floor_macro_f1"], p
    print("constant supports -> accuracy", round(s["accuracy"], 4), "macro_f1", round(s["macro_f1"], 4),
          "(= evaluator null floors) | on the 429:", p["null_floor_accuracy"], p["null_floor_macro_f1"])

    S = [58, 171, 235, 239, 279, 342, 439, 468, 508, 522, 532, 615, 736, 771, 793, 813, 830, 978, 1002,
         1029, 1084, 1150, 1157, 1160]
    a, _ = score(res(S, lambda r: r["label"]), gold, S)
    s = a["comparator_run"]
    assert s["accuracy"] == 1.0 and s["n"] == 24, s
    print("24-row subset, gold -> accuracy", s["accuracy"], "n", s["n"], "| of them on the 429:",
          a["paper_test_429"]["n_in_this_run"])

    r = res(full, lambda r: r["label"])
    for x in r[:12]:
        x.update(predicted_label="None", is_correct=False, error="AdapterParseError: dummy")
    a, _ = score(r, gold, full)
    s = a["comparator_run"]
    assert s["n_error"] == 12 and abs(s["accuracy"] - 1212 / 1224) < 1e-12 and s["n"] == 1224, s
    print("12 raised entries -> n_error", s["n_error"], "accuracy", round(s["accuracy"], 6), "= 1212/1224")

    r = res(full, lambda r: r["label"])
    r[0]["claim"], r[1]["claim"] = r[1]["claim"], r[0]["claim"]
    a, _ = score(r, gold, full)
    s = a["comparator_run"]
    assert s["n_refused_alignment"] == 2 and s["n_refused_by_field"]["claim"] == 2, s
    assert abs(s["accuracy"] - 1222 / 1224) < 1e-12 and s["input_pipeline_verdict"].startswith("MISALIGNED"), s
    print("2 swapped claims -> refused", s["n_refused_alignment"], "accuracy", round(s["accuracy"], 6))

    r = res(full, lambda r: r["label"])
    k = next(i for i, g in enumerate(gold) if g["label"] == "refutes")
    # "B" on a refutes row: the benchmark canonicalises the option code (correct), answer_exact_match does
    # not (is_correct False). DSPy's Literal output type makes this unreachable from eval.py, but a
    # disagreement must be surfaced, not silently absorbed.
    r[k].update(predicted_label="B", is_correct=False)
    a, _ = score(r, gold, full)
    s = a["comparator_run"]
    assert s["accuracy"] == 1.0 and s["n_disagree_with_eval_py_is_correct"] == 1, s
    print("code-letter 'B' on a refutes row -> benchmark correct, eval.py disagreement flagged:",
          s["n_disagree_with_eval_py_is_correct"])

    # A run that fed RAW inputs is refused, not scored.
    a, v = score(res(full, lambda r: r["label"], pipeline="raw"), gold, full)
    s = a["comparator_run"]
    assert s["n_refused_alignment"] == n_rows_changed == 1033, s
    assert s["n_refused_by_field"]["claim"] == n_claims_changed == 199, s
    assert s["n_refused_echo_matches_raw_row"] == 1033 and s["input_pipeline_verdict"].startswith("RAW INPUTS"), s
    assert abs(s["accuracy"] - (1224 - 1033) / 1224) < 1e-12, s
    f = s["n_refused_by_field"]
    print(f"RAW echo of gold against the cleaned pipeline -> refused {s['n_refused_alignment']} "
          f"(claim {f['claim']}, table {f['table']}, caption {f['caption']}) | verdict: {s['input_pipeline_verdict'][:10]}")

    a, _ = score(res(full, lambda r: r["label"], pipeline="raw"), gold, full, gold_pipeline="raw")
    s = a["comparator_run"]
    assert s["n_refused_alignment"] == 0 and s["accuracy"] == 1.0 and s["input_pipeline_verdict"].startswith("LEGACY"), s
    print("same RAW echo with --gold-pipeline raw -> refused 0, labelled:", s["input_pipeline_verdict"][:6])

    a, _ = score(res(S, lambda r: r["label"]), gold, S, paper_split=None)
    assert a["paper_test_429"] is None
    print("paper_split=None -> no like-for-like column (allowed, declared)")

    # Upstream's hybrid_train.json as gold: its SciTab rows are already cleaned and its
    # PubHealthTab/TabFact rows were never cleaned, so the shipped echo must align with zero refusals.
    hyb = _read_json(SC.CLONE / "data/hybrid/hybrid_train.json")
    hi = list(range(len(hyb)))
    hres = [{"example_id": j, **SC.result_echo(hyb[i]), "predicted_label": hyb[i]["label"], "is_correct": True}
            for j, i in enumerate(hi)]
    a, _ = score(hres, hyb, hi, paper_split=None, overlap=None)
    s = a["comparator_run"]
    assert s["n_refused_alignment"] == 0 and s["accuracy"] == 1.0 and s["n"] == len(hyb), s
    print(f"hybrid_train as shipped ({len(hyb)} rows, {sum(SC.is_scitab_row(r) for r in hyb)} SciTab) as gold -> "
          f"refused {s['n_refused_alignment']}, accuracy {s['accuracy']}")

    # A positional call `score(results, gold, indices)` on that gold: the default 1,224-row paper
    # split meets the 100-row hybrid gold. The column must be skipped and the headline scored as before.
    A2 = [25, 32, 37, 47, 53, 56, 58, 65, 69, 71, 73, 81, 82, 84, 85, 87]
    a2res = [{"example_id": j, **SC.result_echo(hyb[i]), "predicted_label": hyb[i]["label"], "is_correct": True}
             for j, i in enumerate(A2)]
    a, _ = score(a2res, hyb, A2)
    s, p = a["comparator_run"], a["paper_test_429"]
    assert s["n_refused_alignment"] == 0 and s["accuracy"] == 1.0 and s["n"] == 16, s
    assert p["skipped"] is True and p["gold_rows"] == 100 and p["split_indices_out_of_range"] > 0, p
    assert p["accuracy"] is None and p["n_in_this_run"] is None and "SKIPPED" in p["skipped_note"], p
    print(f"positional call (16 of the 100-row hybrid gold, default split) -> refused {s['n_refused_alignment']}, "
          f"accuracy {s['accuracy']}, paper_test_429 skipped ({p['split_indices_out_of_range']} split indices "
          f"outside a {p['gold_rows']}-row gold)")

    a, _ = score(res(S, lambda r: r["label"]), gold, S, paper_split={"test_indices": [0, 1, 5000]})
    p = a["paper_test_429"]
    assert p["skipped"] is True and p["split_indices_out_of_range"] == 1 and p["gold_rows"] == 1224, p
    print("split with an index past the 1,224-row gold -> column skipped, not indexed:", p["split_indices_out_of_range"])

    a, _ = score(res(S, lambda r: r["label"]), gold, S, overlap=Path("/nonexistent/scitab_overlap_ids.json"))
    p = a["paper_test_429"]
    assert p["overlap_80_on_split"] is None and p["overlap_note"].startswith("NOT ASSERTED"), p
    assert p["n_in_this_run"] == 15 and p["accuracy"] == 1.0, p
    print("missing overlap file -> column kept, overlap recorded as NOT ASSERTED (n_in_this_run", p["n_in_this_run"], ")")

    assert exit_status("cleaned: every entry echoes the cleaned row") == 0
    assert exit_status("LEGACY: scored against the RAW (tagged) echo") == 0
    assert exit_status("RAW INPUTS: 11/12 entries echo the raw row") == 3
    assert exit_status("MISALIGNED: 2/24 entries match neither") == 3
    print("exit status: cleaned 0, LEGACY 0, RAW INPUTS 3, MISALIGNED 3")

    try:
        score(res(list(range(10)), lambda r: r["label"]), gold, full)
        raise AssertionError("length mismatch not refused")
    except ValueError as e:
        print("length mismatch refused:", e)
    try:
        score(res(S, lambda r: r["label"]), gold, S, gold_pipeline="tagged")
        raise AssertionError("bad pipeline not refused")
    except ValueError as e:
        print("unknown gold_pipeline refused:", e)
    print("SELF-TEST OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["scitab"], default="scitab")
    ap.add_argument("--run", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--subset", choices=["all", "nonoverlap", "overlap"], default="all",
                    help="all (default), or the part of the run outside / inside the 80 instances the "
                         "optimizer saw (files written by split_overlap.py)")
    ap.add_argument("--gold-file", type=Path)
    ap.add_argument("--gold-pipeline", choices=PIPELINES, default=None,
                    help="default: rows.json's `cleaned` flag, else cleaned (the agent's pipeline)")
    ap.add_argument("--paper-split", type=Path, default=PAPER_SPLIT)
    ap.add_argument("--no-paper-split", action="store_true")
    ap.add_argument("--overlap", type=Path, default=OVERLAP)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.run:
        ap.error("--run is required (or --self-test)")
    if a.subset == "all":
        found = sorted((a.run / "results").rglob("scitab_test_results.json"))
        if len(found) != 1:
            ap.error(f"expected one scitab_test_results.json under {a.run / 'results'}, found {len(found)}")
        results, rows_file = found[0], a.run / "inputs" / "rows.json"
    else:
        results, rows_file = a.run / f"results.{a.subset}.json", a.run / "inputs" / f"rows.{a.subset}.json"
    out = run(results, rows_file, a.gold_file, a.out, a.gold_pipeline,
              None if a.no_paper_split else a.paper_split, a.overlap)
    print(json.dumps(out, ensure_ascii=False))
    return exit_status(out["input_pipeline_verdict"])


if __name__ == "__main__":
    raise SystemExit(main())
