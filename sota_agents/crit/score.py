#!/usr/bin/env python3
"""Score a CRIT (or baseline) run on MortarBench through the benchmark's own evaluator.

    score.py --benchmark mortarbench --run <run dir> --out <scores.jsonl>

`<run dir>` is the folder `run.sh` wrote: `row_indexes.json` (the `--row_indexes` that were run, in
the order they were passed) and the results file of `eval.py` under `results/`. Beside
`scores.jsonl` this writes `verdicts.jsonl` (the evaluator's full verdict per instance) and
`scores.aggregate.json` (the evaluator's aggregate; `<scores>.aggregate.json` for another `--out`).

`eval.py::save_results` (eval.py:1019-1036) writes one file per invocation:
`results/<results_dir>/<question_col>/<model>/<model_type>/<timestamp>/<model>_results.jsonl`, the
filtered dataframe (`df.to_json(orient="records", lines=True)`) with four columns added (`pred`,
`raw_answer`, `exact_match`, `f1_score`, each a list with one entry per trial). This script reads
that file, puts each row's prediction through `benchmarks/mortarbench/evaluator.py::evaluate` (the
official `is_correct` plus the deterministic shaping tail of upstream's BaselineAgent), and
aggregates.

The join
--------
`eval.py:466` sets `"question_id": f"{tc_id}"` where `tc_id = idx + 1`, the dataframe row number,
not the released uid. Under `--row_indexes 2 6 25` the records carry question_id "3", "7", "26"
while the released uids of the same instances are 1-3, 1-7, 3-6. A join on question_id silently
matches nothing. A join by position is correct, because `eval.py:1390` does
`dataset.iloc[args.row_indexes].reset_index(drop=True)` and the results list is filled at
`results[row_idx] = result` with `row_idx` from `enumerate(df.iterrows())` (eval.py:833-855), so
output row i is `--row_indexes[i]`.

Position is what this scorer uses, and it does not trust it: for every row it asserts

    results_row[i]["question_id"] == str(IDS[i] + 1)          (eval.py's own renumbering)
    results_row[i]["answer"] == the released gold of dataset_adapter.load_instance(IDS[i])

and it refuses the whole file if any row disagrees. The second check breaks when the loader
drifts or the ids are given in another order than they were run, even if positions line up by luck.

What is scored, and why not eval.py's own number
------------------------------------------------
`eval.py` prints "Final F1 Accuracy" and "Final Exact Match Accuracy" over its own `is_correct`
results. Those are not the reported numbers, for two reasons:
  * the benchmark's `evaluator.py` is the instrument both agents are graded by, so the two numbers
    of the comparison are produced by one function;
  * it reports exact match with and without the deterministic shaping tail, by answer type, with
    the pii rows in and out of the denominator, and two format checks.
Upstream's own floats are recorded in the aggregate file as `upstream_reported`, so a divergence
between the two is visible.

`pred` is a list (one per trial). At `--trials 1` there is one entry; with more, each trial is
scored separately and `--trial` picks one (default: all, with trial 0 as the reported one).

The mapping table. `evaluator._shape` needs the run's plaid transaction list and account last-4
values to normalise a prediction that names transactions instead of ids. This scorer rebuilds both
from the staged statement with the two reductions `eval.py` uses (`flatten_plaid_transactions`
:221-252, `extract_plaid_accounts` :256-285, over `iter_plaid_accounts` :189-199), re-implemented
here for the released shape only, so that scoring does not need to import `eval` (which pulls in
the model SDKs, langchain and torch). A prediction that is already a well-formed `["plaid-..."]`
list is not affected by the table, so the table only ever helps a malformed answer, for both
agents equally.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))                       # the repository root, for `compare`
from compare.paths import AGENTS, benchmark_dir                # noqa: E402

SPEC = benchmark_dir("mortarbench")
DEFAULT_CLONE = Path(os.environ.get("AGENT_DIR", str(AGENTS / "crit")))


def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _iter_accounts(statement):
    """eval.py:189-199 iter_plaid_accounts, for the released shapes only."""
    if not statement or not isinstance(statement, dict):
        return
    if "override_accounts" in statement:
        for a in statement.get("override_accounts") or []:
            yield a
    elif "plaid_files" in statement:
        for p in statement.get("plaid_files") or []:
            for a in (p or {}).get("override_accounts") or []:
                yield a


def _flat_transactions(statement):
    """eval.py:229-252, the non-`Transactions` branch -- the one the released payloads take."""
    flat = []
    for account in _iter_accounts(statement):
        num = (account.get("numbers") or {}).get("account")
        last4 = num[-4:] if num else None
        base = {"account_type": account.get("type"), "account_subtype": account.get("subtype"),
                "account_last4": last4}
        for txn in account.get("transactions") or []:
            e = {"transaction_id": txn.get("transaction_id")}
            e.update(base)
            e.update({"description": txn.get("description"), "amount": txn.get("amount"),
                      "currency": txn.get("currency"),
                      "date_transacted": txn.get("date_transacted"),
                      "date_posted": txn.get("date_posted")})
            flat.append(e)
    return flat


def _account_last4(statement):
    """eval.py:273-285 + :646-650 -- the account_last4_values the account branch is given."""
    out = []
    for account in _iter_accounts(statement):
        num = (account.get("numbers") or {}).get("account")
        if num and len(num) >= 4:
            out.append(num[-4:])
    return out


def _find_results(clone: Path, results_dir: str) -> list[Path]:
    root = clone / "results" / results_dir
    return sorted(p for p in root.rglob("*_results.jsonl")) if root.is_dir() else []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmark", default="mortarbench", choices=["mortarbench"])
    ap.add_argument("--run", type=Path,
                    help="the run folder run.sh wrote (row_indexes.json and results/)")
    ap.add_argument("--results", type=Path, help="the arm's <model>_results.jsonl")
    ap.add_argument("--clone", type=Path, default=DEFAULT_CLONE)
    ap.add_argument("--results-dir", help="eval.py's --results_dir, to find the jsonl under <clone>/results/")
    ap.add_argument("--ids",
                    help="the --row_indexes that were run, IN THE ORDER THEY WERE PASSED "
                         "(default: <run>/row_indexes.json)")
    ap.add_argument("--out", required=True, type=Path,
                    help="scores.jsonl; verdicts.jsonl and <scores>.aggregate.json are written beside it")
    ap.add_argument("--trial", type=int, default=None, help="score only this trial index")
    ap.add_argument("--arm", default=None, help="label carried into the output")
    a = ap.parse_args()

    if a.ids is None:
        if a.run is None or not (a.run / "row_indexes.json").is_file():
            print("refusing: pass --run (with its row_indexes.json) or --ids", file=sys.stderr)
            return 2
        a.ids = " ".join(str(i) for i in json.loads((a.run / "row_indexes.json").read_text()))
    ids = [int(x) for x in a.ids.replace(",", " ").split() if x.strip()]

    res = a.results
    if res is None:
        if a.run is None and not a.results_dir:
            print("refusing: pass --run, --results or --results-dir", file=sys.stderr)
            return 2
        if a.run is not None:
            found = sorted(a.run.rglob("*_results.jsonl"))
        else:
            found = _find_results(a.clone, a.results_dir)
        if len(found) != 1:
            print(f"refusing: {len(found)} *_results.jsonl under "
                  f"{a.run if a.run is not None else str(a.clone) + '/results/' + a.results_dir} "
                  f"-- name the one to score with --results:", file=sys.stderr)
            for p in found:
                print("   ", p, file=sys.stderr)
            return 2
        res = found[0]
    if not res.is_file():
        print(f"refusing: no results file at {res}. eval.py saves NOTHING when it aborts "
              f"(eval.py:1414-1428 writes FAILED.txt / RATE_LIMITED.txt instead), so an arm that "
              f"was stopped has no per-instance predictions to score.",
              file=sys.stderr)
        return 4

    import urllib.request
    urllib.request.urlopen = lambda *a_, **k_: (_ for _ in ()).throw(
        RuntimeError("scoring must read the staged cache, never the network"))
    A = _load(SPEC / "dataset_adapter.py", "mortarbench_adapter")
    E = _load(SPEC / "evaluator.py", "mortarbench_evaluator")

    rows = [json.loads(l) for l in res.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) != len(ids):
        print(f"refusing: {res} has {len(rows)} rows but --ids names {len(ids)}. The join is "
              f"POSITIONAL (eval.py:1390 .iloc[row_indexes].reset_index(drop=True)), so a length "
              f"mismatch means the file is not this id set's output -- scoring it would silently "
              f"score the wrong instances.", file=sys.stderr)
        return 5

    # ---- THE MAPPING ASSERTION. Nothing below runs until every row has proved its identity. ----
    problems = []
    for pos, i in enumerate(ids):
        inst = A.load_instance(i)
        want_qid = str(i + 1)                     # eval.py:466, tc_id = dataframe index + 1
        got_qid = str(rows[pos].get("question_id"))
        if got_qid != want_qid:
            problems.append(
                f"position {pos}: results row carries question_id {got_qid!r}; --row_indexes {i} "
                f"means eval.py numbered it {want_qid!r} (eval.py:466). Released uid is "
                f"{inst['uid']!r} -- note the two are DIFFERENT namespaces and a join on "
                f"question_id matches nothing.")
        gold = str(inst["instance_result"]["answer"]).strip()
        # `answer` is the dataframe column load_dataset built (eval.py:463); `true_answer` is the
        # name it takes inside the in-memory result dict (eval.py:795), which save_results does NOT
        # write -- it saves df.copy() plus four columns. Accept either so this scorer also reads a
        # records file produced by any future shape.
        got_gold = str(rows[pos].get("answer", rows[pos].get("true_answer"))).strip()
        if got_gold != gold:
            problems.append(
                f"position {pos} (idx {i}, uid {inst['uid']}): the row was scored against "
                f"{got_gold[:60]!r}, the released gold is {gold[:60]!r}")
    if problems:
        print("refusing: the results file does not line up with --ids:", file=sys.stderr)
        for p in problems:
            print("   *", p, file=sys.stderr)
        return 6

    out_dir = a.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    verdicts, per_trial = [], {}
    with (out_dir / "verdicts.jsonl").open("w", encoding="utf-8") as vf:
        for pos, i in enumerate(ids):
            inst = A.load_instance(i)
            ir = dict(inst["instance_result"])
            doc = inst["document"]
            # The agent read the WRAPPED statement; the mapping table is built from the same
            # payloads either way (split_statements is what the loader wrapped).
            statement = {"plaid_files": A.split_statements(doc["bank_statement"])}
            ir["plaid_transactions"] = _flat_transactions(statement)
            ir["account_last4_values"] = _account_last4(statement)
            ir["question_id"] = inst["uid"]
            ir["loan_id"] = doc["loan_id"]
            ir["test_case_number"] = doc["test_case_number"]

            row = rows[pos]
            preds = row.get("pred")
            preds = preds if isinstance(preds, list) else [preds]
            raws = row.get("raw_answer")
            raws = raws if isinstance(raws, list) else [raws]
            trials = [a.trial] if a.trial is not None else list(range(len(preds)))
            for t in trials:
                v = E.evaluate(tempfile.mkdtemp(prefix="mb_score_"), {"answer": preds[t]}, ir,
                               instance_index=i)
                v["comparator_run"] = {
                    "position": pos, "row_index": i, "uid": inst["uid"], "trial": t,
                    "eval_py_question_id": row.get("question_id"),
                    "join": "positional; eval.py's question_id is the dataframe row number, not the uid",
                    "arm": a.arm, "results_file": str(res),
                    "pred": preds[t],
                    "raw_answer": (raws[t] if t < len(raws) else None),
                    "upstream_exact_match": (row.get("exact_match") or [None])[t]
                                            if isinstance(row.get("exact_match"), list) else None,
                    "upstream_f1": (row.get("f1_score") or [None])[t]
                                   if isinstance(row.get("f1_score"), list) else None,
                }
                vf.write(json.dumps(v, ensure_ascii=False, default=str) + "\n")
                per_trial.setdefault(t, []).append(v)
                if t == (a.trial if a.trial is not None else 0):
                    verdicts.append(v)
                print(f"  [{i:3d}] uid {inst['uid']:5s} t{t} {ir['answer_type']:16s} "
                      f"gold={str(ir['answer'])[:28]:28s} EM={v['metrics']['exact_match']} "
                      f"f1={v['metrics']['f1']:.3f} "
                      f"upstream_EM={v['comparator_run']['upstream_exact_match']}", flush=True)

    # aggregate() returns the evaluator's verdict shape -- {correct, score, metrics{...}, detail} --
    # and the headline lives in metrics. Everything this scorer adds goes under one top-level key so
    # nothing it writes can be mistaken for a number the evaluator produced.
    agg = E.aggregate(verdicts)
    join = {
        "join": ("positional: results row i == --row_indexes[i]; asserted against eval.py's own "
                 "question_id renumbering (idx+1) and against the released gold on every row"),
        "ids": ids,
        "uids": [A.load_instance(i)["uid"] for i in ids],
        "eval_py_question_ids": [str(i + 1) for i in ids],
        "arm": a.arm,
        "results_file": str(res),
        "trials_scored": sorted(per_trial),
        "headline_trial": a.trial if a.trial is not None else 0,
        "scored_by": "sota_agents/crit/score.py",
    }
    if len(per_trial) > 1:
        join["exact_match_by_trial"] = {
            str(t): round(100.0 * sum(1 for v in vs if v["metrics"]["exact_match"]) / len(vs), 4)
            for t, vs in sorted(per_trial.items())}
    agg["comparator_join"] = join
    # upstream's own two floats, for comparison and never as the headline
    up = [v["comparator_run"]["upstream_exact_match"] for v in verdicts]
    upf = [v["comparator_run"]["upstream_f1"] for v in verdicts]
    agg["upstream_reported"] = {
        "exact_match_pct": (round(100.0 * sum(1 for x in up if x) / len([x for x in up if x is not None]), 4)
                            if any(x is not None for x in up) else None),
        "f1_pct": (round(100.0 * sum(x for x in upf if x is not None)
                         / len([x for x in upf if x is not None]), 4)
                   if any(x is not None for x in upf) else None),
        "note": ("eval.py's own is_correct over the same predictions, on ITS denominator. Not the "
                 "headline: pii rows score None there (eval.py:743-744) -- though with this "
                 "loader eval.py:465 hard-codes pii=False, so on the staged data nothing is "
                 "dropped and the two denominators coincide."),
    }
    a.out.with_suffix(".aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False, default=str))
    # One record per instance in the common shape of the comparison system (the reported trial).
    with a.out.open("w", encoding="utf-8") as sf:
        for v in verdicts:
            cr = v["comparator_run"]
            sf.write(json.dumps({"id": cr["row_index"], "uid": cr["uid"], "score": v["score"],
                                 "correct": v["correct"], "answer": cr["pred"],
                                 "f1": v["metrics"]["f1"]}, ensure_ascii=False, default=str) + "\n")
    M = agg.get("metrics") or {}
    print(json.dumps({"n": M.get("n"), "exact_match_score": M.get("exact_match_score"),
                      "f1": M.get("f1"), "arm": a.arm,
                      "exact_match_unshaped_score": M.get("exact_match_unshaped_score"),
                      "by_answer_type": {k: v.get("exact_match")
                                         for k, v in (M.get("by_answer_type") or {}).items()},
                      "floor_constant_yes_released": M.get("floor_constant_yes_released"),
                      "upstream_reported_em": agg["upstream_reported"]["exact_match_pct"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
