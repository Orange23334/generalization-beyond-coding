#!/usr/bin/env python3
"""Score an EnSI-RAG OOLONG STRICT query-wise run on the OOLONG official checker.
Deterministic: no model call, no network, no write into the run's work dir.

    score.py --benchmark oolong --run <run dir> --out <scores.jsonl>
    # work dir and slice come from the run's config.yaml, the ids from <run>/ids.json

WHY THIS INSTRUMENT. EnSI-RAG's published OOLONG score is on the soft LLM judge of the SLIDERS
protocol, which upstream's 04_score_oolong.py runs. The coding agent is scored by the OOLONG
official checker of the benchmark folder (benchmarks/oolong/evaluator.py): exact match on labels /
users / comparisons, date equality on dates, 0.75 ** |gold - pred| on numerics. Those are two
instruments. This scorer puts every EnSI-RAG final answer through the benchmark's evaluate(),
exactly as the coding agent's answer goes through it.

THE ANSWER SHAPE, AND WHY NOTHING IS NORMALISED HERE.

  coding agent  the task's checker reads the answer file into `final_kwargs` (a dict, in practice
                {"answer": "<one line>"}) and calls evaluator.evaluate(workspace, final_kwargs, gold,
                instance_index=idx); the evaluator takes the first of answer / final_answer /
                response / output and str()s it.
  EnSI-RAG      upstream stores predicted_answer = normalize_space(<the answer model's text>), a
                whitespace collapse upstream applies before anything scores it, and exactly the
                string its own scorer grades. Its answer prompt asks for one line in
                "Label: <label>" / "User: <user_id>" / "Date: <date>" / "Answer: <...>" form.
  here          fk = {"answer": prediction["predicted_answer"]}; E.evaluate(scratch, fk, ir, instance_index=i)
                -- the same key, the same function, the same instance_result the benchmark's
                dataset_adapter builds for that index. No prefix is added or stripped, no case is
                folded, no number is extracted.

ID SPACES, ALIGNED BY VALUE OR REFUSED.

  instance id          benchmark instance index i, <run>/ids.json
  EnSI-RAG query       selected_query_index i, <work>/predictions/query_%06d.json -- the index AFTER
                       the context_len filter over the offline slice; step 0 rewrites the row's
                       source_split_index to the line index, so run.sh recorded the TRUE split
                       index per id in <run>/inputs/source_split_index.json
  benchmark instance   dataset_adapter.load_instance(i): row i of its cache, the first 192 at
                       context_len 262144 in test-split order

For every id the scorer demands, by value: slice row i == prediction row (id, question, answer,
context_window_id); run.sh's true source_split_index == the slice row's == the benchmark row's;
run.sh's expected_selection == what the container's selcheck recorded == the slice; benchmark
instance_result (answer text, id, context_window_id, dataset, answer_type, task_group, row_index,
condition labels_off) == slice; benchmark context text == slice context text; every prediction
stamped strict_querywise with the models of the config. Any disagreement REFUSES the id: it gets no
score (score null in the output), it is counted in n_refused, and the exit status is 2 with the
aggregate marked INCOMPLETE. A refused id is never repaired.

WRITTEN: <out> (one line per id: id, score, correct, answer, verdict), <out stem>.alignment.jsonl
(the per-id proof, with every source's value), <out stem>.aggregate.json (the benchmark's
aggregate() plus per-window / per-answer-type / per-dataset / per-task-group means); for
scores.jsonl these are scores.alignment.jsonl and scores.aggregate.json.

The interpreter must have dateutil (the benchmark evaluator imports it) and pyarrow (the benchmark
dataset_adapter reads its cache); the cache must already exist, because this scorer refuses to let
dataset_adapter fetch it (no network).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
try:
    from compare import paths
except ImportError:                                   # started as a file, outside `python -m compare`
    sys.path.insert(0, str(HERE.parents[2]))
    from compare import paths

SPEC = paths.benchmark_dir("oolong")



class Refused(Exception):
    """The data is not what the run claims it is. Say so with the values; do not repair it."""


# ------------------------------------------------------------------------------------ loading

def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    # split on "\n" only: str.splitlines() also breaks on U+2028 / U+001C.. inside the context strings
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def parse_simple_yaml(path: Path) -> dict:
    """The run's config is flat `key: value` blocks at 2-space indents (list items are dropped).
    PyYAML is not in every interpreter; this reads exactly the shape make_config.py writes."""
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    last: tuple[dict, str] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.lstrip().startswith("#") or not raw.strip():
            continue
        line = raw.rstrip()
        if line.lstrip().startswith("- "):
            if last is not None:                      # a list block under the last empty key
                parent, key = last
                if parent[key] == {}:
                    parent[key] = []
                    stack.pop()
                if isinstance(parent[key], list):
                    parent[key].append(line.lstrip()[2:].strip().strip("'\""))
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, value = line.strip().partition(":")
        value = value.split(" #", 1)[0].strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if value == "":
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
            last = (parent, key)
            continue
        last = None
        if value in ("null", "~"):
            parsed = None
        elif value in ("true", "false"):
            parsed = value == "true"
        else:
            try:
                parsed = int(value)
            except ValueError:
                parsed = value.strip("'\"")
        parent[key] = parsed
    return root


# ------------------------------------------------------------------------------ expected ids

def expected_ids(run: Path) -> tuple[list[int], list[str]]:
    doc = read_json(run / "ids.json")
    ids = [int(x) for x in (doc["ids"] if isinstance(doc, dict) else doc)]
    sources: list[tuple[str, set[int]]] = [("ids.json", set(ids))]
    rs = run / "run_summary.json"
    if rs.exists():
        sources.append(("run_summary.json ids", {int(x) for x in str(read_json(rs)["ids"]).split(",")}))
    for name in ("expected_selection.json", "source_split_index.json"):
        p = run / "inputs" / name
        if p.exists():
            d = read_json(p)
            keys = d["map"].keys() if name == "source_split_index.json" else d.keys()
            sources.append((f"inputs/{name}", {int(x) for x in keys}))
    notes = []
    base_name, base = sources[0]
    for name, other in sources[1:]:
        if other != base:
            raise Refused(f"the sources for the expected id set disagree:\n  {base_name}: n={len(base)} {sorted(base)}"
                          f"\n  {name}: n={len(other)} {sorted(other)}")
        notes.append(f"{name} agrees (n={len(other)})")
    return ids, notes


# --------------------------------------------------------------------------------- alignment

def _sha16(text) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def align_one(i: int, *, pred: dict, pred_path: Path, slice_row: dict, spec_row: dict, inst: dict,
              launcher_ssi: dict, expected_sel: dict, selcheck: dict | None, E, sig_want: dict) -> dict:
    """Every source's value for id i, and the list of disagreements. Empty list == aligned."""
    ir = inst["instance_result"]
    gold_parsed = str(E._parse_gold(str(ir["answer"])))
    rec = {
        "id": i,
        "prediction_file": pred_path.name,
        "pred": {"selected_query_index": pred.get("selected_query_index"), "id": pred.get("id"),
                 "context_window_id": str(pred.get("context_window_id")), "gold_answer": pred.get("gold_answer"),
                 "row_answer": (pred.get("row") or {}).get("answer"), "answer_type": pred.get("answer_type"),
                 "dataset": pred.get("dataset"), "task_group": pred.get("task_group"),
                 "qa_execution_mode": pred.get("qa_execution_mode"), "qa_signature": pred.get("qa_signature"),
                 "question_sha": _sha16(pred.get("question"))},
        "slice": {"selected_query_index": slice_row.get("selected_query_index"), "id": slice_row.get("id"),
                  "source_split_index": slice_row.get("source_split_index"),
                  "context_window_id": str(slice_row.get("context_window_id")), "answer": slice_row.get("answer"),
                  "answer_type": slice_row.get("answer_type"), "dataset": slice_row.get("dataset"),
                  "task_group": slice_row.get("task_group"),
                  "question_sha": _sha16(slice_row.get("question")), "context_sha": _sha16(slice_row.get("context_window_text"))},
        "launcher": {"true_source_split_index": launcher_ssi.get(str(i)),
                     "expected_selection": expected_sel.get(str(i)),
                     "selcheck": selcheck},
        "spec": {"row_index": ir.get("row_index"), "id": ir.get("id"), "source_split_index": spec_row.get("source_split_index"),
                 "context_window_id": str(ir.get("context_window_id")), "answer": ir.get("answer"),
                 "answer_parsed": gold_parsed, "answer_type": ir.get("answer_type"), "dataset": ir.get("dataset"),
                 "task_group": ir.get("task_group"), "condition": ir.get("condition"),
                 "question_sha": _sha16(inst.get("question")), "context_sha": _sha16(inst.get("context"))},
    }
    P, S, L, X = rec["pred"], rec["slice"], rec["launcher"], rec["spec"]
    bad: list[str] = []

    def eq(label, a, b):
        if str(a) != str(b):
            bad.append(f"{label}: {a!r} != {b!r}")

    # prediction file <-> its own claims, and the strict-mode / backbone stamps upstream's scorer needs
    eq("pred.selected_query_index vs filename", P["selected_query_index"], i)
    eq("pred.gold_answer vs pred.row.answer", P["gold_answer"], P["row_answer"])
    if P["qa_execution_mode"] != "strict_querywise":
        bad.append(f"pred.qa_execution_mode is {P['qa_execution_mode']!r}, not strict_querywise")
    sig = P["qa_signature"] or {}
    for k, v in sig_want.items():
        if sig.get(k) != v:
            bad.append(f"pred.qa_signature.{k} is {sig.get(k)!r}, config says {v!r}")
    # prediction <-> row i of the offline slice
    eq("slice.selected_query_index", S["selected_query_index"], i)
    eq("pred.id vs slice.id", P["id"], S["id"])
    eq("pred.question vs slice.question", P["question_sha"], S["question_sha"])
    eq("pred.gold_answer vs slice.answer", P["gold_answer"], S["answer"])
    eq("pred.context_window_id vs slice", P["context_window_id"], S["context_window_id"])
    # run.sh's record <-> slice (the true split index of the dataset, and what the container checked before paying)
    eq("launcher.true_source_split_index vs slice.source_split_index", L["true_source_split_index"], S["source_split_index"])
    es = L["expected_selection"] or {}
    for k in ("id", "context_window_id", "answer_type", "dataset", "task_group"):
        eq(f"launcher.expected_selection.{k} vs slice", es.get(k), S[k])
    if selcheck is None:
        bad.append("no selection_check.jsonl receipt for this query (the container's pre-payment check)")
    else:
        eq("selcheck.id vs slice.id", selcheck.get("id"), S["id"])
        eq("selcheck.context_window_id vs slice", selcheck.get("context_window_id"), S["context_window_id"])
    # benchmark instance i <-> slice row i (the coding agent's gold and context are the benchmark's)
    eq("spec.row_index", X["row_index"], i)
    eq("spec.id vs slice.id", X["id"], S["id"])
    eq("spec.source_split_index vs launcher.true_source_split_index", X["source_split_index"], L["true_source_split_index"])
    eq("spec.answer vs slice.answer (gold text)", X["answer"], S["answer"])
    eq("spec.context_window_id vs slice", X["context_window_id"], S["context_window_id"])
    eq("spec.answer_type vs slice", X["answer_type"], S["answer_type"])
    eq("spec.dataset vs slice", X["dataset"], S["dataset"])
    eq("spec.task_group vs slice", X["task_group"], S["task_group"])
    eq("spec.question vs slice.question", X["question_sha"], S["question_sha"])
    eq("spec.context vs slice.context_window_text", X["context_sha"], S["context_sha"])
    if X["condition"] != "labels_off":
        bad.append(f"spec.condition is {X['condition']!r}, not labels_off")
    rec["mismatches"] = bad
    rec["aligned"] = not bad
    return rec


# -------------------------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.959964) -> dict:
    if n == 0:
        return {"p": None, "lo": None, "hi": None}
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"k": k, "n": n, "p": round(p, 6), "lo": round(centre - half, 6), "hi": round(centre + half, 6)}


def breakdown(rows: list[dict], key, score="score", correct="correct") -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault(str(key(r)), []).append(r)
    return {k: {"n": len(v), "mean_score": round(sum(float(r[score]) for r in v) / len(v), 4),
                "exact_match": round(sum(1 for r in v if r[correct]) / len(v), 4),
                "exact_match_n": sum(1 for r in v if r[correct])}
            for k, v in sorted(out.items())}


# -------------------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=["oolong"], default="oolong")
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--work", type=Path, default=None, help="default: config.yaml paths.work_dir")
    ap.add_argument("--config", type=Path, default=None, help="default: <run>/config.yaml")
    ap.add_argument("--slice", type=Path, default=None, help="default: config.yaml dataset.local_jsonl")
    ap.add_argument("--scratch", type=Path, default=None, help="tempdir for evaluate()'s workspace arg")
    a = ap.parse_args()

    run = a.run.resolve()
    config_path = (a.config or run / "config.yaml").resolve()
    for p in (run, config_path, run / "ids.json"):
        if not p.exists():
            raise Refused(f"missing: {p}")
    cfg = parse_simple_yaml(config_path)
    work = (a.work or Path(cfg["paths"]["work_dir"])).resolve()
    slice_path = (a.slice or Path(cfg["dataset"]["local_jsonl"])).resolve()
    out = a.out.resolve()
    if str(out).startswith(str(work) + os.sep):
        raise Refused(f"refusing to write inside the work dir: {out}")
    scratch = a.scratch or Path(tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)

    # --- the instrument: the benchmark's own evaluator and dataset_adapter, no network -------------
    A = _load(SPEC / "dataset_adapter.py", "oolong_adapter")
    E = _load(SPEC / "evaluator.py", "oolong_evaluator")
    parquet = A._cache_path()
    if not parquet.exists():
        raise Refused(f"{parquet} is missing; dataset_adapter would fetch huggingface.co and this scorer makes no network call")
    prov_files = {str(p): sha256_file(p) for p in (SPEC / "evaluator.py", SPEC / "dataset_adapter.py", parquet)}

    # --- the operating point the predictions must carry ---------------------------------------------
    models = cfg["models"]
    sig_want = {"execution_mode": "strict_querywise",
                "record_extractor_model": models["record_extractor"]["model"],
                "answer_model": models["answer"]["model"],
                "retrieval_strategy": (cfg.get("embedding") or {}).get("retrieval_strategy", "all_records")}

    # --- expected ids, every record of them agreeing -------------------------------------------------
    ids, id_notes = expected_ids(run)

    # --- the offline slice: sha pinned by run.sh's record --------------------------------------------
    ssi_doc = read_json(run / "inputs" / "source_split_index.json")
    got_sha = sha256_file(slice_path)
    if got_sha != ssi_doc["sha256"]:
        raise Refused(f"slice sha256 {got_sha} != the recorded {ssi_doc['sha256']}")
    if str(slice_path) != ssi_doc["source"]:
        raise Refused(f"slice path {slice_path} is not the recorded {ssi_doc['source']}")
    slice_rows = read_jsonl(slice_path)
    if len(slice_rows) != A.N_ROWS:
        raise Refused(f"slice has {len(slice_rows)} rows, the benchmark expects {A.N_ROWS}")
    expected_sel = read_json(run / "inputs" / "expected_selection.json")
    selchecks: dict[int, dict] = {}
    sc_path = run / "selection_check.jsonl"
    if sc_path.exists():
        for r in read_jsonl(sc_path):
            selchecks[int(r["query"])] = r
    spec_rows = A._rows()

    # --- per id: align, then score on the one instrument --------------------------------------------
    verdicts, alignment, refused = [], [], []
    by_id: dict[int, dict] = {}
    for i in ids:
        pred_path = work / "predictions" / f"query_{i:06d}.json"
        if not pred_path.exists():
            refused.append({"id": i, "mismatches": [f"no prediction file {pred_path}"]})
            continue
        pred = read_json(pred_path)
        inst = A.load_instance(i)
        rec = align_one(i, pred=pred, pred_path=pred_path, slice_row=slice_rows[i], spec_row=spec_rows[i], inst=inst,
                        launcher_ssi=ssi_doc["map"], expected_sel=expected_sel, selcheck=selchecks.get(i),
                        E=E, sig_want=sig_want)
        ir = inst["instance_result"]
        alignment.append(rec)
        if not rec["aligned"]:
            refused.append({"id": i, "mismatches": rec["mismatches"]})
            continue
        # EnSI-RAG's answer, the same shape as the coding agent's: {"answer": <text>}
        fk = {"answer": pred["predicted_answer"]}
        v = E.evaluate(str(scratch), fk, ir, instance_index=i)
        v["comparator_run"] = {
            "system": "EnSI-RAG", "instance": i, "selected_query_index": pred.get("selected_query_index"),
            "id": pred.get("id"), "true_source_split_index": ssi_doc["map"][str(i)],
            "context_window_id": str(pred.get("context_window_id")), "dataset": pred.get("dataset"),
            "answer_type": pred.get("answer_type"), "task_group": pred.get("task_group"),
            "predicted_answer": pred.get("predicted_answer"), "gold_answer": pred.get("gold_answer"),
            "num_records": pred.get("num_records"), "qa_execution_mode": pred.get("qa_execution_mode"),
            "qa_signature": pred.get("qa_signature"), "prediction_file": str(pred_path),
            "final_kwargs_passed": fk, "normalisation_by_this_adapter": "none",
        }
        verdicts.append(v)
        by_id[i] = v

    # --- write --------------------------------------------------------------------------------------
    out.parent.mkdir(parents=True, exist_ok=True)
    refused_by_id = {r["id"]: r["mismatches"] for r in refused}
    with out.open("w", encoding="utf-8") as fh:
        for i in ids:
            if i in by_id:
                v = by_id[i]
                line = {"id": i, "score": float(v["score"]), "correct": None,
                        "answer": v["comparator_run"]["predicted_answer"], "exact": bool(v["correct"]), "verdict": v}
            else:
                line = {"id": i, "score": None, "correct": None, "answer": None, "refused": refused_by_id.get(i)}
            fh.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
    with out.with_suffix(".alignment.jsonl").open("w", encoding="utf-8") as fh:
        for r in alignment:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    status = "COMPLETE" if not refused and len(verdicts) == len(ids) else "INCOMPLETE"
    agg = E.aggregate(verdicts) if verdicts else None
    scored_ids = [v["metrics"]["instance_index"] for v in verdicts]
    n = len(verdicts)
    mean_score = round(sum(float(v["score"]) for v in verdicts) / n, 6) if n else None
    n_exact = sum(1 for v in verdicts if v["correct"])

    def cm(v):
        return v["comparator_run"]

    aggregate = {
        "status": status,
        "instrument": {
            "name": "OOLONG official checker, as benchmarks/oolong/evaluator.py (abertsch72/oolong @0bb7eabe src/eval/eval_helpers.py::synth_process_response)",
            "rule": "exact match on labels/users/comparisons (substring rule for the three comparison wordings), dateutil equality on dates, 0.75 ** |gold - pred| on numerics; condition labels_off",
            "NOT": "the SLIDERS soft LLM judge that EnSI-RAG's published score is on",
            "normalisation_by_this_adapter": "none",
        },
        "ids": {"expected_n": len(ids), "expected": sorted(ids), "sources_agreeing": id_notes,
                "scored_n": n, "scored": sorted(scored_ids), "n_refused": len(refused), "refused": refused},
        "score": {"mean_partial_credit": mean_score, "mean_partial_credit_pct": None if mean_score is None else round(100 * mean_score, 4),
                  "exact_match_n": n_exact, "exact_match_rate": round(n_exact / n, 6) if n else None,
                  "exact_match_wilson95": wilson(n_exact, n), "n": n},
        "spec_aggregate": agg,
        "by_context_window": breakdown(verdicts, lambda v: cm(v)["context_window_id"]),
        "by_answer_type": breakdown(verdicts, lambda v: cm(v)["answer_type"]),
        "by_dataset": breakdown(verdicts, lambda v: cm(v)["dataset"]),
        "by_task_group": breakdown(verdicts, lambda v: cm(v)["task_group"]),
        "operating_point": {"record_extractor": models["record_extractor"], "answer": models["answer"], "judge_(not_run_here)": models.get("judge"),
                            "numeric_extractor_(not_run_here)": models.get("numeric_extractor"),
                            "qa_signature_required": sig_want, "evaluation": cfg.get("evaluation"), "dataset": cfg.get("dataset")},
        "provenance": {"run": str(run), "work": str(work), "config": str(config_path), "slice": str(slice_path), "slice_sha256": got_sha,
                       "files": prov_files, "python": sys.version.split()[0],
                       "dateutil": getattr(__import__("dateutil"), "__version__", "?"), "pyarrow": getattr(__import__("pyarrow"), "__version__", "?"),
                       "model_calls_made_by_this_adapter": 0},
    }
    out.with_suffix(".aggregate.json").write_text(json.dumps(aggregate, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    # --- say it -------------------------------------------------------------------------------------
    print(f"=== ensi_rag score: {run.name} [{status}] ===")
    print(f"ids expected {len(ids)} | scored {n} | refused {len(refused)}")
    for r in refused:
        print(f"  REFUSED id {r['id']}:")
        for m in r["mismatches"]:
            print(f"    - {m}")
    if n:
        print(f"EnSI-RAG on the OOLONG official checker: mean partial credit {100*mean_score:.2f} ({n_exact}/{n} exact) over n={n}")
        print("  by window     : " + ", ".join(f"{k}:{v['mean_score']:.3f}(n={v['n']})" for k, v in aggregate['by_context_window'].items()))
        print("  by answer_type: " + ", ".join(f"{k.split('.')[-1]}:{v['mean_score']:.3f}(n={v['n']})" for k, v in aggregate['by_answer_type'].items()))
        print("  by dataset    : " + ", ".join(f"{k}:{v['mean_score']:.3f}(n={v['n']})" for k, v in aggregate['by_dataset'].items()))
    print(f"wrote {out} (+ .alignment.jsonl, .aggregate.json)")
    print("model calls made: 0")
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Refused as exc:
        print(f"\nREFUSED: {exc}", file=sys.stderr)
        raise SystemExit(2)
