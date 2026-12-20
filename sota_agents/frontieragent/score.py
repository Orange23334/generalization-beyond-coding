#!/usr/bin/env python3
"""Score FrontierAgent's FrontierScience-Research answers with the benchmark's own evaluator.

    score.py --benchmark frontierscience_research --run <dir> --out <scores.jsonl> [-n 4] [--instances DIR]

The instrument is the one the paper uses for the coding agent and for FrontierAgent alike: the
benchmark's `evaluator.py` (rubric judge prompt, SCORE:/REASON: parser, success at >= 7/10) with
FRONTIERSCIENCE_JUDGE_MODEL=gpt-5 and FRONTIERSCIENCE_JUDGE_EFFORT=high. Both variables must be set
to exactly these values; the script refuses otherwise (`--any-judge` lifts the refusal for a
deliberate run on another judge, which is then not the paper's instrument). One protocol
difference from the benchmark's paper is stated, not hidden: it averages 30 independent trials per
task; every agent here has one.

Inputs.
  --run        a run directory written by run.sh, or a directory of such run directories (one per
               question). FrontierAgent's answer is `results/trials/<id>/agent/final_answer.txt`.
               Each instance gets one attempt: when an id has several answers under --run, the first
               one written (the first completed attempt, by file time) is the counted answer, and
               any later one is graded as `extra` and never counted (the rule of
               compare/harness/rerun/merge_scores.py for the coding agent).
  --instances  the benchmark's materialized instances (default: $COMPARE_WORK/instances/<slug>/_cmp/variables,
               where compare/harness/materialize.py writes them);
               problem and rubric are read from `instance_<id>/instance_result.json`, the text the
               coding agent's task was built from. The copy inside FrontierAgent's own dataset is
               not used: its rubric text ends with one more newline, which would change the judge
               prompt.

Outputs. `<scores.jsonl>`: one line per instance with a counted answer (id, score, correct, answer,
points_out_of_10, source, status). Beside it `<scores>_records/` (the evaluator's full verdict per
graded answer; a finished verdict is reused, a preflight verdict is graded again) and
`<scores>.aggregate.json`. An instance without a non-empty answer has no line. Every graded answer
costs one judge call, so run this inside the metered environment (`score --metered`). With FRONTIERSCIENCE_EVALUATOR_MODE=preflight the evaluator makes no call (a dry run
of the plumbing); such lines carry status "preflight" and no score.
"""
import argparse, concurrent.futures as cf, glob, importlib.util, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compare import paths  # noqa: E402

SLUG = "frontierscience_research"
WANT = {"FRONTIERSCIENCE_JUDGE_MODEL": "gpt-5", "FRONTIERSCIENCE_JUDGE_EFFORT": "high"}


def items(run):
    runs = {}
    for f in glob.glob(f"{run}/*/results/trials/*/agent/final_answer.txt") + \
             glob.glob(f"{run}/*/results/trials/*/final_answer.txt") + \
             glob.glob(f"{run}/results/trials/*/agent/final_answer.txt") + \
             glob.glob(f"{run}/results/trials/*/final_answer.txt"):
        if os.path.getsize(f) == 0:
            continue
        tid = int(f.split("/trials/")[1].split("/")[0])
        runs.setdefault(tid, []).append((os.path.getmtime(f), f))
    for tid, fs in sorted(runs.items()):
        fs.sort()
        for k, (_, f) in enumerate(fs):
            role = "counted" if k == 0 else "extra"
            name = os.path.relpath(f, run).split("/")[0]
            if name == "results":
                name = os.path.basename(run)
            yield "comparator", tid, name, role, {"solution": open(f, errors="replace").read()}


def instance_file(root, i):
    """The benchmark's instance_result.json of instance i under the materialized-instances folder."""
    p = os.path.join(root, f"instance_{i}", "instance_result.json")
    if os.path.isfile(p):
        return p
    sys.exit(f"refusing: no instance_result.json for instance {i} under {root} "
             "(materialize the benchmark first, or pass --instances)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=4)
    ap.add_argument("--instances", default=None)
    ap.add_argument("--evaluator-dir", default=None, help="folder holding evaluator.py (default: benchmarks/<slug>)")
    ap.add_argument("--limit", type=int, default=None, help="grade only the first N answers")
    ap.add_argument("--any-judge", action="store_true", help="do not insist on gpt-5 at high effort")
    a = ap.parse_args()
    if a.benchmark != SLUG:
        sys.exit(f"refusing: this recipe scores {SLUG} only, got {a.benchmark!r}")
    if not a.any_judge:
        for k, v in WANT.items():
            if os.environ.get(k) != v:
                sys.exit(f"refusing: {k} must be {v!r}, got {os.environ.get(k)!r}")
    SPEC = a.evaluator_dir or str(paths.benchmark_dir(SLUG))
    GEN = a.instances or str(paths.INSTANCES / SLUG / "_cmp" / "variables")
    sys.path.insert(0, SPEC)
    spec = importlib.util.spec_from_file_location("evaluator", f"{SPEC}/evaluator.py")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    todo, seen = [], {}
    for it in items(a.run.rstrip("/")):
        seen[it[0]] = seen.get(it[0], 0) + 1
        if a.limit and seen[it[0]] > a.limit:
            continue
        todo.append(it)
    if not todo:
        sys.exit(f"refusing: no non-empty final_answer.txt under {a.run}")
    have = {it[1] for it in todo}
    for d in sorted(glob.glob(f"{a.run.rstrip('/')}/*/results/trials/*") + glob.glob(f"{a.run.rstrip('/')}/results/trials/*")):
        if os.path.isdir(d) and os.path.basename(d).isdigit() and int(os.path.basename(d)) not in have:
            print(f"WARNING: trial {d} has no non-empty final answer; instance {os.path.basename(d)} gets no score line",
                  file=sys.stderr)
    base = a.out[:-len(".jsonl")] if a.out.endswith(".jsonl") else a.out
    recdir = base + "_records"
    os.makedirs(recdir, exist_ok=True)

    def grade(it):
        label, i, name, role, ans = it
        outp = os.path.join(recdir, f"{label}__{name}__{i}.json")
        if os.path.exists(outp):
            old = json.load(open(outp))
            if ((old.get("record") or {}).get("metrics") or {}).get("stage") != "preflight":
                old["role"] = role      # the role follows the current selection, not the one of the run that wrote the file
                return old
        ir = json.load(open(instance_file(GEN, i), encoding="utf-8"))
        rec = ev.evaluate("/nonexistent", ans, ir, instance_index=i)
        out = {"set": label, "instance": i, "source": name, "role": role, "record": rec}
        json.dump(out, open(outp, "w"), ensure_ascii=False, indent=1)
        return out

    with cf.ThreadPoolExecutor(a.n) as pool:
        rows = list(pool.map(grade, todo))
    summ = {}
    for label in ("comparator",):
        rr = [r for r in rows if r["set"] == label and r["role"] == "counted"]
        graded = [r for r in rr if (r["record"].get("metrics") or {}).get("stage") != "preflight"]
        summ[label] = {"n": len(rr), "n_graded": len(graded),
                       "success_rate": round(sum(1 for r in graded if r["record"]["correct"]) / len(graded), 4) if graded else None,
                       "mean_points_out_of_10": round(sum(r["record"]["metrics"]["points_out_of_10"] for r in graded) / len(graded), 3) if graded else None}
    json.dump({"judge": {k: os.environ.get(k) for k in WANT},
               "protocol_note": "the benchmark's paper averages 30 trials per task; here k=1 per agent",
               "sets": summ}, open(Path(a.out).with_suffix(".aggregate.json"), "w"), indent=1)
    answers = {(it[1], it[2]): it[4]["solution"] for it in todo}
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in sorted((r for r in rows if r["role"] == "counted"), key=lambda r: r["instance"]):
            rec = r["record"]; m = rec.get("metrics") or {}
            pre = m.get("stage") == "preflight"
            fh.write(json.dumps({
                "id": r["instance"],
                "score": None if pre else rec["score"],
                "correct": None if pre else bool(rec["correct"]),
                "answer": answers[(r["instance"], r["source"])],
                "points_out_of_10": m.get("points_out_of_10"),
                "source": r["source"],
                "status": "preflight" if pre else "scored",
                "detail": rec.get("detail"),
            }, ensure_ascii=False) + "\n")
    print(json.dumps(summ, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
