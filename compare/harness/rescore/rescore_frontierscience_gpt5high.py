#!/usr/bin/env python3
"""Put every FrontierScience answer set on ONE judge: the benchmark's own protocol, GPT-5 at HIGH reasoning effort.

    python -m compare.harness.rescore.rescore_frontierscience_gpt5high --out DIR \
        --codex-job LABEL=<job dir> [--codex-job LABEL2=<job dir> ...] [--agent-runs <dir of FrontierAgent runs>] \
        [--instances <materialized instances>] [-n 4] [--only-set LABEL|comparator]

WHY. Answer sets that were judged by different judges cannot be compared: a coding-agent job is judged in its
container by whatever judge the verifier was given, and FrontierAgent's own harness writes its own rubric
score. The benchmark's paper (arXiv 2601.21165, section 2.3) grades with "GPT-5 at high reasoning effort" and
counts 7 of 10 points or more as a success (section 3.1). This script runs the benchmark's own `evaluator.py`
(benchmarks/frontierscience_research: the rubric judge prompt, its SCORE:/REASON: parser, the >= 7/10 cut)
on every set with FRONTIERSCIENCE_JUDGE_MODEL=gpt-5 and FRONTIERSCIENCE_JUDGE_EFFORT=high. One protocol
difference stays: the benchmark's paper averages 30 independent trials per task; every set here has one.

Rubric and problem come from the materialized instance (`instance_result.json`, what the emitter wrote into
the task's gold). A coding agent's answers are `verifier/detail.json:answer`; FrontierAgent's are its
`final_answer.txt` in the run the id counts in (the first run, by file time, that wrote a non-empty answer
for that id; a later run of the same id is judged too, as `extra`, and is not counted).
"""
import argparse, concurrent.futures as cf, glob, importlib.util, json, os, re, sys

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from compare import paths  # noqa: E402

SLUG = "frontierscience_research"
SPEC = str(paths.benchmark_dir(SLUG))
GEN = str(paths.INSTANCES / SLUG / "_cmp" / "variables")
CMP = str(paths.RUNS / "frontieragent")
WANT = {"FRONTIERSCIENCE_JUDGE_MODEL": "gpt-5", "FRONTIERSCIENCE_JUDGE_EFFORT": "high"}


def items(codex_jobs, cmp_dir):
    for label, job in codex_jobs:
        for td in sorted(glob.glob(os.path.join(job, "frontierscience_research-*"))):
            i = int(re.match(r"frontierscience_research-(\d+)__", os.path.basename(td)).group(1))
            try:
                ans = json.load(open(os.path.join(td, "verifier", "detail.json"))).get("answer") or {}
            except Exception:
                ans = {}
            yield label, i, os.path.basename(td), "counted", ans
    runs = {}
    for f in glob.glob(f"{cmp_dir}/*/results/trials/*/agent/final_answer.txt") + \
             glob.glob(f"{cmp_dir}/*/results/trials/*/final_answer.txt"):
        if os.path.getsize(f) == 0:
            continue
        tid = int(f.split("/trials/")[1].split("/")[0])
        runs.setdefault(tid, []).append((os.path.getmtime(f), f))
    for tid, fs in sorted(runs.items()):
        fs.sort()
        for k, (_, f) in enumerate(fs):
            role = "counted" if k == 0 else "extra"
            run = os.path.relpath(f, cmp_dir).split("/")[0]
            yield "comparator", tid, run, role, {"solution": open(f, errors="replace").read()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--codex-job", action="append", default=[], metavar="LABEL=DIR",
                    help="a coding-agent job directory and the name of its answer set; repeatable")
    ap.add_argument("--agent-runs", default=CMP,
                    help="directory of FrontierAgent runs (<run>/results/trials/<id>/[agent/]final_answer.txt); "
                         "default $COMPARE_WORK/runs/frontieragent")
    ap.add_argument("--instances", default=GEN,
                    help="materialized instances (instance_<n>/instance_result.json); default "
                         "$COMPARE_WORK/instances/frontierscience_research/_cmp/variables")
    ap.add_argument("-n", type=int, default=4)
    ap.add_argument("--only-set", default=None)
    ap.add_argument("--limit", type=int, default=None, help="probe: grade only the first N items of each set")
    a = ap.parse_args()
    for k, v in WANT.items():
        if os.environ.get(k) != v:
            sys.exit(f"refusing: {k} must be {v!r}, got {os.environ.get(k)!r}")
    codex_jobs = []
    for v in a.codex_job:
        label, _, job = v.partition("=")
        if not label or not job or label == "comparator":
            sys.exit(f"--codex-job {v!r} is not LABEL=DIR")
        codex_jobs.append((label, job))
    sys.path.insert(0, SPEC)
    spec = importlib.util.spec_from_file_location("evaluator", f"{SPEC}/evaluator.py")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    todo, seen = [], {}
    for it in items(codex_jobs, a.agent_runs):
        if a.only_set and it[0] != a.only_set:
            continue
        seen[it[0]] = seen.get(it[0], 0) + 1
        if a.limit and seen[it[0]] > a.limit:
            continue
        todo.append(it)
    os.makedirs(os.path.join(a.out, "records"), exist_ok=True)

    def grade(it):
        label, i, name, role, ans = it
        outp = os.path.join(a.out, "records", f"{label}__{name}__{i}.json")
        if os.path.exists(outp):
            old = json.load(open(outp))
            if ((old.get("record") or {}).get("metrics") or {}).get("stage") != "preflight":
                return old
        ir = json.load(open(f"{a.instances}/instance_{i}/instance_result.json", encoding="utf-8"))
        rec = ev.evaluate("/nonexistent", ans, ir, instance_index=i)
        out = {"set": label, "instance": i, "source": name, "role": role, "record": rec}
        json.dump(out, open(outp, "w"), ensure_ascii=False, indent=1)
        return out

    with cf.ThreadPoolExecutor(a.n) as pool:
        rows = list(pool.map(grade, todo))
    summ = {}
    for label in [l for l, _ in codex_jobs] + ["comparator"]:
        rr = [r for r in rows if r["set"] == label and r["role"] == "counted"]
        graded = [r for r in rr if (r["record"].get("metrics") or {}).get("stage") != "preflight"]
        summ[label] = {"n": len(rr), "n_graded": len(graded),
                       "success_rate": round(sum(1 for r in graded if r["record"]["correct"]) / len(graded), 4) if graded else None,
                       "mean_points_out_of_10": round(sum(r["record"]["metrics"]["points_out_of_10"] for r in graded) / len(graded), 3) if graded else None}
    json.dump({"judge": WANT, "protocol_note": "the benchmark's paper averages 30 trials per task; here k=1 per set",
               "sets": summ}, open(os.path.join(a.out, "aggregate.json"), "w"), indent=1)
    print(json.dumps(summ, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
