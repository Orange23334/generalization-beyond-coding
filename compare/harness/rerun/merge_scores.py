#!/usr/bin/env python3
"""One number per benchmark for a coding agent: the benchmark's own aggregate() over the counted trials.

    python -m compare.harness.rerun.merge_scores --tasks <task set> --jobs JOB [JOB ...] [--ids FILE] [--out FILE]
                                                 [--agent codex|claude-code]

Each instance gets one attempt. A trial lost to infrastructure (`lib.is_infra`: the attempt never happened)
is run again on the same task id in a later job, so --jobs are given oldest first. Per task, the counted
trial is the FIRST one, in --jobs order, that was not lost to infrastructure; its in-container
`verifier/detail.json:evaluator_record` is what goes into the benchmark's own `aggregate()`, loaded from the
tasks' vendored tests/evaluator.py (asserted identical across tasks). A later trial of a task that already
has a counted trial is an extra attempt: it is never counted, and the task is listed under
`tasks_with_extra_attempts_ignored`. A task whose every trial was lost to infrastructure is listed and left
out; it is never scored as zero. --ids restricts to a sample (one task directory name per line). Cost is
that of every trial, the lost ones included: they were paid for.

With --agent codex (the default) a lost trial is `lib.is_infra` and the cost is `lib.trial_cost`. With
another agent both come from its adapter (`classify`, `read_trial`).
"""
import argparse, glob, hashlib, importlib.util, json, os, sys

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from compare.harness.rerun.lib import is_infra, task_of, trial_cost  # noqa: E402


def _rules(agent):
    """(lost(result, trial_dir), cost(result, trial_dir)) for a coding agent."""
    if agent == "codex":
        return is_infra, lambda r, td: trial_cost(r.get("agent_result") or {})
    from compare import coding_agents
    ad = coding_agents.get(agent)
    if ad is None:
        sys.exit(f"no adapter for agent {agent!r}; known: {', '.join(coding_agents.names())}")
    return (lambda r, td: ad.classify(td, r)[0] == "infra"), (lambda r, td: ad.read_trial(td)["cost_usd"] or 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--out")
    ap.add_argument("--agent", default="codex",
                    help="the coding agent whose trials these are (default codex); decides the rule for a lost "
                         "trial and the tariff")
    a = ap.parse_args()
    lost_fn, cost_fn = _rules(a.agent)
    want = None
    if a.ids:
        want = {l.strip() for l in open(a.ids) if l.strip()}
    tasks = sorted(d for d in os.listdir(a.tasks) if os.path.exists(f"{a.tasks}/{d}/tests/evaluator.py"))
    shas = {hashlib.sha256(open(f"{a.tasks}/{d}/tests/evaluator.py", "rb").read()).hexdigest() for d in tasks}
    if len(shas) != 1:
        sys.exit(f"refusing: {len(shas)} different evaluator.py copies across the tasks")
    tdir = f"{a.tasks}/{tasks[0]}/tests"
    sys.path.insert(0, tdir)
    spec = importlib.util.spec_from_file_location("evaluator", f"{tdir}/evaluator.py")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

    counted, seen, extra, cost, per_job = {}, set(), set(), 0.0, []
    for ji, job in enumerate(a.jobs):
        n = inf = 0; c = 0.0
        for f in sorted(glob.glob(os.path.join(job, "*", "result.json"))):
            r = json.load(open(f)); td = os.path.dirname(f)
            if "trial_name" not in r and "task_name" not in r:
                continue
            t = task_of(td)
            if want is not None and t not in want:
                continue
            n += 1; c += cost_fn(r, td); seen.add(t)
            if lost_fn(r, td):
                inf += 1
                continue
            if t in counted:
                extra.add(t)
                continue
            try:
                rec = json.load(open(os.path.join(td, "verifier", "detail.json")))["evaluator_record"]
            except Exception:
                rec = None
            counted[t] = {"job_index": ji, "trial": os.path.basename(td), "record": rec}
        cost += c
        per_job.append({"job": os.path.basename(job.rstrip("/")), "trials": n, "infra": inf, "cost_usd": round(c, 2)})

    recs = [v["record"] for v in counted.values() if v["record"]]
    agg = ev.aggregate(recs)
    lost = sorted(seen - set(counted))
    if want is not None:
        never = sorted(want - seen)
    else:
        never = []
    out = {"row_tasks": os.path.basename(a.tasks.rstrip("/")), "n_counted": len(counted),
           "n_counted_without_verifier_record": sum(1 for v in counted.values() if not v["record"]),
           "n_counted_from_rerun_jobs": sum(1 for v in counted.values() if v["job_index"] > 0),
           "tasks_lost_to_infrastructure_every_attempt": lost, "ids_never_run": never,
           "tasks_with_extra_attempts_ignored": sorted(extra),
           ("cost_usd_all_attempts_codex_tariff" if a.agent == "codex" else "cost_usd_all_attempts"): round(cost, 2),
           "per_job": per_job,
           "evaluator_sha256": shas.pop(), "aggregate": agg}
    s = json.dumps(out, ensure_ascii=False, indent=1)
    if a.out:
        open(a.out, "w").write(s + "\n")
    print(s[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
