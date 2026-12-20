#!/usr/bin/env python3
"""Grade the coding agent's SSTQA (zh) answers with the judge of the paper's SSTQA row, from the host.

    python -m compare.harness.rescore.rescore_sstqa_zh_zhjudge --jobs JOB [JOB ...] \
        --tasks $COMPARE_WORK/tasks/sstqa_zh --out DIR [-n 6]

The paper's SSTQA row is judged by GPT-5 with ASTRA's released Chinese judge prompt, for the coding agent
and for ASTRA. This script runs the SAME `tests/evaluator.py` every emitted task carries (asserted
byte-identical across all tasks) on the answer the in-container verifier already read
(`verifier/detail.json:answer`), with
    SSTQA_JUDGE_MODEL=<gpt-5 as your endpoint names it>  SSTQA_JUDGE_PROMPT=astra_released_zh
so that both sides are graded by one instrument. Grading from the host is needed when the in-container
verifier had no judge key (settings exported in the host shell do not reach a Harbor verifier; pass them
with `--ve`), and `harbor job regrade` cannot repair that: the task's verifier is shared-mode (it reads
/workspace/answer.json in the agent's environment), and regrade refuses those.

ONE ATTEMPT. --jobs is given oldest first. A trial lost to infrastructure before an answer was delivered
(rate limit, endpoint capacity, a trial that ended before its agent phase began;
compare/harness/rerun/lib.py:is_infra) never was an attempt, and the same task's trial in a later job takes
its place. Per task, the counted trial is the FIRST one, in --jobs order, that was not lost to
infrastructure; a later trial of the same task is not counted. A task whose every trial was lost is
reported, never scored as zero.

RESUMABLE. One record per trial under --out/<job>/<trial>.json; a record whose judge answered is reused.
The judge is sampled (gpt-5 accepts no temperature), so a re-grade can move a verdict: reuse, not re-ask.
"""
import argparse, concurrent.futures as cf, glob, hashlib, importlib.util, json, os, sys

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from compare.harness.rerun.lib import is_infra, task_of  # noqa: E402

WANT = {"SSTQA_JUDGE_PROMPT": "astra_released_zh"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", required=True,
                    help="oldest first; a later job only fills tasks whose earlier trials were lost to infrastructure")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=6)
    a = ap.parse_args()
    for k, v in WANT.items():
        if os.environ.get(k) != v:
            sys.exit(f"refusing: {k} must be {v!r} (the judge prompt of the paper's SSTQA row), got {os.environ.get(k)!r}")
    if not os.environ.get("SSTQA_JUDGE_MODEL"):
        sys.exit("refusing: SSTQA_JUDGE_MODEL unset (the paper's judge is gpt-5, under the name your endpoint gives it)")
    if not os.environ.get("OPENAI_API_KEY") or not os.environ.get("OPENAI_BASE_URL"):
        sys.exit("refusing: OPENAI_API_KEY / OPENAI_BASE_URL unset")

    tasks = sorted(d for d in os.listdir(a.tasks) if os.path.exists(f"{a.tasks}/{d}/tests/evaluator.py"))
    shas = {sha(f"{a.tasks}/{d}/tests/evaluator.py") for d in tasks}
    if len(shas) != 1:
        sys.exit(f"refusing: {len(shas)} different evaluator.py copies across {len(tasks)} tasks")
    spec = importlib.util.spec_from_file_location("evaluator", f"{a.tasks}/{tasks[0]}/tests/evaluator.py")
    sys.path.insert(0, f"{a.tasks}/{tasks[0]}/tests")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

    jobs = [os.path.abspath(j) for j in a.jobs]
    trials = []                                           # (job_index, job, trial_dir, result)
    for ji, job in enumerate(jobs):
        for f in sorted(glob.glob(f"{job}/*/result.json")):
            r = json.load(open(f))
            if "trial_name" in r or "task_name" in r:
                trials.append((ji, job, os.path.dirname(f), r))

    def grade(item):
        ji, job, td, r = item
        outp = os.path.join(a.out, os.path.basename(job), os.path.basename(td) + ".json")
        if os.path.exists(outp):
            old = json.load(open(outp))
            m = (old.get("record") or {}).get("metrics") or {}
            if not m.get("judge_error"):
                return old
        task = task_of(td)
        tdir = f"{a.tasks}/{task}/tests"
        gold = json.load(open(f"{tdir}/gold.json")); idx = json.load(open(f"{tdir}/meta.json"))["instance"]
        try:
            answer = json.load(open(f"{td}/verifier/detail.json")).get("answer") or {}
            src = "verifier/detail.json:answer"
        except Exception:
            answer, src = {}, "none (no verifier/detail.json)"
        rec = ev.evaluate("/nonexistent", answer, gold, instance_index=idx)
        out = {"job": os.path.basename(job), "job_index": ji, "trial": os.path.basename(td), "task": task,
               "exception_type": (r.get("exception_info") or {}).get("exception_type"),
               "infra_failed": is_infra(r, td), "answer_source": src, "answer": answer, "record": rec}
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        json.dump(out, open(outp, "w"), ensure_ascii=False, indent=1)
        return out

    with cf.ThreadPoolExecutor(a.n) as pool:
        rows = list(pool.map(grade, trials))

    counted, all_infra = {}, []
    for row in sorted(rows, key=lambda x: (x["job_index"], x["trial"])):
        if not row["infra_failed"]:
            counted.setdefault(row["task"], row)         # the first trial that was not lost counts
    for t in tasks:
        if t not in counted and any(x["task"] == t for x in rows):
            all_infra.append(t)
    agg = ev.aggregate([row["record"] for row in counted.values()])
    agg.update({
        "agent": "coding agent (the jobs given with --jobs)",
        "jobs_oldest_first": [os.path.basename(j) for j in jobs],
        "n_tasks_in_split": len(tasks),
        "n_trials_graded": len(rows),
        "n_tasks_counted": len(counted),
        "n_counted_from_rerun_jobs": sum(1 for x in counted.values() if x["job_index"] > 0),
        "n_answer_missing_counted": sum(1 for x in counted.values()
                                        if x["record"]["metrics"].get("answer_missing")),
        "tasks_lost_to_infrastructure_every_attempt": all_infra,
        "n_released_rule_would_differ": sum(1 for x in counted.values()
                                            if x["record"]["metrics"].get("released_rule_would_differ")),
        "judge_env": {k: os.environ.get(k) for k in ("SSTQA_JUDGE_MODEL", "SSTQA_JUDGE_PROMPT")},
        "evaluator_sha256": shas.pop(),
    })
    json.dump(agg, open(os.path.join(a.out, "aggregate.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: agg.get(k) for k in ("n_tasks_counted", "n_graded", "n_ungraded", "accuracy",
                                               "n_answer_missing_counted", "n_counted_from_rerun_jobs",
                                               "judge_models_used", "judge_prompts_used",
                                               "n_released_rule_would_differ")}, ensure_ascii=False))
    print("still lost to infrastructure:", len(all_infra))
    return 0


if __name__ == "__main__":
    sys.exit(main())
