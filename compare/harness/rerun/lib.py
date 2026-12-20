"""Trials lost to infrastructure in Codex jobs, and what the trials cost.

Each instance gets one attempt. A trial is LOST TO INFRASTRUCTURE when it ended for a reason outside the
agent before the agent delivered an answer: the model endpoint refused the call (rate limit, capacity), or
the trial ended before its agent phase began (image build, environment start, agent installation). Its attempt never happened, so the instance is run again on the same task
id. Every other trial is the agent's attempt and counts as it is, whatever it holds: a wrong answer, a
refusal, a give-up, a timeout. A trial that delivered an answer (`/workspace/answer.json`, read back by the
verifier into `verifier/detail.json:answer`) is never lost, even when an infrastructure error ended it
afterwards.

Codex CLI 0.149.1 does not retry an HTTP 429: it sends one request and ends the turn with "exceeded retry
limit, last status: 429", whatever `request_max_retries` says and with or without a Retry-After header,
while a 5xx is retried. No Codex setting can therefore absorb a 429.

Harbor's own `--max-retries` is not used for this: Harbor deletes the directory of a failed attempt before
it retries, and with it the trace and the token counts that attempt was billed for. Instead every round is
its own job, the lost trials stay on disk, and the next round takes only the ids that were lost.
`merge_scores.py` then counts, per task, the first trial that was not lost.

    python -m compare.harness.rerun.lib subset  <src_tasks_dir> <dst_tasks_dir> <ids_file>
                                                  copy those task directories into a new task set
    python -m compare.harness.rerun.lib infra   <job_dir>     task ids whose trial was lost to infrastructure
    python -m compare.harness.rerun.lib cost    <glob> [...]  USD over every trial under the job globs
    python -m compare.harness.rerun.lib summary <job_dir>     one line: trials, clean, infra, cost
"""
import glob, json, os, re, shutil, sys

# The tariff of the paper's cost column for Codex on gpt-5.6-sol, in USD per token: input 10 per million,
# cached input at a tenth of the input rate, output 60 per million.
def trial_cost(ar):
    i, k, o = ar.get("n_input_tokens") or 0, ar.get("n_cache_tokens") or 0, ar.get("n_output_tokens") or 0
    return (i - k) * 10e-6 + k * 1e-6 + o * 60e-6


# Infrastructure, not the agent: the endpoint refused the call, or the agent was never installed or
# never started (any exception before Harbor began the agent phase). NonZeroAgentExitCodeError counts
# only when Codex's own `turn.failed` event names capacity or a rate limit; any other non-zero exit is
# the agent's own outcome and is a result, not a re-run.
INFRA_TYPES = {"ApiRateLimitError", "AgentSetupTimeoutError"}
INFRA_MSG = re.compile(r"at capacity|too many requests|rate.?limit", re.I)


def delivered_answer(trial_dir):
    """True when the verifier read an answer of the agent: a non-empty `verifier/detail.json:answer`."""
    try:
        ans = json.load(open(os.path.join(trial_dir, "verifier", "detail.json"))).get("answer")
    except Exception:
        return False
    return ans not in (None, {}, [], "")


def agent_started(result):
    """True when Harbor started the agent phase of the trial (it records `agent_execution.started_at`)."""
    return bool((result.get("agent_execution") or {}).get("started_at"))


def is_infra(result, trial_dir):
    """True when the trial was lost to infrastructure: an infrastructure cause and no answer delivered."""
    ex = result.get("exception_info") or {}
    et = ex.get("exception_type")
    if not et:
        return False
    if delivered_answer(trial_dir):
        return False
    if et in INFRA_TYPES or not agent_started(result):
        # an exception before the agent phase began (image build, environment start, agent set-up)
        return True
    if et == "NonZeroAgentExitCodeError":
        txt = ""
        p = os.path.join(trial_dir, "agent", "codex.txt")
        if os.path.exists(p):
            txt = "\n".join(l for l in open(p, errors="replace") if '"turn.failed"' in l)
        return bool(INFRA_MSG.search(txt or (ex.get("exception_message") or "")))
    return False


def task_of(trial_dir):
    return os.path.basename(trial_dir.rstrip("/")).split("__")[0]


def trials(job):
    for f in sorted(glob.glob(os.path.join(job, "*", "result.json"))):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if "trial_name" not in r and "task_name" not in r:
            continue
        yield os.path.dirname(f), r


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "subset":
        src, dst, ids_file = args
        ids = [l.strip() for l in open(ids_file) if l.strip()]
        if os.path.exists(dst):
            sys.exit(f"refusing: {dst} exists")
        os.makedirs(dst)
        for i in ids:
            s = os.path.join(src, i)
            if not os.path.exists(os.path.join(s, "task.toml")):
                shutil.rmtree(dst)
                sys.exit(f"refusing: {s} is not a task dir")
            shutil.copytree(s, os.path.join(dst, i), symlinks=True)
        print(f"{dst}: {len(ids)} tasks")
    elif cmd == "infra":
        (job,) = args
        for d, r in trials(job):
            if is_infra(r, d):
                print(task_of(d))
    elif cmd == "cost":
        t = 0.0
        for g in args:
            for job in glob.glob(g):
                for d, r in trials(job):
                    t += trial_cost(r.get("agent_result") or {})
        print(f"{t:.2f}")
    elif cmd == "summary":
        (job,) = args
        n = clean = infra = 0; c = 0.0; other = {}
        for d, r in trials(job):
            n += 1; c += trial_cost(r.get("agent_result") or {})
            et = (r.get("exception_info") or {}).get("exception_type")
            if not et:
                clean += 1
            elif is_infra(r, d):
                infra += 1
            else:
                other[et] = other.get(et, 0) + 1
        print(f"trials={n} clean={clean} infra={infra} other={other} cost_usd={c:.2f}")
    else:
        sys.exit(f"unknown subcommand {cmd}")


if __name__ == "__main__":
    main()
