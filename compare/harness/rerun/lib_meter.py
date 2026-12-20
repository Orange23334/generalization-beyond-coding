"""Infrastructure classification for Codex jobs whose model calls go through the usage meter.

    python -m compare.harness.rerun.lib_meter infra  <job_dir> <meter usage.jsonl>   ids to re-run, one per line
    python -m compare.harness.rerun.lib_meter report <job_dir> <meter usage.jsonl>   the same, with the reason per id

Through the meter (`compare/metering/`) an HTTP 429 no longer ends a trial: the meter waits it out and sends
the call again. The waiting, however, is spent inside the task's agent time limit. A trial that then times
out has lost its time to the endpoint and must not be scored as the agent's own timeout. So an
AgentTimeoutError counts as infrastructure when the meter recorded any 429 wait while that trial's agent was
running. The meter cannot tell which trial a waiting call belonged to, so the rule is deliberately
conservative in the agent's favour: one waiting call inside the window is enough. Everything `lib.is_infra`
calls infrastructure still is. An AgentTimeoutError with no 429 wait in its window stays the agent's result,
and so does every trial that delivered an answer (`lib.delivered_answer`): its attempt happened.
"""
import datetime as dt, glob, json, os, sys

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from compare.harness.rerun.lib import delivered_answer, is_infra, task_of  # noqa: E402


def _t(s):
    return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")).replace(tzinfo=None)


def waits(meter_log):
    out = []
    for line in open(meter_log):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if (r.get("retries_429") or 0) > 0:
            # the record is written when the call ENDS; its waiting ran up to wait_429_s + latency before
            end = _t(r["ts"])
            out.append((end - dt.timedelta(seconds=(r.get("latency_s") or 0)), end, r.get("wait_429_s") or 0))
    return out


def classify(job, meter_log):
    w = waits(meter_log) if os.path.exists(meter_log) else []
    for f in sorted(glob.glob(os.path.join(job, "*", "result.json"))):
        r = json.load(open(f)); td = os.path.dirname(f)
        if "trial_name" not in r and "task_name" not in r:
            continue
        if is_infra(r, td):
            yield task_of(td), "infra (lib.is_infra)"
            continue
        et = (r.get("exception_info") or {}).get("exception_type")
        if et == "AgentTimeoutError" and not delivered_answer(td):
            ae = r.get("agent_execution") or {}
            if ae.get("started_at") and ae.get("finished_at"):
                a, b = _t(ae["started_at"]), _t(ae["finished_at"])
                hit = [x for x in w if x[0] <= b and x[1] >= a]
                if hit:
                    yield task_of(td), f"AgentTimeoutError with {len(hit)} meter call(s) waiting out 429s in its window ({sum(x[2] for x in hit):.0f} s)"


def main():
    cmd, job, log = sys.argv[1], sys.argv[2], sys.argv[3]
    for t, why in classify(job, log):
        print(t if cmd == "infra" else f"{t}\t{why}")


if __name__ == "__main__":
    main()
