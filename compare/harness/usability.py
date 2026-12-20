#!/usr/bin/env python3
"""Whether a Harbor job produced results worth comparing, as opposed to results.

Checks of SHAPE (is `status` the string "ok", does a trace file exist, is the score in [0, 1]) pass
on runs that measured nothing: an agent whose every shell call fails in the sandbox answers from
memory and leaves a well-formed trajectory, and a judge that returns an authentication error is
recorded as a clean run scoring 0.0. A zero is a perfectly good number.

So the three checks read what HAPPENED, not what was declared:

    tool calls      an agent that made none of them did not do the task
    environment     the container or the model endpoint never came up (Harbor says so itself)
    grader health   a verifier line that says the judge failed is not a score

The trajectory is normalised by Harbor (`agent/trajectory.json`), so tool calls are countable
across agents rather than per agent's own log format, and the verifier's own words are in
`verifier/detail.json`.

    python -m compare.harness.usability $COMPARE_WORK/jobs/<job>
    python -m compare.harness.usability $COMPARE_WORK/jobs/<job> --json out.json

The grader-health check asks a small judge model one question per distinct grader sentence. Model:
USABILITY_JUDGE_MODEL (a LiteLLM model id); endpoint: OPENAI_BASE_URL; key: OPENAI_API_KEY, read from
the environment only. Verdicts are cached under $COMPARE_WORK/_llm_cache.
"""
import argparse, glob, hashlib, json, os, re, sys, threading, time

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from compare import paths  # noqa: E402

LLMC = str(paths.WORK / "_llm_cache")
_lk = threading.Lock()

# Every distinct reason the judge could not be reached this run. Printed at the end: a gate that
# quietly ran its weaker half is a gate whose verdict means something different, and the reader
# has to be told which one they are looking at.
DEGRADED = set()

# Harbor's own words for a trajectory step that ran something. Counting these rather than each
# agent's private log format is the point of a normalised trajectory: the same question can be
# asked of Codex and of a multi-agent framework.
# Used only where no trajectory segment declares `tool_calls` at all. `shell` and `bash` are NOT in
# this tuple: they are generic environment words, not step-type names. Codex writes a session-init
# record BEFORE the agent does anything:
#     {"type":"world_state", ... "environments":{"local":{"cwd":"/workspace","shell":"bash"}}}
# so a quoted-key test on them would match twice on a trial that had not acted, and a model
# answering from memory would pass the check that exists to catch it.
_TOOLISH = ("tool_call", "exec_command", "local_shell_call", "function_call", "command_execution")

# There is no string gate over the agent's log for sandbox failures. An agent that is working
# normally emits shell errors all the time (a missing command-line tool, an unavailable module, a
# permission-denied path probe), and task content can contain any error-like token, so a string net
# over an agent log confuses exploration with failure. Harbor reports environment failure
# structurally, in `result.json`'s `exception_info` and in `exception.txt`. That is read below into
# `out["exception"]` and gates the usable set: one signal, from the runner.


def _ck(*p):
    return hashlib.sha1("||".join(str(x) for x in p).encode()).hexdigest()[:20]


def cache_get(k):
    try:
        return json.load(open(f"{LLMC}/{k}.json"))
    except Exception:
        return None


def cache_put(k, v):
    try:
        os.makedirs(LLMC, exist_ok=True)
        json.dump(v, open(f"{LLMC}/{k}.json", "w"), ensure_ascii=False)
    except Exception:
        pass


# The judge's endpoint and key come from the environment, and every reason the judge cannot be
# reached is a message rather than a silence: a gate that quietly fell back to the pattern would
# read as a normal run.
JUDGE_MODEL = os.environ.get("USABILITY_JUDGE_MODEL", "openai/gpt-5.4-mini")


def _judge_endpoint():
    """(api_base, api_key, None), or (None, None, the reason the judge cannot be reached)."""
    base = (os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
            or os.environ.get("OPENAI_BASE"))
    if not base:
        return None, None, "OPENAI_BASE_URL is not set"
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return base, key, None
    return None, None, "no key: OPENAI_API_KEY is not set"


_MAXTOK = 200


def _llm(prompt, maxtok=_MAXTOK):
    base, key, why = _judge_endpoint()
    if why:
        raise RuntimeError(why)
    import litellm
    litellm.drop_params = True
    r = litellm.completion(model=JUDGE_MODEL, api_key=key, api_base=base, timeout=60,
                           messages=[{"role": "user", "content": prompt}], max_tokens=maxtok)
    return r.choices[0].message.content


def _jparse(s):
    m = re.search(r"\{.*\}", str(s or ""), re.S)
    try:
        return json.loads(m.group()) if m else None
    except Exception:
        return None


GRADED_VERSION = "g1"
GRADED_P = """A grader wrote one line describing what happened when it scored a run. Decide whether
the run was actually scored.

  graded  -- the grader ran its scoring logic and reached a conclusion. This INCLUDES scoring zero:
             "predicted refutes, expected supports" is a grade. It graded; the answer was wrong.
  failed  -- the grader could not run. Authentication rejected, timeout, missing dependency,
             unreachable service, an exception, or falling back to a default because something
             broke. "official judge call failed: Error code: 401" is failed.

The distinction that matters: scoring zero and being unable to score both write down 0.0, and only
the first is a measurement.

  grader wrote: {detail}

Reply with JSON only:
{{"graded": true|false, "why": "<the deciding fragment, quoted from the text above>"}}"""


def grader_graded(detail):
    """(graded, why). A pattern is used only when the judge itself cannot be reached.

    This gate is the one that cannot be mechanical. The other two count events in a file. This one
    reads one sentence an evaluator wrote in whatever words it chose and asks whether that sentence
    reports a SCORE or reports that the scorer could not run. A keyword list
    (`401|timeout|exception|missing dependency`) holds only the failures that came to mind, and an
    evaluator writing "scorer unavailable, defaulting to 0" walks straight through it. Three
    constraints keep the judgment checkable: one question, the reason must be QUOTED from the
    text, and the answer is cached under a version stamp so changing the prompt re-judges
    everything.
    """
    detail = str(detail or "").strip()
    if not detail:
        # A verifier that wrote nothing has not said that it failed, but this is NOT a pass the
        # judge issued either. Returning True here would make the boolean contradict the sentence
        # beside it and count an unverified grader as a working one. A check that cannot run is
        # not a check that passed.
        return False, "NO GRADER OUTPUT READ - grader health is UNVERIFIED, not confirmed"
    ck = _ck("gradedjudge", GRADED_VERSION, detail[:400])
    got = cache_get(ck)
    if got is None:
        raw, reached = None, False
        try:
            raw = _llm(GRADED_P.format(detail=detail[:600]))
            reached = True
        except Exception as e:
            DEGRADED.add(str(e)[:120] or type(e).__name__)
        got = _jparse(raw) if reached else None
        if isinstance(got, dict) and "graded" in got:
            cache_put(ck, got)
        else:
            # Reached here two ways. The `except` above catches "could not reach the judge". This
            # branch ALSO catches "the judge answered and the answer was unusable": a reply
            # truncated by max_tokens, or one that is not JSON. Both are recorded in DEGRADED, so
            # the report says that the pattern decided.
            if reached:
                DEGRADED.add(f"judge replied but the answer did not parse as "
                             f"{{graded: ...}} (max_tokens={_MAXTOK} may be truncating it)")
            bad = re.search(r"judge call failed|error code|401|403|429|timeout|exception|"
                            r"missing dependency|unavailable|could not", detail, re.I)
            return (not bad), "judge unavailable; PATTERN FALLBACK"
    return bool(got.get("graded")), str(got.get("why") or "")[:90]


def trial_facts(tdir):
    """What the trial's own record says happened, counted rather than declared."""
    out = {"trial": os.path.basename(tdir.rstrip("/")), "tool_calls": 0,
           "reward": None, "detail": None, "exception": None, "cost_usd": None,
           "tool_calls_estimated": False, "detail_unreadable": None,
           "tokens_in": None, "tokens_out": None}
    try:
        res = json.load(open(f"{tdir}/result.json"))
    except Exception:
        return out
    out["reward"] = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    ar = res.get("agent_result") or {}
    out["cost_usd"] = ar.get("cost_usd")
    out["tokens_in"] = ar.get("n_input_tokens")
    out["tokens_out"] = ar.get("n_output_tokens")
    if res.get("exception_info"):
        out["exception"] = str(res["exception_info"])[:120]
    elif os.path.exists(f"{tdir}/exception.txt") and os.path.getsize(f"{tdir}/exception.txt"):
        out["exception"] = open(f"{tdir}/exception.txt", errors="ignore").read()[-120:]

    # Tool calls off the NORMALISED trajectory where there is one, so the count means the same
    # thing for every agent; the raw agent log is the fallback.
    # Every segment, not just the first: Terminus-2 splits a summarized run across
    # `trajectory.json` + `trajectory.cont-N.json` (terminus_2.py:1944-1947) and reading only the
    # first drops everything after the summary point.
    segs = sorted(glob.glob(f"{tdir}/agent/trajectory.json")
                  + glob.glob(f"{tdir}/agent/trajectory.cont-*.json"))
    declared = False

    def _walk(t):
        """Steps of a trajectory and of any sub-agent's, since a sub-agent's calls are calls.

        Without descending into `subagent_trajectories` (ATIF v1.7), a multi-agent parent whose
        worker made every call would count zero.
        """
        for step in t.get("steps") or []:
            yield step
        for sub in (t.get("subagent_trajectories") or []):
            if isinstance(sub, dict):
                yield from _walk(sub)

    for traj in segs:
        try:
            t = json.load(open(traj))
            for step in _walk(t):
                # The normalised step HAS a `tool_calls` list; read it. Serialising the step and
                # searching for the word `function_call` would count a step whose MESSAGE discusses
                # a tool (task content can be an API schema, which is exactly such text), and it
                # would count a step holding five calls as one. The structured field is what makes
                # the count mean the same for Codex and for a multi-agent framework.
                tc = step.get("tool_calls")
                if tc is not None:
                    declared = True
                if isinstance(tc, list):
                    out["tool_calls"] += len(tc)
                elif tc:
                    out["tool_calls"] += 1
                # Some agents that plainly acted carry no `tool_calls` at all and record the tool's
                # output in `observation` instead -- the same agent at the same version emits both
                # shapes. So an absent field means UNKNOWN, never zero.
                elif step.get("observation"):
                    declared = True
                    out["tool_calls"] += 1
        except Exception:
            pass
    blob = ""
    for f in glob.glob(f"{tdir}/agent/*.txt") + glob.glob(f"{tdir}/agent/**/*.jsonl",
                                                          recursive=True):
        try:
            blob += open(f, errors="ignore").read()
        except Exception:
            pass
    # The fallback runs only where NO segment declared the field, not merely where the count came
    # out zero: a declared zero is a measurement and must be allowed to stand.
    if not declared and blob:
        # Claude Code writes its calls as "tool_use" blocks; counted only for its trials, so a Codex
        # trial's estimate does not depend on it.
        words = _TOOLISH + (("tool_use",) if os.path.exists(f"{tdir}/agent/claude-code.txt") else ())
        out["tool_calls"] = sum(blob.count(f'"{w}"') for w in words)
        out["tool_calls_estimated"] = True
    elif not declared:
        out["tool_calls_estimated"] = True   # nothing to read at all; not a measured zero

    # A detail.json that will not parse is EVIDENCE LOST, not evidence of nothing: it must not turn
    # into "no detail written" and from there into a passing grader. The stdout fallback is not
    # independent either: check.py prints its `detail=` line after writing the file, so a
    # truncating write loses both.
    dp = f"{tdir}/verifier/detail.json"
    if os.path.exists(dp):
        try:
            out["detail"] = ((json.load(open(dp)).get("evaluator_record") or {}).get("detail"))
        except Exception as e:
            out["detail_unreadable"] = f"{type(e).__name__}"
    if out["detail"] is None and os.path.exists(f"{tdir}/verifier/test-stdout.txt"):
        m = re.search(r"detail=(.*)$", open(f"{tdir}/verifier/test-stdout.txt",
                                            errors="ignore").read(), re.M)
        out["detail"] = m.group(1).strip().strip("'\"") if m else None
        if out["detail"]:
            out.pop("detail_unreadable", None)     # the fallback genuinely recovered it
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("--json", dest="out_json", default=None)
    a = ap.parse_args()

    job = a.job_dir.rstrip("/")
    dirs = sorted(glob.glob(f"{job}/*/"))
    trials = [trial_facts(t) for t in dirs if os.path.exists(f"{t}/result.json")]
    if not trials:
        print(f"no trials under {a.job_dir}", file=sys.stderr); return 1

    # How many trials the job PLANNED, so a trial that never produced a directory is visible.
    # Without this, `n` is the number of directories that exist and "usable 3 of 3" means three of
    # the three that are here -- a task Harbor dropped, or one whose directory has no result.json,
    # leaves no trace in the denominator and the report reads as full coverage.
    planned = None
    for f, pick in ((f"{job}/lock.json", lambda d: len(d.get("trials") or []) or None),
                    (f"{job}/result.json", lambda d: d.get("n_total_trials"))):
        if planned is None and os.path.exists(f):
            try:
                planned = pick(json.load(open(f)))
            except Exception:
                pass
    missing = (planned - len(trials)) if isinstance(planned, int) else 0

    for t in trials:
        t["graded"], t["graded_why"] = grader_graded(t["detail"])
        if t.get("detail_unreadable"):
            t["graded"], t["graded_why"] = False, (
                f"grader output was written and could not be read ({t['detail_unreadable']})")

    acted = [t for t in trials if t["tool_calls"] > 0]
    silent = [t for t in trials if t["tool_calls"] == 0]
    ungraded = [t for t in trials if not t["graded"]]
    errored = [t for t in trials if t["exception"]]

    usable = [t for t in trials
              if t["tool_calls"] > 0 and t["graded"]
              and not t["exception"] and isinstance(t["reward"], (int, float))]

    n = len(trials)
    print("=" * 72)
    print(f"USABLE FOR COMPARISON: {len(usable)} of {n}"
          + (f"  ({planned} planned)" if isinstance(planned, int) and planned != n else ""))
    print("=" * 72)
    if missing > 0:
        print(f"  !! {missing} planned trial(s) produced no result at all — they are absent from"
              f" every count below, INCLUDING the denominator above")
    elif planned is None:
        print("  (no lock.json or result.json in the job; the planned trial count is unknown, so"
              " a dropped trial would not show up here)")
    print(f"  acted (made a tool call)   {len(acted):>4}/{n}"
          + (f"   ← {len(silent)} answered without touching anything" if silent else ""))
    if DEGRADED:
        print(f"  !! the grader-health judge could not be reached, so that column was decided by "
              f"the keyword pattern this check exists to replace:")
        for why in sorted(DEGRADED):
            print(f"       {why}")
        print(f"     An evaluator writing \"scorer unavailable, defaulting to 0\" passes the "
              f"pattern. Treat `graded` as unverified until the judge runs.")
    unread = [t for t in trials if t.get("detail_unreadable")]
    nograder = [t for t in trials if t.get("graded_why") == "NO GRADER OUTPUT READ - health unchecked"]
    if nograder:
        print(f"  !! {len(nograder)}/{n} trial(s) wrote no grader output at all, so their health "
              f"was NOT checked — they are counted as passing that gate on no evidence")
    if unread:
        print(f"  !! {len(unread)} trial(s) wrote grader output that could not be read; they are "
              f"counted as NOT graded rather than as passing")
    est = [t for t in trials if t.get("tool_calls_estimated")]
    if est:
        print(f"  !! {len(est)} trial(s) declare no tool_calls field; their count is a substring "
              f"estimate, not a measurement")
    print(f"  grader actually graded     {n - len(ungraded):>4}/{n}"
          + (f"   ← {len(ungraded)} scored 0 because the SCORER failed" if ungraded else ""))
    print(f"  environment came up        {n - len(errored):>4}/{n}"
          + (f"   ← {len(errored)} never got a working container or endpoint" if errored else ""))

    cost = sum(t["cost_usd"] or 0 for t in trials)
    cost_usable = sum(t["cost_usd"] or 0 for t in usable)
    if cost:
        print(f"\n  cost ${cost:.4f} total · ${cost_usable:.4f} on usable runs"
              f" · ${cost - cost_usable:.4f} spent on runs that cannot be compared")

    for label, group in (("answered without acting", silent),
                         ("scorer failed", ungraded), ("environment failed", errored)):
        for t in group[:4]:
            why = t.get("graded_why") if group is ungraded else (t["detail"] or t["exception"])
            print(f"\n  {label}: {t['trial']}")
            print(f"      {str(why)[:96]}")

    if a.out_json:
        json.dump({"trials": trials, "usable": [t["trial"] for t in usable]},
                  open(a.out_json, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {a.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
