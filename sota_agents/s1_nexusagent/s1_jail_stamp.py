#!/usr/bin/env python3
"""Per-question stamp of the jail (called by run.sh; reads its arguments from JS_* environment variables).

`pre` writes logs/jail.<id>.json before the containers start: what the jail set for this question (search
mode, the three sandbox timeouts, the reasoning effort, the question budget). `post` adds the container ids
and the runner's exit code, and copies the settings into out/<id>.json beside the runner's own
`reasoning_effort_env` -- but only when that record was written AFTER this question started: the runner's
--resume skips any id that already has a record, and a stale record must not be re-labelled with settings
it did not run under.
"""
import json, os, sys, time
E = os.environ; mode, out = E["JS_MODE"], E["JS_OUT"]
now = time.strftime("%Y-%m-%dT%H:%M:%S")
def load(p):
    try: return json.load(open(p, encoding="utf-8"))
    except Exception: return None
def dump(obj, p):
    if p == "/dev/stdout":
        print(json.dumps(obj, ensure_ascii=False, indent=2)); return
    tmp = p + ".tmp"; json.dump(obj, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=2); os.replace(tmp, p)
ENV_KEYS = ("sandbox_exec_timeout_env", "sandbox_http_timeout_env", "sandbox_session_timeout_env",
            "upstream_search_env", "upstream_search_mode")
if mode == "pre":
    # an earlier attempt of the same id (a resumed run whose record was not status=ok) keeps its own sidecar file
    superseded = None
    if out != "/dev/stdout" and os.path.exists(out):
        prev = load(out) or {}
        pt0 = (prev.get("jail") or {}).get("t0_epoch") or int(os.stat(out).st_mtime)
        superseded = (out[:-5] if out.endswith(".json") else out) + ".prev-%s.json" % pt0
        os.replace(out, superseded)
    side = {"jail": {"script": "sota_agents/s1_nexusagent/run.sh", "question_id": E["JS_ID"], "started_at": now,
                     "t0_epoch": int(E["JS_T0"]),
                     "question_timeout_s": E["JS_TIMEOUT"], "dry_run": E["JS_DRY"] == "1",
                     "upstream_search_env": E["JS_SEARCH_ENV"], "upstream_search_mode": E["JS_SEARCH_MODE"],
                     "tavily_key_forwarded": E["JS_TAVILY_FWD"] == "1",
                     "search_exclude_domains_sandbox": E.get("JS_EXCLUDE_SANDBOX") or None,
                     "sandbox_exec_timeout_env": E["JS_EXEC"], "sandbox_http_timeout_env": E["JS_HTTP"],
                     "sandbox_session_timeout_env": E["JS_SESS"], "reasoning_effort_env": "medium"}}
    if superseded: side["jail"]["supersedes"] = superseded
    dump(side, out)
else:
    side = load(out) or {"jail": {}}
    j = side.setdefault("jail", {})
    t0 = int(E["JS_T0"])
    j.update({"sidecar_id": E["JS_SC"] or None, "sandbox_id": E["JS_SBX"] or None, "ended_at": now,
              "runner_rc": int(E["JS_RC"]) if E["JS_RC"].lstrip("-").isdigit() else E["JS_RC"],
              "elapsed_s": int(time.time()) - t0})
    rp = E["JS_RECORD"]
    try: m = os.stat(rp).st_mtime
    except FileNotFoundError: m = None
    if m is None:
        j["record"] = "absent: the runner wrote no record for this id"
    elif m < t0:
        j["record"] = "stale: %s predates this question's start (the runner's --resume skipped it); not stamped" % rp
    else:
        r = load(rp)
        if isinstance(r, dict):
            for k in ENV_KEYS: r[k] = j.get(k)
            r["jail"] = {k: v for k, v in j.items() if k not in ENV_KEYS and k != "reasoning_effort_env"}
            dump(r, rp); j["record"] = "stamped: " + rp
        else:
            j["record"] = "not a JSON object; not stamped: " + rp
    dump(side, out)
    print("[s1_jail] %s: %s" % (E["JS_ID"], j["record"]))
