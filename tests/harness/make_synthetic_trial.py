#!/usr/bin/env python3
"""Build a synthetic Claude Code trial directory for testing readers, classifiers and checks.

The agent/ part is written in Claude Code 2.1.319's own formats: agent/claude-code.txt (stream-json:
init, assistant/user messages, a final result event) and
agent/sessions/projects/-workspace/<uuid>.jsonl (the transcript). Anything else a reader needs
(result.json, verifier/) can be copied from another trial with --copy-from.

    python3 make_synthetic_trial.py OUT_DIR --final "The answer is B" \
        [--copy-from <a trial dir>] \
        [--tool Bash '{"command": "ls /workspace"}' 'stdout text'] \
        [--tool WebSearch '{"query": "some query"}' 'Links: [...]'] \
        [--tool WebFetch '{"url": "https://example.com/x", "prompt": "find the answer"}' 'page summary'] \
        [--subagent-tool Bash '{"command": "ls /data"}' 'out'] \
        [--answer-file '{"answer": "B"}'] [--error-result "API Error: 529 overloaded"] \
        [--retry 529] [--refusal] [--model claude-opus-5-5] [--prompt-file instruction.md] \
        [--fallback-model claude-opus-5]

`--fallback-model M`: the main model refuses the final step and Claude Code switches to M for it (a
`model_refusal_fallback` system message, then the final reply from M), as 2.1.319 does when its refusal fallback is
on; the comparison turns that switch off (compare/coding_agents/claude_code/adapter.py, 'refusal').

From Python: `build(out_dir, final=..., tools=[(name, input_dict, result_text, is_error)], ...)`.
"""
import argparse
import json
import os
import shutil
import sys
import uuid

V = "2.1.319"


def _ev(**kw):
    kw.setdefault("uuid", str(uuid.uuid4()))
    return kw


def build(out, final=None, tools=(), subagent_tools=(), copy_from=None, answer_file=None,
          error_result=None, retries=(), refusal=False, model="claude-opus-5-5", prompt="Question?",
          small_model="claude-haiku-5-5", web_tools_allowed=True, usage=None, fallback_model=None):
    """Write the trial; return its path. `tools`: (name, input, result_text, is_error) tuples."""
    if copy_from:
        shutil.copytree(copy_from, out, ignore=shutil.ignore_patterns("agent"))
    os.makedirs(os.path.join(out, "agent", "sessions", "projects", "-workspace"), exist_ok=True)
    sid = str(uuid.uuid4())
    tools_list = ["Task", "Bash", "Edit", "Read", "Skill", "ToolSearch", "Workflow", "Write"]
    if web_tools_allowed:
        tools_list += ["WebFetch", "WebSearch"]
    stream = [_ev(type="system", subtype="init", cwd="/workspace", session_id=sid, tools=tools_list,
                  mcp_servers=[], model=model, permissionMode="bypassPermissions",
                  claude_code_version=V, apiKeySource="ANTHROPIC_API_KEY",
                  memory_paths={"auto": "/logs/agent/sessions/projects/-workspace/memory/"})]
    tr = [_ev(type="user", message={"role": "user", "content": prompt}, isSidechain=False, sessionId=sid,
              cwd="/workspace", version=V, timestamp="2026-01-01T00:00:00.000Z")]
    u = usage or {"input_tokens": 5, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 2000,
                  "cache_creation": {"ephemeral_5m_input_tokens": 1000, "ephemeral_1h_input_tokens": 0},
                  "output_tokens": 50, "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0}}
    n_ws = 0
    t = [0]

    def ts():
        t[0] += 1
        return "2026-01-01T00:00:%02d.000Z" % min(t[0], 59)

    def assistant(blocks, side=False, mdl=None, stop="tool_use"):
        mid = "msg_" + uuid.uuid4().hex[:20]
        msg = {"id": mid, "type": "message", "role": "assistant", "model": mdl or model,
               "content": blocks, "stop_reason": stop, "usage": u}
        e = _ev(type="assistant", message=msg, isSidechain=side, sessionId=sid, version=V,
                effort="medium", timestamp=ts())
        tr.append(e)
        if not side:
            stream.append(_ev(type="assistant", message=msg, parent_tool_use_id=None, session_id=sid))
        return mid

    def result(tid, text, is_error, raw, side=False):
        c = [{"tool_use_id": tid, "type": "tool_result", "content": text, "is_error": bool(is_error)}]
        e = _ev(type="user", message={"role": "user", "content": c}, isSidechain=side, sessionId=sid,
                version=V, timestamp=ts(), toolUseResult=raw)
        tr.append(e)
        if not side:
            stream.append(_ev(type="user", message={"role": "user", "content": c}, parent_tool_use_id=None,
                              session_id=sid, tool_use_result=raw))

    for name, inp, text, is_err in tools:
        tid = "toolu_" + uuid.uuid4().hex[:20]
        assistant([{"type": "thinking", "thinking": "", "signature": "s"},
                   {"type": "tool_use", "id": tid, "name": name, "input": inp}])
        raw, content = None, text
        if name == "WebSearch" and not is_err:
            n_ws += 1
            raw = {"query": inp.get("query"), "results": [text], "durationSeconds": 1.0}
        elif name.startswith("mcp__") and not is_err:
            # an MCP tool's result as Claude Code 2.1.319 records it: the tool_result content and
            # toolUseResult are both the server's list of text blocks
            content = [{"type": "text", "text": text}]
            raw = content
        result(tid, content, is_err, raw)
    sub_lines = []
    if subagent_tools:
        tid = "toolu_" + uuid.uuid4().hex[:20]
        assistant([{"type": "tool_use", "id": tid, "name": "Task",
                    "input": {"description": "look", "prompt": "Look into it", "subagent_type": "Explore"}}])
        side_tr = []
        for name, inp, text, is_err in subagent_tools:
            stid = "toolu_" + uuid.uuid4().hex[:20]
            m = {"id": "msg_" + uuid.uuid4().hex[:20], "type": "message", "role": "assistant",
                 "model": small_model, "content": [{"type": "tool_use", "id": stid, "name": name, "input": inp}],
                 "stop_reason": "tool_use", "usage": u}
            side_tr.append(_ev(type="assistant", message=m, isSidechain=True, sessionId=sid, agentId="a1",
                               timestamp=ts()))
            side_tr.append(_ev(type="user", isSidechain=True, sessionId=sid, agentId="a1", timestamp=ts(),
                               message={"role": "user", "content": [{"tool_use_id": stid, "type": "tool_result",
                                                                     "content": text, "is_error": bool(is_err)}]}))
        sub_lines = side_tr
        result(tid, "subagent done", False, None)
    for status in retries:
        stream.append(_ev(type="system", subtype="api_retry", attempt=1, max_retries=10, retry_delay_ms=500,
                          error_status=status, error="overloaded" if status == 529 else "rate_limit"))
    if fallback_model and final is not None and not error_result:
        # the main model's refused reply, Claude Code's switch, and the final reply from the fallback model
        assistant([{"type": "text", "text": ""}], stop="refusal")
        fb = _ev(type="system", subtype="model_refusal_fallback", original_model=model, fallback_model=fallback_model,
                 api_refusal_category="bio", session_id=sid, timestamp=ts())
        stream.append(fb)
        tr.append(dict(fb, sessionId=sid, isSidechain=False))
        assistant([{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": final}],
                  mdl=fallback_model, stop="end_turn")
    elif final is not None and not error_result:
        assistant([{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": final}],
                  stop="refusal" if refusal else "end_turn")
    mu = {model: {"inputTokens": 5, "outputTokens": 50, "cacheReadInputTokens": 2000,
                  "cacheCreationInputTokens": 1000, "cacheCreationEphemeral5mInputTokens": 1000,
                  "cacheCreationEphemeral1hInputTokens": 0, "webSearchRequests": n_ws, "costUSD": 0.0}}
    if fallback_model:
        mu[fallback_model] = dict(mu[model], webSearchRequests=0)
    res = _ev(type="result", subtype="success", is_error=bool(error_result), num_turns=len(tools) + 1,
              result=(error_result if error_result else (final or "")), stop_reason="refusal" if refusal else "end_turn",
              session_id=sid, total_cost_usd=0.0, usage=u, modelUsage=mu, permission_denials=[],
              safety_stops=1 if refusal else 0, api_error_status=(529 if error_result else None),
              terminal_reason="completed")
    stream.append(res)
    with open(os.path.join(out, "agent", "claude-code.txt"), "w") as f:
        for e in stream:
            f.write(json.dumps(e) + "\n")
    tdir = os.path.join(out, "agent", "sessions", "projects", "-workspace")
    with open(os.path.join(tdir, sid + ".jsonl"), "w") as f:
        for e in tr:
            f.write(json.dumps(e) + "\n")
    if sub_lines:
        sd = os.path.join(tdir, sid, "subagents")
        os.makedirs(sd, exist_ok=True)
        with open(os.path.join(sd, "agent-a1.jsonl"), "w") as f:
            for e in sub_lines:
                f.write(json.dumps(e) + "\n")
    if answer_file is not None:
        os.makedirs(os.path.join(out, "agent", "workspace_copy"), exist_ok=True)
        open(os.path.join(out, "agent", "workspace_copy", "answer.json"), "w").write(answer_file)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--final")
    ap.add_argument("--copy-from")
    ap.add_argument("--tool", nargs=3, action="append", default=[], metavar=("NAME", "INPUT_JSON", "RESULT"))
    ap.add_argument("--error-tool", nargs=3, action="append", default=[], metavar=("NAME", "INPUT_JSON", "RESULT"))
    ap.add_argument("--subagent-tool", nargs=3, action="append", default=[], metavar=("NAME", "INPUT_JSON", "RESULT"))
    ap.add_argument("--answer-file")
    ap.add_argument("--error-result")
    ap.add_argument("--retry", type=int, action="append", default=[])
    ap.add_argument("--refusal", action="store_true")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--prompt-file")
    ap.add_argument("--closed", action="store_true", help="init lists no WebSearch/WebFetch")
    ap.add_argument("--fallback-model", help="the final step is refused and answered by this model (docstring)")
    a = ap.parse_args()
    tools = [(n, json.loads(i), r, False) for n, i, r in a.tool] + [(n, json.loads(i), r, True) for n, i, r in a.error_tool]
    sub = [(n, json.loads(i), r, False) for n, i, r in a.subagent_tool]
    prompt = open(a.prompt_file).read() if a.prompt_file else "Question?"
    build(a.out, final=a.final, tools=tools, subagent_tools=sub, copy_from=a.copy_from,
          answer_file=a.answer_file, error_result=a.error_result, retries=a.retry, refusal=a.refusal,
          model=a.model, prompt=prompt, web_tools_allowed=not a.closed, fallback_model=a.fallback_model)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
